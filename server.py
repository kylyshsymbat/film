"""Supabase Postgres API and static server for the film recommender."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
import threading
import csv
import io
import os
import urllib.request
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from datetime import datetime, timezone
from http.cookies import SimpleCookie
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

POSTER_PATHS_FILE = Path(__file__).resolve().with_name("poster_paths.json")
POSTER_PATHS = json.loads(POSTER_PATHS_FILE.read_text(encoding="utf-8")) if POSTER_PATHS_FILE.exists() else {}
try:
    import psycopg
    from psycopg.rows import dict_row
except ImportError:
    psycopg = None
    dict_row = None

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("FILM_DATABASE_PATH", ROOT / "user_taste.sqlite3"))
SUPABASE_DB_URL = os.environ.get("SUPABASE_DB_URL", "").strip()
HOST, PORT = "127.0.0.1", int(os.environ.get("FILM_SERVER_PORT", "8000"))
SESSION_SECONDS = 14 * 24 * 60 * 60
PASSWORD_ITERATIONS = 350_000
MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
MOVIELENS_CACHE = ROOT / "movielens-small.zip"

GENRE_NAMES = {
    "Action": "Боевик", "Adventure": "Приключения", "Animation": "Анимация",
    "Children": "Семейный", "Comedy": "Комедия", "Crime": "Криминал",
    "Documentary": "Документальный", "Drama": "Драма", "Fantasy": "Фэнтези",
    "Film-Noir": "Нуар", "Horror": "Ужасы", "Musical": "Мюзикл",
    "Mystery": "Детектив", "Romance": "Романтика", "Sci-Fi": "Фантастика",
    "Science Fiction": "Фантастика",
    "Thriller": "Триллер", "War": "Военный", "Western": "Вестерн",
}


@contextmanager
def database():
    if not SUPABASE_DB_URL:
        connection = sqlite3.connect(DB_PATH, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return
    if psycopg is None:
        raise RuntimeError("Для Supabase установите psycopg[binary] из server-requirements.txt")
    password = os.environ.get("SUPABASE_DB_PASSWORD", "")
    connection_string = psycopg.conninfo.make_conninfo(SUPABASE_DB_URL, password=password) if password else SUPABASE_DB_URL
    with psycopg.connect(connection_string, row_factory=dict_row, connect_timeout=10) as connection:
        yield PgCompat(connection)


class PgCompat:
    """Keep the existing parameterized SQL calls while using Supabase Postgres."""
    def __init__(self, connection):
        self.connection = connection

    def execute(self, statement, params=()):
        statement = statement.replace("?", "%s")
        if statement.lstrip().upper().startswith("INSERT OR IGNORE INTO"):
            statement = re.sub(r"INSERT\s+OR\s+IGNORE\s+INTO", "INSERT INTO", statement, count=1, flags=re.I)
            statement = statement.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
        return self.connection.execute(statement, params)

    def executemany(self, statement, params):
        statement = statement.replace("?", "%s")
        if statement.lstrip().upper().startswith("INSERT OR IGNORE INTO"):
            statement = re.sub(r"INSERT\s+OR\s+IGNORE\s+INTO", "INSERT INTO", statement, count=1, flags=re.I)
            statement = statement.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
        with self.connection.cursor() as cursor:
            cursor.executemany(statement, params)

MOOD_GENRES = {
    "Хочу расслабиться": ["Романтика", "Комедия", "Анимация", "Семейный"],
    "Релакс": ["Романтика", "Комедия", "Анимация"],
    "Уют": ["Романтика", "Комедия", "Анимация", "Семейный"],
    "Хочется посмеяться": ["Комедия"],
    "Посмеяться": ["Комедия"],
    "Готов(а) к приключениям": ["Приключения", "Боевик", "Фантастика", "Фэнтези"],
    "Приключения": ["Приключения", "Боевик", "Фантастика", "Фэнтези"],
    "Хочу подумать": ["Детектив", "Триллер", "Драма"],
    "Подумать": ["Детектив", "Триллер", "Драма"],
    "Грусть": ["Драма", "Музыка", "История"],
    "Любовь": ["Романтика"],
    "Хочется чего-то трогательного": ["Драма", "Романтика", "Анимация"],
    "Вдохновение": ["Приключения", "Драма", "Фантастика"],
    "Загадки и напряжение": ["Детектив", "Триллер", "Криминал"],
    "Фантастические миры": ["Фантастика", "Фэнтези"],
}


def init_db() -> None:
    if not SUPABASE_DB_URL:
        with database() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS movies (
                    title TEXT PRIMARY KEY, year INTEGER NOT NULL, genres TEXT NOT NULL,
                    rating REAL NOT NULL, description TEXT NOT NULL DEFAULT '',
                    tagline TEXT NOT NULL DEFAULT '', popularity REAL NOT NULL DEFAULT 0,
                    tmdb_id INTEGER, poster_path TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    user_key TEXT NOT NULL, movie_title TEXT NOT NULL, signal REAL NOT NULL,
                    action TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_key, movie_title)
                );
                CREATE TABLE IF NOT EXISTS feedback_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, user_key TEXT NOT NULL,
                    movie_title TEXT NOT NULL, signal REAL NOT NULL,
                    action TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL UNIQUE,
                    display_name TEXT NOT NULL, password_salt TEXT NOT NULL,
                    password_hash TEXT NOT NULL, age INTEGER NOT NULL DEFAULT 18,
                    mood TEXT NOT NULL DEFAULT '', genres TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    expires_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS feedback_user_idx ON feedback(user_key);
                CREATE INDEX IF NOT EXISTS sessions_expiry_idx ON sessions(expires_at);
                """
            )
            columns = {row[1] for row in db.execute("PRAGMA table_info(movies)")}
            if "tmdb_id" not in columns:
                db.execute("ALTER TABLE movies ADD COLUMN tmdb_id INTEGER")
            if "poster_path" not in columns:
                db.execute("ALTER TABLE movies ADD COLUMN poster_path TEXT NOT NULL DEFAULT ''")
        return
    try:
        with database() as db:
            db.execute("SELECT 1 FROM movies LIMIT 1")
    except Exception as error:
        if psycopg and isinstance(error, psycopg.errors.UndefinedTable):
            raise RuntimeError("Сначала выполните supabase_schema.sql в SQL Editor проекта Supabase") from error
        raise


def import_movielens() -> int:
    """Import MovieLens Small ratings and ids into the hosted catalog once."""
    try:
        with database() as db:
            if db.execute("SELECT 1 FROM movies WHERE tagline='MovieLens' LIMIT 1").fetchone():
                return 0
        if MOVIELENS_CACHE.exists():
            archive_bytes = MOVIELENS_CACHE.read_bytes()
        else:
            request = urllib.request.Request(MOVIELENS_URL, headers={"User-Agent": "FilmRecommender/1.0"})
            with urllib.request.urlopen(request, timeout=25) as response:
                archive_bytes = response.read()
            MOVIELENS_CACHE.write_bytes(archive_bytes)
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            names = archive.namelist()
            prefix = next(name.rsplit("/", 1)[0] for name in names if name.endswith("/movies.csv"))
            movies_rows = csv.DictReader(io.TextIOWrapper(archive.open(f"{prefix}/movies.csv"), encoding="utf-8"))
            links_rows = csv.DictReader(io.TextIOWrapper(archive.open(f"{prefix}/links.csv"), encoding="utf-8"))
            ratings_rows = csv.DictReader(io.TextIOWrapper(archive.open(f"{prefix}/ratings.csv"), encoding="utf-8"))
            links = {row["movieId"]: int(row["tmdbId"]) for row in links_rows if row.get("tmdbId", "").isdigit()}
            stats: dict[str, list[float]] = {}
            for row in ratings_rows:
                values = stats.setdefault(row["movieId"], [0.0, 0.0])
                values[0] += float(row["rating"])
                values[1] += 1
            records = []
            for row in movies_rows:
                movie_id = row["movieId"]
                if movie_id not in stats:
                    continue
                title = row["title"].strip()
                year_match = re.search(r"\((\d{4})\)\s*$", title)
                year = int(year_match.group(1)) if year_match else 0
                if year_match:
                    title = title[:year_match.start()].strip()
                genres = [GENRE_NAMES[g] for g in row["genres"].split("|") if g in GENRE_NAMES]
                total, count = stats[movie_id]
                records.append((title, year, json.dumps(genres, ensure_ascii=False), (total / count) * 2,
                                "", "MovieLens", count, links.get(movie_id), ""))
            with database() as db:
                db.executemany(
                    """INSERT OR IGNORE INTO movies(title,year,genres,rating,description,tagline,popularity,tmdb_id,poster_path)
                       VALUES(?,?,?,?,?,?,?,?,?)""", records)
            return len(records)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, urllib.error.URLError) as error:
        print(f"MovieLens import unavailable: {error}")
        return 0


def enrich_tmdb(limit: int = 100) -> int:
    """Enrich MovieLens-linked films with TMDB metadata when a server token is configured."""
    token = os.environ.get("TMDB_API_READ_ACCESS_TOKEN", "").strip()
    if not token:
        return 0
    updated = 0
    with database() as db:
        rows = db.execute(
            "SELECT tmdb_id FROM movies WHERE tmdb_id IS NOT NULL AND poster_path='' ORDER BY popularity DESC LIMIT ?",
            (limit,),
        ).fetchall()
    for row in rows:
        request = urllib.request.Request(
            f"https://api.themoviedb.org/3/movie/{row['tmdb_id']}?language=ru-RU",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                movie = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError, urllib.error.URLError):
            continue
        genres = [GENRE_NAMES.get(item.get("name"), item.get("name", "")) for item in movie.get("genres", [])]
        genres = [genre for genre in genres if genre]
        with database() as db:
            db.execute(
                """UPDATE movies SET year=?,genres=?,description=?,poster_path=?
                   WHERE tmdb_id=?""",
                (int((movie.get("release_date") or "0000")[:4] or 0),
                 json.dumps(genres, ensure_ascii=False), movie.get("overview") or "",
                 movie.get("poster_path") or "", row["tmdb_id"]),
            )
        updated += 1
    return updated


def user_key(value: object) -> str:
    normalized = str(value or "guest").strip().casefold() or "guest"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def password_digest(password: str, salt_hex: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), PASSWORD_ITERATIONS
    ).hex()


def migrate_legacy_feedback(db, account_id: int, username: str) -> None:
    old_key = user_key(username)
    new_key = str(account_id)
    if old_key == new_key:
        return
    db.execute(
        """INSERT OR IGNORE INTO feedback(user_key,movie_title,signal,action,updated_at)
           SELECT ?,movie_title,signal,action,updated_at FROM feedback WHERE user_key=?""",
        (new_key, old_key),
    )
    db.execute(
        """INSERT INTO feedback_history(user_key,movie_title,signal,action,created_at)
           SELECT ?,movie_title,signal,action,created_at FROM feedback_history WHERE user_key=?""",
        (new_key, old_key),
    )
    db.execute("DELETE FROM feedback WHERE user_key=?", (old_key,))
    db.execute("DELETE FROM feedback_history WHERE user_key=?", (old_key,))


def public_user(row: dict) -> dict:
    return {
        "id": row["id"],
        "name": row["display_name"],
        "age": row["age"],
        "mood": row["mood"],
        "genres": json.loads(row["genres"]),
    }


def movie_record(item: dict) -> tuple:
    title = str(item.get("t") or "").strip()
    if not title:
        raise ValueError("У фильма отсутствует название")
    genres = item.get("g") or []
    if not isinstance(genres, list):
        genres = []
    return (
        title,
        int(item.get("y") or 0),
        json.dumps([str(g) for g in genres], ensure_ascii=False),
        float(item.get("r") or 0),
        str(item.get("d") or ""),
        str(item.get("tag") or ""),
        float(item.get("popularity") or item.get("votes") or 0),
    )


def catalog_movie(row: dict) -> dict:
    return {
        "t": row["title"],
        "y": row["year"],
        "g": json.loads(row["genres"]),
        "r": row["rating"],
        "d": row["description"],
        "tag": row["tagline"],
        "popularity": row["popularity"],
        "tmdbId": row["tmdb_id"],
        "posterPath": row["poster_path"] or POSTER_PATHS.get(row["title"], ""),
    }


def save_feedback(db, key: str, title: str, signal: float, action: str, history: bool) -> None:
    now = datetime.now(timezone.utc).isoformat()
    db.execute(
        """INSERT INTO feedback(user_key,movie_title,signal,action,updated_at)
           VALUES(?,?,?,?,?) ON CONFLICT(user_key,movie_title) DO UPDATE SET
           signal=excluded.signal, action=excluded.action, updated_at=excluded.updated_at""",
        (key, title, signal, action, now),
    )
    if history:
        db.execute(
            "INSERT INTO feedback_history(user_key,movie_title,signal,action,created_at) VALUES(?,?,?,?,?)",
            (key, title, signal, action, now),
        )


@lru_cache(maxsize=2)
def catalog_features(documents):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        max_features=30000,
        token_pattern=r"(?u)\b\w+\b",
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(documents)
    return vectorizer, matrix


def recommend(user: str, genres: list[str], mood: str, limit: int = 12) -> list[dict]:
    with database() as db:
        rows = db.execute("SELECT * FROM movies").fetchall()
        reactions = db.execute(
            "SELECT movie_title, signal FROM feedback WHERE user_key = ? AND signal != 0",
            (user,),
        ).fetchall()
    if not rows:
        return []

    films = [catalog_movie(row) for row in rows]
    documents = [
        " ".join([film["t"], " ".join(film["g"]), film["tag"], film["d"]])
        for film in films
    ]
    vectorizer, matrix = catalog_features(tuple(documents))
    profile_vector = None

    if genres or mood:
        mood_genres = MOOD_GENRES.get(mood, [])
        query = " ".join([*genres, *mood_genres, mood])
        profile_vector = vectorizer.transform([query]) * 1.4

    title_indexes = {film["t"]: index for index, film in enumerate(films)}
    excluded: set[str] = set()
    for reaction in reactions:
        index = title_indexes.get(reaction["movie_title"])
        if index is None:
            continue
        signal = float(reaction["signal"])
        profile_vector = matrix[index] * signal if profile_vector is None else profile_vector + matrix[index] * signal
        if signal >= 1.0 or signal <= -0.5:
            excluded.add(reaction["movie_title"])

    if profile_vector is None:
        scores = [0.0] * len(films)
    else:
        scores = cosine_similarity(matrix, profile_vector).ravel().tolist()

    candidates = []
    for index, film in enumerate(films):
        if film["t"] in excluded:
            continue
        popularity = max(float(rows[index]["popularity"]), 0.0)
        rating_bonus = min(max(float(film["r"]), 0.0), 10.0) / 100.0
        similarity = float(scores[index])
        popularity_bonus = min(popularity / 100000.0, 0.02)
        score = similarity + rating_bonus + popularity_bonus
        film["score"] = round(score, 4)
        film["scoreBreakdown"] = {"similarity": round(similarity, 4), "rating": round(rating_bonus, 4), "popularity": round(popularity_bonus, 4)}
        film["matchingGenres"] = [genre for genre in film["g"] if genre in set(genres) | set(MOOD_GENRES.get(mood, []))]
        candidates.append(film)
    candidates.sort(key=lambda film: (film["score"], film["r"]), reverse=True)
    return candidates[: max(1, min(limit, 30))]


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT), **kwargs)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def send_json(self, status: int, body: dict, cookie: str | None = None) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(raw)

    def current_user(self) -> dict | None:
        cookies = SimpleCookie()
        try:
            cookies.load(self.headers.get("Cookie", ""))
        except Exception:
            return None
        session = cookies.get("film_session")
        if not session:
            return None
        token_hash = hashlib.sha256(session.value.encode("utf-8")).hexdigest()
        with database() as db:
            return db.execute(
                """SELECT users.* FROM sessions JOIN users ON users.id=sessions.user_id
                   WHERE sessions.token_hash=? AND sessions.expires_at>?""",
                (token_hash, int(time.time())),
            ).fetchone()

    def create_session(self, account_id: int) -> str:
        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        expires = int(time.time()) + SESSION_SECONDS
        with database() as db:
            db.execute("DELETE FROM sessions WHERE expires_at<=?", (int(time.time()),))
            db.execute(
                "INSERT INTO sessions(token_hash,user_id,expires_at) VALUES(?,?,?)",
                (token_hash, account_id, expires),
            )
            row = db.execute("SELECT username FROM users WHERE id=?", (account_id,)).fetchone()
            if row:
                migrate_legacy_feedback(db, account_id, row["username"])
        return f"film_session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age={SESSION_SECONDS}"

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 4_000_000:
            raise ValueError("Запрос слишком большой")
        payload = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(payload, dict):
            raise ValueError("Ожидался JSON-объект")
        return payload

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/me":
            account = self.current_user()
            if not account:
                self.send_json(401, {"ok": False, "error": "Войдите в аккаунт"})
            else:
                self.send_json(200, {"ok": True, "user": public_user(account)})
            return
        if path == "/api/health":
            with database() as db:
                count = db.execute("SELECT COUNT(*) AS count FROM movies").fetchone()["count"]
            self.send_json(200, {"ok": True, "movies": count})
            return
        if path == "/api/catalog":
            with database() as db:
                rows = db.execute(
                    "SELECT * FROM movies ORDER BY popularity DESC, rating DESC LIMIT 500"
                ).fetchall()
            self.send_json(200, {"ok": True, "movies": [catalog_movie(row) for row in rows]})
            return
        if path == "/":
            self.path = "/index.html"
        super().do_GET()

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            data = self.read_json()
            if path == "/api/register":
                display_name = str(data.get("username") or "").strip()
                username = display_name.casefold()
                password = str(data.get("password") or "")
                valid_login = re.fullmatch(r"[\w.-]{3,32}", display_name, flags=re.UNICODE)
                valid_email = re.fullmatch(r"[\w.+-]{1,64}@[\w.-]+\.[A-Za-z]{2,}", display_name, flags=re.UNICODE)
                if not (valid_login or valid_email):
                    raise ValueError("Укажите логин (3–32 символа) или корректный email")
                if len(password) < 8 or len(password) > 128:
                    raise ValueError("Пароль должен содержать от 8 до 128 символов")
                salt = secrets.token_hex(16)
                mood = str(data.get("mood") or "Удивите меня")[:80]
                genres = data.get("genres") or []
                if not isinstance(genres, list):
                    genres = []
                age = max(1, min(120, int(data.get("age") or 18)))
                with database() as db:
                    cursor = db.execute(
                        """INSERT INTO users(username,display_name,password_salt,password_hash,age,mood,genres,created_at)
                           VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(username) DO NOTHING RETURNING id""",
                        (username, display_name, salt, password_digest(password, salt), age, mood,
                         json.dumps([str(genre) for genre in genres], ensure_ascii=False),
                         datetime.now(timezone.utc).isoformat()),
                    )
                    inserted = cursor.fetchone()
                    if not inserted:
                        self.send_json(409, {"ok": False, "error": "Такой логин уже зарегистрирован"})
                        return
                    account_id = inserted["id"]
                    migrate_legacy_feedback(db, account_id, username)
                with database() as db:
                    account = db.execute("SELECT * FROM users WHERE id=?", (account_id,)).fetchone()
                self.send_json(201, {"ok": True, "user": public_user(account)}, self.create_session(account_id))
                return

            if path == "/api/login":
                username = str(data.get("username") or "").strip().casefold()
                password = str(data.get("password") or "")
                with database() as db:
                    account = db.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
                if not account or not hmac.compare_digest(
                    password_digest(password, account["password_salt"]), account["password_hash"]
                ):
                    self.send_json(401, {"ok": False, "error": "Неверный логин или пароль"})
                    return
                self.send_json(200, {"ok": True, "user": public_user(account)}, self.create_session(account["id"]))
                return

            if path == "/api/logout":
                cookies = SimpleCookie()
                cookies.load(self.headers.get("Cookie", ""))
                session = cookies.get("film_session")
                if session:
                    token_hash = hashlib.sha256(session.value.encode("utf-8")).hexdigest()
                    with database() as db:
                        db.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))
                expired = "film_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
                self.send_json(200, {"ok": True}, expired)
                return

            if path == "/api/profile":
                account = self.current_user()
                if not account:
                    self.send_json(401, {"ok": False, "error": "Войдите в аккаунт"})
                    return
                genres = data.get("genres") or []
                if not isinstance(genres, list):
                    genres = []
                age = max(1, min(120, int(data.get("age") or 18)))
                mood = str(data.get("mood") or "Удивите меня")[:80]
                with database() as db:
                    db.execute(
                        "UPDATE users SET age=?,mood=?,genres=? WHERE id=?",
                        (age, mood, json.dumps([str(genre) for genre in genres], ensure_ascii=False), account["id"]),
                    )
                    account = db.execute("SELECT * FROM users WHERE id=?", (account["id"],)).fetchone()
                self.send_json(200, {"ok": True, "user": public_user(account)})
                return

            if path == "/api/catalog":
                movies = data.get("movies", [])
                if not isinstance(movies, list):
                    raise ValueError("movies должен быть списком")
                records = [movie_record(item) for item in movies if isinstance(item, dict)]
                with database() as db:
                    db.executemany(
                        """INSERT INTO movies(title,year,genres,rating,description,tagline,popularity)
                           VALUES(?,?,?,?,?,?,?) ON CONFLICT(title) DO UPDATE SET
                           year=excluded.year, genres=excluded.genres, rating=excluded.rating,
                           description=excluded.description, tagline=excluded.tagline,
                           popularity=excluded.popularity""",
                        records,
                    )
                    account = self.current_user()
                    user = str(account["id"]) if account else None
                    for item in data.get("feedback", []) if user else []:
                        if not isinstance(item, dict):
                            continue
                        title = str(item.get("movieId") or "").strip()
                        if title:
                            save_feedback(
                                db,
                                user,
                                title,
                                max(-5.0, min(5.0, float(item.get("signal") or 0))),
                                str(item.get("action") or "imported")[:32],
                                False,
                            )
                    count = db.execute("SELECT COUNT(*) AS count FROM movies").fetchone()["count"]
                self.send_json(200, {"ok": True, "movies": count})
                return

            if path == "/api/feedback":
                account = self.current_user()
                if not account:
                    self.send_json(401, {"ok": False, "error": "Войдите в аккаунт"})
                    return
                title = str(data.get("movieId") or "").strip()
                if not title:
                    raise ValueError("Не указано название фильма")
                action = str(data.get("action") or "selected")[:32]
                signal = max(-5.0, min(5.0, float(data.get("signal") or 0)))
                key = str(account["id"])
                with database() as db:
                    feature = data.get("movie")
                    if isinstance(feature, dict):
                        db.execute(
                            """INSERT INTO movies(title,year,genres,rating,description,tagline,popularity)
                               VALUES(?,?,?,?,?,?,?) ON CONFLICT(title) DO UPDATE SET
                               year=excluded.year, genres=excluded.genres, rating=excluded.rating,
                               description=excluded.description, tagline=excluded.tagline,
                               popularity=excluded.popularity""",
                            movie_record(feature),
                        )
                    save_feedback(db, key, title, signal, action, True)
                self.send_json(200, {"ok": True})
                return

            if path == "/api/recommendations":
                account = self.current_user()
                if not account:
                    self.send_json(401, {"ok": False, "error": "Войдите в аккаунт"})
                    return
                genres = data.get("genres") or []
                if not isinstance(genres, list):
                    genres = []
                results = recommend(
                    str(account["id"]),
                    [str(genre) for genre in genres],
                    str(data.get("mood") or ""),
                    int(data.get("limit") or 12),
                )
                with database() as db:
                    signal_count = db.execute(
                        "SELECT COUNT(*) AS count FROM feedback WHERE user_key=? AND signal != 0",
                        (str(account["id"]),),
                    ).fetchone()["count"]
                self.send_json(200, {"ok": True, "movies": results, "signals": signal_count})
                return

            self.send_json(404, {"ok": False, "error": "Неизвестный API-адрес"})
        except (ValueError, TypeError, json.JSONDecodeError) as error:
            self.send_json(400, {"ok": False, "error": str(error)})
        except Exception as error:
            self.send_json(500, {"ok": False, "error": str(error)})


if __name__ == "__main__":
    init_db()
    def refresh_movie_catalog():
        imported = import_movielens()
        if imported:
            print(f"MovieLens: imported {imported} movies")
        enriched = enrich_tmdb()
        if enriched:
            print(f"TMDB: enriched {enriched} movies")

    server = ThreadingHTTPServer((HOST, PORT), Handler)
    threading.Thread(target=refresh_movie_catalog, daemon=True).start()
    print(f"Film recommender запущен: http://{HOST}:{PORT}")
    print(f"SQLite база: {DB_PATH}" if not SUPABASE_DB_URL else "Supabase Postgres connection active")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nСервер остановлен")
    finally:
        server.server_close()
