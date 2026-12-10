"""FastAPI transport; existing domain handlers retain account and database behavior."""
import io
import json
from contextlib import asynccontextmanager
from email.message import Message
from fastapi import FastAPI, Request
from fastapi.responses import Response, JSONResponse
from starlette.concurrency import run_in_threadpool
import server
from pathlib import Path
import re
import requests
from functools import lru_cache
import joblib
from pydantic import BaseModel, Field
from evaluate_models import regression_features
import kino_dna

class RatingInput(BaseModel):
    genres: list[str] = Field(min_length=1, max_length=20)
    mean_rating: float = Field(default=3., ge=.5, le=5)
    history_count: int = Field(default=0, ge=0, le=100000)

@lru_cache(maxsize=1)
def load_rating_models(modified):
    return joblib.load(Path(__file__).with_name('rating_models.joblib'))

class ApiHandler(server.Handler):
    def __init__(self, path, headers, body):
        self.path=path
        self.headers=Message()
        for key,value in headers.items(): self.headers[key]=value
        self.headers.replace_header('Content-Length',str(len(body))) if 'Content-Length' in self.headers else self.headers.__setitem__('Content-Length',str(len(body)))
        self.rfile=io.BytesIO(body)
        self.result=None
    def send_json(self,status,body,cookie=None):
        self.result=JSONResponse(body,status_code=status,headers={'Set-Cookie':cookie} if cookie else {})

@asynccontextmanager
async def lifespan(app):
    server.init_db()
    with server.database() as db:
        db.execute('CREATE TABLE IF NOT EXISTS kino_dna_ratings (user_id INTEGER NOT NULL, movie_title TEXT NOT NULL, rating REAL NOT NULL, PRIMARY KEY(user_id,movie_title))')
    yield
app=FastAPI(title='Filmora ML API',lifespan=lifespan)

@app.get('/api/kino-dna-ui.js')
def kino_dna_ui():
    return Response(Path(__file__).with_name('kino_dna_ui.js').read_text(encoding='utf-8'),media_type='application/javascript')

@app.get('/api/kino-dna-results')
def kino_dna_results():
    path=Path(__file__).with_name('kino_dna_results.json')
    if not path.exists():return Response(status_code=404)
    return Response(path.read_text(encoding='utf-8'),media_type='application/json')

class KinoRating(BaseModel):
    title: str = Field(min_length=1,max_length=200)
    rating: float = Field(ge=1,le=5)

def dna_state(account):
    with server.database() as db:
        rows=db.execute('SELECT * FROM movies ORDER BY popularity DESC, rating DESC LIMIT 500').fetchall()
        saved=db.execute('SELECT movie_title,rating FROM kino_dna_ratings WHERE user_id=?',(account['id'],)).fetchall()
    movies=[server.catalog_movie(row) for row in rows]
    ratings={row['movie_title']:float(row['rating']) for row in saved}
    result=kino_dna.recommend(movies,ratings,limit=10)
    result['starter']=movies[:10]
    result['ratings']=ratings
    return result

def dna_account(request):
    return ApiHandler(request.url.path,request.headers,b'').current_user()

@app.get('/api/kino-dna')
def get_kino_dna(request:Request):
    account=dna_account(request)
    if not account:return JSONResponse({'error':'Войдите в аккаунт'},status_code=401)
    if not kino_dna.MODEL_FILE.exists():return JSONResponse({'error':'Модель ещё не обучена'},status_code=503)
    return dna_state(account)

@app.post('/api/kino-dna/rating')
def rate_kino_dna(request:Request,data:KinoRating):
    account=dna_account(request)
    if not account:return JSONResponse({'error':'Войдите в аккаунт'},status_code=401)
    with server.database() as db:
        if not db.execute('SELECT 1 FROM movies WHERE title=?',(data.title,)).fetchone():
            return JSONResponse({'error':'Фильм не найден'},status_code=404)
    with server.database() as db:
        rows=db.execute('SELECT movie_title,rating FROM kino_dna_ratings WHERE user_id=?',(account['id'],)).fetchall()
        genres=db.execute('SELECT title,genres FROM movies').fetchall()
        before=kino_dna.profile([(row['movie_title'],row['rating']) for row in rows],{row['title']:kino_dna.normalize_genres(json.loads(row['genres'])) for row in genres})
        db.execute('INSERT INTO kino_dna_ratings(user_id,movie_title,rating) VALUES(?,?,?) ON CONFLICT(user_id,movie_title) DO UPDATE SET rating=excluded.rating',(account['id'],data.title,data.rating))
    after=dna_state(account)
    after['previousProfile']=before
    return after

@app.get('/api/poster/{size}/{filename}')
def poster(size:str,filename:str):
    if size not in {'w185','w342'} or not re.fullmatch(r'[A-Za-z0-9_-]+\.jpg',filename):
        return Response(status_code=404)
    try:
        image=requests.get(f'https://image.tmdb.org/t/p/{size}/{filename}',timeout=8)
        if image.status_code!=200 or not image.headers.get('Content-Type','').startswith('image/'):
            return Response(status_code=404)
        return Response(image.content,media_type=image.headers['Content-Type'],headers={'Cache-Control':'public, max-age=86400'})
    except requests.RequestException:
        return Response(status_code=503)

@app.post('/api/model-predict')
def model_predict(data: RatingInput):
    artifact=Path(__file__).with_name('rating_models.joblib')
    if not artifact.exists():
        return JSONResponse({'error':'Модели ещё не обучены. Запустите python evaluate_models.py.'},status_code=503)
    bundle=load_rating_models(artifact.stat().st_mtime_ns)
    if any(g not in bundle['genres'] for g in data.genres):
        return JSONResponse({'error':'Выберите жанры MovieLens из списка.'},status_code=422)
    mean=data.mean_rating if data.history_count else 3.
    features=regression_features(data.genres,mean,data.history_count,bundle['genres'])
    return {'predictions':{name:round(float(model.predict([features])[0]),3) for name,model in bundle['models'].items()}}
GET_PATHS={'me','health','catalog'}
POST_PATHS={'register','login','logout','profile','catalog','feedback','recommendations'}
@app.api_route('/api/{endpoint}',methods=['GET','POST'])
async def api(endpoint:str,request:Request):
    allowed=GET_PATHS if request.method=='GET' else POST_PATHS
    if endpoint not in allowed: return JSONResponse({'ok':False,'error':'Unknown endpoint'},status_code=404)
    body=await request.body()
    if len(body)>4_000_000:return Response(status_code=413)
    handler=ApiHandler('/api/'+endpoint,request.headers,body)
    try:
        await run_in_threadpool(handler.do_GET if request.method=='GET' else handler.do_POST)
        return handler.result
    except Exception:
        return JSONResponse({'ok':False,'error':'Database unavailable. Check server configuration.'},status_code=503)
