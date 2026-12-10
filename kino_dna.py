"""Explainable, genre-aware MovieLens recommender. No request-time fitting."""
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / 'kino_dna_model.joblib'
GENRES = ('Action','Adventure','Animation','Children','Comedy','Crime','Documentary','Drama',
          'Fantasy','Film-Noir','Horror','IMAX','Musical','Mystery','Romance','Sci-Fi',
          'Thriller','War','Western')
RU_GENRES = {'Боевик':'Action','Приключения':'Adventure','Анимация':'Animation',
             'Семейный':'Children','Комедия':'Comedy','Криминал':'Crime',
             'Драма':'Drama','Фэнтези':'Fantasy','Ужасы':'Horror','Музыка':'Musical',
             'Детектив':'Mystery','Романтика':'Romance','Фантастика':'Sci-Fi',
             'Триллер':'Thriller','Военный':'War','Вестерн':'Western'}

def normalize_genres(genres):
    return tuple(sorted({RU_GENRES.get(g,g) for g in genres if RU_GENRES.get(g,g) in GENRES}))

def profile(history, movie_genres):
    """History contains only already rated films; excludes the candidate."""
    values=defaultdict(list); counts=Counter(); ratings=[]
    for movie_id,rating in history:
        rating=float(rating);ratings.append(rating)
        for genre in movie_genres.get(movie_id,()):
            values[genre].append(rating);counts[genre]+=1
    means={g:sum(v)/len(v) for g,v in values.items()}
    return {'mean':float(np.mean(ratings)) if ratings else 3.0,
            'std':float(np.std(ratings)) if ratings else 0.0,
            'count':len(ratings),'genre_means':means,'genre_counts':dict(counts)}

def features(genres, user, similarity):
    genres=normalize_genres(genres)
    return [float(g in genres) for g in GENRES] + [user['mean'],user['std'],
            math.log1p(user['count']),
            float(np.mean([user['genre_means'].get(g,user['mean']) for g in genres])) if genres else user['mean'],
            float(sum(user['genre_counts'].get(g,0) for g in genres)),float(similarity)]

def genre_similarity(genres, positive_genres):
    if not positive_genres:return 0.0
    a=set(normalize_genres(genres));b=set(normalize_genres(positive_genres))
    return len(a&b)/math.sqrt(len(a)*len(b)) if a and b else 0.0

def explain(movie, link, novelty):
    if link:
        return f"Похож на «{link['t']}» по признакам каталога; его ваша оценка — {link['rating']}/5. " + (f"Жанр {novelty} встречается в ваших оценках редко." if novelty else '')
    return 'Пока мало оценок для надёжного объяснения связи.'

def genre_diversity(movies):
    if not movies:return 0.0
    unique=set().union(*(set(normalize_genres(m['g'])) for m in movies))
    return len(unique)/len(GENRES)

@lru_cache(maxsize=1)
def load_model():
    if not MODEL_FILE.exists():return None
    return joblib.load(MODEL_FILE)  # locally produced artifact only

@lru_cache(maxsize=2)
def text_matrix(documents):
    vectorizer=TfidfVectorizer(min_df=1,ngram_range=(1,2),max_features=5000)
    return vectorizer.fit_transform(documents)

def recommend(movies, ratings, limit=10, model=None):
    """Two disjoint lists; surprise requires both novelty and an observed link."""
    if not movies:
        return {'profile':profile([],{}),'safe':[],'surprise':[],'rated':0,'status':'cold_start'}
    model=model or load_model()
    by_title={m['t']:m for m in movies}
    history=[(t,r) for t,r in ratings.items() if t in by_title]
    genre_map={m['t']:normalize_genres(m['g']) for m in movies}
    user=profile(history,genre_map)
    favorite_genres=set(sorted(user['genre_counts'],key=lambda g:(user['genre_means'].get(g,0),user['genre_counts'][g]),reverse=True)[:2])
    liked=[(by_title[t],r) for t,r in history if r>=4]
    documents=[(' '.join(normalize_genres(m.get('g') or ()))+' '+(m.get('d') or '')).strip() or 'film' for m in movies]
    matrix=text_matrix(tuple(documents))
    indexes={m['t']:i for i,m in enumerate(movies)}
    candidates=[];pending=[]
    liked_indexes=[indexes[m['t']] for m,_ in liked]
    similarities=cosine_similarity(matrix,matrix[liked_indexes]) if liked_indexes else None
    for movie in movies:
        if movie['t'] in ratings:continue
        links=[]
        for liked_index,(positive,r) in enumerate(liked):
            score=float(similarities[indexes[movie['t']],liked_index])
            links.append((score,positive,r))
        best=max(links,key=lambda x:x[0]) if links else None
        similarity=best[0] if best else 0.0
        pending.append(features(movie['g'],user,similarity))
        counts=user['genre_counts']; rare=[g for g in normalize_genres(movie['g']) if counts.get(g,0)<=max(1,user['count']//10)]
        familiar=any(counts.get(g,0)>max(1,user['count']//10) for g in normalize_genres(movie['g']))
        item={**movie,'similarity':round(similarity,3),
              'novelGenre':rare[0] if rare else None,
              'explanation':explain(movie,{'t':best[1]['t'],'rating':best[2]} if best and similarity>=.08 else None,rare[0] if rare else None)}
        candidates.append((item,familiar,bool(rare) and similarity>=.08 and bool(liked)))
    predictions=model.predict(pending) if model is not None and pending else [user['mean']]*len(pending)
    for (item,_,_),prediction in zip(candidates,predictions):
        item['predictedRating']=round(max(.5,min(5.0,float(prediction))),2)
    candidates.sort(key=lambda x:(x[0]['predictedRating'],x[0]['similarity']),reverse=True)
    surprise=[item for item,_,eligible in candidates if eligible][:limit]
    safe=[item for item,familiar,_ in candidates if familiar and item not in surprise][:limit]
    if len(safe)<limit:safe.extend(item for item,_,_ in candidates if item not in safe and item not in surprise and len(safe)<limit)
    return {'profile':user,'safe':safe,'surprise':surprise,'rated':len(history),
            'status':'cold_start' if not history else 'limited' if len(history)<5 else 'ready'}
