"""Reproducible chronological MovieLens ranking evaluation. Run: python evaluate_models.py"""
import csv, io, json, zipfile, urllib.request, ssl, hashlib
import certifi
import sklearn
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parent
URL="https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"

def regression_features(genres, mean_rating, history_count, vocabulary):
    """No IDs or target rating in features; cold-start prior is fixed at 3.0."""
    return [float(g in genres) for g in vocabulary] + [mean_rating, np.log1p(history_count)]

def evaluate_regressors(movies, users):
    movie_genres={m['movieId']:m['genres'].split('|') for m in movies}
    vocabulary=sorted({g for gs in movie_genres.values() for g in gs})
    x_train=[]; y_train=[]; x_test=[]; y_test=[]
    # A training row uses ONLY that user's earlier training ratings.
    # Held-out rows all use the frozen profile at the train/test boundary.
    for ratings in users.values():
        ratings=sorted(ratings,key=lambda r:int(r['timestamp']))
        cut=max(1,int(len(ratings)*.8)); total=0.; count=0
        for i,r in enumerate(ratings):
            features=regression_features(movie_genres[r['movieId']],total/count if count else 3.,count,vocabulary)
            target=float(r['rating'])
            if i<cut:
                x_train.append(features);y_train.append(target)
                total+=target;count+=1
            else:
                x_test.append(features);y_test.append(target)
    if not x_train or not x_test: raise ValueError('Train and test ratings are required')
    x_train=np.asarray(x_train);x_test=np.asarray(x_test)
    models={
        'Decision Tree':DecisionTreeRegressor(max_depth=10,min_samples_leaf=30,random_state=42),
        'Random Forest':RandomForestRegressor(n_estimators=80,max_depth=12,min_samples_leaf=20,n_jobs=2,random_state=42),
    }
    results=[]
    def measure(name,prediction,parameters):
        results.append(dict(model=name,mae=float(mean_absolute_error(y_test,prediction)),rmse=float(np.sqrt(mean_squared_error(y_test,prediction))),parameters=parameters))
    measure('User mean baseline',x_test[:,-2],{})
    for name,model in models.items():
        model.fit(x_train,y_train)
        measure(name,model.predict(x_test),model.get_params())
    # Save only locally trained models; never load user-supplied pickle files.
    artifact=ROOT/'rating_models.joblib'
    temporary=artifact.with_suffix('.tmp')
    joblib.dump(dict(models=models,genres=vocabulary),temporary)
    temporary.replace(artifact)
    return dict(target='rating (0.5–5)',train_ratings=len(y_train),test_ratings=len(y_test),
                features=vocabulary+['prior_user_mean','log1p_prior_rating_count'],
                results=results,trained_at=datetime.now(timezone.utc).isoformat())
def main():
    archive=ROOT/"movielens-small.zip"
    if not archive.exists():
        with urllib.request.urlopen(URL,timeout=60,context=ssl.create_default_context(cafile=certifi.where())) as response: archive.write_bytes(response.read())
    with zipfile.ZipFile(archive) as z:
        def rows(name):
            return list(csv.DictReader(io.TextIOWrapper(z.open("ml-latest-small/"+name),encoding="utf-8")))
        movies=rows("movies.csv"); ratings=rows("ratings.csv")
    ids={m["movieId"]:i for i,m in enumerate(movies)}
    users={}
    for r in ratings: users.setdefault(r["userId"],[]).append(r)
    # Each user's latest 20% is held out; only training likes form profiles.
    splits=[]
    for uid,rs in sorted(users.items(),key=lambda x:int(x[0])):
        rs.sort(key=lambda r:int(r["timestamp"]))
        cut=max(1,int(len(rs)*.8)); train,test=rs[:cut],rs[cut:]
        positive=[ids[r["movieId"]] for r in train if float(r["rating"])>=4]
        relevant={ids[r["movieId"]] for r in test if float(r["rating"])>=4}
        if positive and relevant: splits.append((positive,{ids[r["movieId"]] for r in train},relevant))
    genres=[m["genres"].split("|") for m in movies]
    baseline=normalize(MultiLabelBinarizer(sparse_output=True).fit_transform(genres).astype(float))
    tfidf=TfidfVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False).fit_transform([" ".join(g) for g in genres])
    results=[]
    for name,matrix in [("Жанровое сходство",baseline),("TF-IDF по жанрам",tfidf)]:
        precisions=[]; recalls=[]
        for positive,seen,relevant in splits:
            profile=normalize(np.asarray(matrix[positive].mean(axis=0)))
            scores=np.asarray(matrix@profile.T).ravel()
            scores[list(seen)]=-np.inf
            top=np.argsort(-scores,kind="stable")[:10]
            hits=len(set(top)&relevant)
            precisions.append(hits/10); recalls.append(hits/len(relevant))
        results.append(dict(model=name,precision_at_10=float(np.mean(precisions)),recall_at_10=float(np.mean(recalls))))
    report=dict(dataset="ml-latest-small",movies=len(movies),ratings=len(ratings),users=len(users),evaluated_users=len(splits),split="Последние 20% оценок каждого пользователя — test; первые 80% — train",positive_threshold=4,k=10,results=results)
    report['regression']=evaluate_regressors(movies,users)
    report['source_url']=URL
    report['archive_sha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
    report['sklearn_version']=sklearn.__version__
    (ROOT/"ml_results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=True,indent=2))
if __name__=="__main__": main()
