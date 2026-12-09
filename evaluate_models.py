"""Reproducible chronological MovieLens ranking evaluation. Run: python evaluate_models.py"""
import csv, io, json, zipfile, urllib.request
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer, normalize
ROOT=Path(__file__).resolve().parent
URL="https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
def main():
    archive=ROOT/"movielens-small.zip"
    if not archive.exists():
        with urllib.request.urlopen(URL,timeout=60) as response: archive.write_bytes(response.read())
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
    (ROOT/"ml_results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=True,indent=2))
if __name__=="__main__": main()
