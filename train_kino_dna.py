"""Train and evaluate Kino-DNA on MovieLens Latest Small; run offline."""
import csv, io, json, zipfile
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib
from kino_dna import ROOT, GENRES, MODEL_FILE, profile, features, genre_similarity, genre_diversity

def load_data(archive=ROOT/'movielens-small.zip'):
    if not archive.exists():
        raise FileNotFoundError('Download MovieLens Latest Small via: python evaluate_models.py')
    with zipfile.ZipFile(archive) as z:
        def read(name):return list(csv.DictReader(io.TextIOWrapper(z.open('ml-latest-small/'+name),encoding='utf-8')))
        movies=read('movies.csv');ratings=read('ratings.csv')
    genres={m['movieId']:tuple(g for g in m['genres'].split('|') if g in GENRES) for m in movies}
    return movies,ratings,genres

def split_users(ratings):
    users=defaultdict(list)
    for r in ratings:users[r['userId']].append(r)
    for uid in users:users[uid].sort(key=lambda r:(int(r['timestamp']),int(r['movieId'])))
    return {uid:(rs[:max(1,int(len(rs)*.8))],rs[max(1,int(len(rs)*.8)):]) for uid,rs in users.items()}

def training_examples(splits,genres):
    x=[];y=[];test=[]
    for uid,(train,held) in splits.items():
        history=[]
        for r in train:
            movie_id=r['movieId'];target=float(r['rating'])
            user=profile(history,genres)
            positive=[(mid,v) for mid,v in history if v>=4]
            sim=max((genre_similarity(genres.get(movie_id,()),genres.get(mid,())) for mid,_ in positive),default=0)
            x.append(features(genres.get(movie_id,()),user,sim));y.append(target)
            history.append((movie_id,target))  # target enters history only AFTER its row
        test.append((uid,history,held))
    return np.asarray(x),np.asarray(y),test

def rank(user,history,candidates,genres,model):
    positive=[mid for mid,v in history if v>=4]
    result=[];inputs=[]
    for mid in candidates:
        gs=genres.get(mid,())
        sim=max((genre_similarity(gs,genres.get(p,())) for p in positive),default=0)
        inputs.append(features(gs,user,sim))
        rare=any(user['genre_counts'].get(g,0)<=max(1,user['count']//10) for g in gs)
        result.append((mid,sim,rare))
    predictions=model.predict(inputs)
    result=[(mid,float(pred),sim,rare) for (mid,sim,rare),pred in zip(result,predictions)]
    return sorted(result,key=lambda x:(x[1],x[2]),reverse=True)

def metrics(recommendations,relevant,genres):
    hits=len({x[0] for x in recommendations}&relevant)
    movies=[{'g':genres.get(x[0],())} for x in recommendations]
    return hits/10,hits/len(relevant) if relevant else 0,genre_diversity(movies)

def evaluate(test,genres,model,max_users=150):
    baseline=[];dna=[]
    for uid,history,held in test:
        relevant={r['movieId'] for r in held if float(r['rating'])>=4}
        if not relevant or not any(v>=4 for _,v in history):continue
        seen={mid for mid,_ in history};pool=[r['movieId'] for r in held if r['movieId'] not in seen]
        # Same held-out candidate pool for both approaches; no unseen catalog items
        # are treated as negative labels. This is a sampled ranking evaluation.
        if len(pool)<10:continue
        user=profile(history,genres);ranked=rank(user,history,pool,genres,model)
        top=ranked[:10]
        regular={g for g,n in user['genre_counts'].items() if n>max(1,user['count']//10)}
        familiar=[x for x in ranked if set(genres.get(x[0],()))&regular]
        surprising=[x for x in ranked if x[3] and x[2]>0 and x not in familiar]
        chosen=(familiar[:7]+surprising[:3])[:10]
        chosen.extend(x for x in ranked if x not in chosen and len(chosen)<10)
        baseline.append(metrics(top,relevant,genres));dna.append(metrics(chosen,relevant,genres))
        if len(baseline)>=max_users:break
    def summary(values):return dict(precision_at_10=float(np.mean([x[0] for x in values])),
                                    recall_at_10=float(np.mean([x[1] for x in values])),
                                    genre_coverage=float(np.mean([x[2] for x in values])))
    return {'users':len(baseline),'candidate_pool':'only held-out rated films per user',
            'baseline_top_10':summary(baseline),'kino_dna':summary(dna)}

def main():
    movies,ratings,genres=load_data();splits=split_users(ratings)
    x,y,test=training_examples(splits,genres)
    model=RandomForestRegressor(n_estimators=80,max_depth=12,min_samples_leaf=20,
                                random_state=42,n_jobs=2)
    model.fit(x,y)
    report={'dataset':'MovieLens Latest Small','train_ratings':len(y),
            'test_ratings':sum(len(held) for _,_,held in test),'features':len(x[0]),
            'method':'chronological 80/20 per user; features for each train rating use earlier train ratings only',
            'comparison':evaluate(test,genres,model),
            'limitation':'Ranking candidates are held-out rated movies only; unobserved preferences are unknown.'}
    temp=MODEL_FILE.with_suffix('.tmp');joblib.dump(model,temp);temp.replace(MODEL_FILE)
    (ROOT/'kino_dna_results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
