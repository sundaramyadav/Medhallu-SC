"""Shortcut AUROC by difficulty and category on 10k (Table category, Sec. Detailed Analysis). Usage: python code/scripts/analysis_shortcut_breakdown.py"""
import pandas as pd, numpy as np, json, glob, os
from sklearn.metrics import roc_auc_score
from pathlib import Path
B=str(Path(__file__).resolve().parents[2])+'/'
OUT=B+'results/analysis/'; os.makedirs(OUT, exist_ok=True)
d=pd.read_csv(B+'data/medhallu_all_10k.csv')
l=pd.read_csv(B+'data/medhallu_pqa_labeled.csv')
print(l.columns.tolist(), len(l))
print('first1k same as labeled?', (d.Question.iloc[:1000].values==l.Question.values).mean() if 'Question' in l else None)
o=pd.read_csv(B+'results/stylecf/shortcut_oof_10k.csv')
n=len(d)
diff=np.r_[d['Difficulty Level'].values,d['Difficulty Level'].values]
cat=np.r_[d['Category of Hallucination'].values,d['Category of Hallucination'].values]
y=o.label.values
print('label check', y[:n].mean(), y[n:].mean())
res={}
for grp,arr in [('difficulty',diff),('category',cat)]:
  for g in pd.unique(arr):
    m=arr==g
    res[f'{grp}:{g}']={k:round(roc_auc_score(y[m],o[k].values[m]),3) for k in ['oof_tfidf','oof_lexicon','oof_length']} | {'n':int(m.sum()//2)}
for k,v in res.items(): print(k,v)
# length stats
for c,nm in [('Ground Truth','gt'),('Hallucinated Answer','h')]:
  print(nm, d[c].str.split().str.len().mean())
json.dump(res,open(OUT+'shortcut_breakdown.json','w'),indent=1)
