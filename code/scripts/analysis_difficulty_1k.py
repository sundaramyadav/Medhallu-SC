"""Direct-prompting AUROC by difficulty/category on the 1k split, 9 models (Fig. difficulty, Table category). Usage: python code/scripts/analysis_difficulty_1k.py"""
import pandas as pd, numpy as np, json, glob, os, re
from sklearn.metrics import roc_auc_score
from pathlib import Path
B=str(Path(__file__).resolve().parents[2])+'/'
OUT=B+'results/analysis/'; os.makedirs(OUT, exist_ok=True)
o=pd.read_csv(B+'results/stylecf/shortcut_oof_10k.csv')
sc=np.r_[o.oof_tfidf.values[:1000], o.oof_tfidf.values[10000:11000]]
rows=[]
models=['Qwen2.5-14B-Instruct','gemma-2-9b-it','Llama-3.1-8B-Instruct','Qwen2.5-7B-Instruct','Llama3-Med42-8B','Llama-3.1-8B-UltraMedical','Qwen2.5-3B-Instruct','Llama-3.2-3B-Instruct','gemma-2-2b-it']
out={}
for m in models:
  for k in ['K','noK']:
    f=B+f'results/gpu_pqa_labeled/both_logprobs/{m}__binary__{k}__both__s0.jsonl'
    r=pd.read_json(f,lines=True)
    r['idx']=r.id.str.split('-').str[-1].astype(int)
    r['sc']=[sc[i+1000*l] for i,l in zip(r.idx,r.label)]
    res={'all':roc_auc_score(r.label,r.p_halluc)}
    for g in ['easy','medium','hard']:
      s=r[r.difficulty==g]; res[g]=roc_auc_score(s.label,s.p_halluc)
    for c in r.category.unique():
      s=r[r.category==c]
      if s.label.nunique()==2 and len(s)>40: res['cat:'+c[:14]]=roc_auc_score(s.label,s.p_halluc)
    # pairwise accuracy
    p=r.pivot_table(index='idx',columns='label',values='p_halluc')
    res['pair_acc']=float((p[1]>p[0]).mean())
    # residual: AUROC after partialling out? correlation with shortcut
    res['rho_sc']=float(pd.Series(r.p_halluc).corr(pd.Series(r.sc),method='spearman'))
    out[f'{m}|{k}']={a:round(b,3) for a,b in res.items()}
    print(m,k,out[f'{m}|{k}'])
# shortcut on 1k
lab=np.r_[np.zeros(1000),np.ones(1000)]
print('shortcut 1k', roc_auc_score(lab,sc))
json.dump(out,open(OUT+'llm_breakdown_1k.json','w'),indent=1)
