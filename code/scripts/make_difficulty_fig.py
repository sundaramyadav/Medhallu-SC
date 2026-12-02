"""Fig. difficulty in the report. Run analysis_difficulty_1k.py first. Usage: python code/scripts/make_difficulty_fig.py"""
import json, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
from pathlib import Path
B=Path(__file__).resolve().parents[2]
r=json.load(open(B/'results/analysis/llm_breakdown_1k.json'))
ms=['Qwen2.5-14B-Instruct','Llama-3.1-8B-UltraMedical','gemma-2-9b-it','Qwen2.5-7B-Instruct','Llama3-Med42-8B','Llama-3.1-8B-Instruct','gemma-2-2b-it','Llama-3.2-3B-Instruct','Qwen2.5-3B-Instruct']
short=['Qwen-14B','UltraMed','Gemma-9B','Qwen-7B','Med42','Llama-8B','Gemma-2B','Llama-3B','Qwen-3B']
col={'easy':'#9ecae1','medium':'#4292c6','hard':'#08306b'}
fig,axs=plt.subplots(1,2,figsize=(7.2,2.5),sharey=True)
x=np.arange(len(ms)); w=.27
for ax,k,t in zip(axs,['K','noK'],['With knowledge','Without knowledge']):
  for i,g in enumerate(['easy','medium','hard']):
    ax.bar(x+(i-1)*w,[r[f'{m}|{k}'][g] for m in ms],w,color=col[g],label=g)
  ax.axhline(.5,color='k',lw=.7,ls='--'); ax.axhline(.98,color='#DD8452',lw=1.2,ls=':')
  ax.set_xticks(x,short,rotation=40,ha='right'); ax.set_title(t); ax.set_ylim(.3,1.02)
axs[0].set_ylabel('AUROC')
axs[1].text(8.4,.925,'answer-only TF-IDF (all levels)',ha='right',color='#DD8452',fontsize=7)
fig.legend(*axs[0].get_legend_handles_labels(),frameon=False,ncol=3,loc='upper center',fontsize=7)
fig.tight_layout(rect=(0,0,1,.92))
(B/'report/figs').mkdir(parents=True, exist_ok=True)
for p in [str(B/'report/figs/difficulty')]:
  fig.savefig(p+'.pdf'); fig.savefig(p+'.png',dpi=200)
