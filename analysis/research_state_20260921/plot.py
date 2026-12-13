from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parent;s=json.loads((P/'summary.json').read_text());conds=['RAW','PSR','SSR','SRVC'];x=np.arange(4)
fig,axs=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
for ax,section,metric,scale in [(axs[0],'full','strict_success',100),(axs[1],'judge','judge_score_mean',1)]:
 for i,(task,color) in enumerate([('bfs','#3576AD'),('dfs','#C66527')]):
  vals=[next(r[metric] for r in s[section]['task_condition'] if r['condition']==c and r['task']==task)*scale for c in conds]
  bars=ax.bar(x+(i-.5)*.36,vals,width=.34,label=task.upper(),color=color)
  ax.bar_label(bars,fmt='%.1f' if scale==100 else '%.2f',padding=3,fontsize=9)
 ax.set_xticks(x,conds);ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.18);ax.legend(frameon=False)
axs[0].set(title='Strict traversal success: full inference',ylabel='Percent of trajectories',ylim=(0,82))
axs[1].set(title='Judge composite: paired sample',ylabel='Mean of four ordinal 1–5 scores',ylim=(0,5))
fig.suptitle('State support helps DFS much more than BFS',fontsize=15)
fig.supxlabel('Descriptive means • Strict success allows recovered invalid attempts • SRVC includes temporal feedback ambiguity',fontsize=9)
fig.savefig(P/'results_overview.png',dpi=170);fig.savefig(P/'results_overview.svg')
