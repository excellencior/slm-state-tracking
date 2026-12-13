"""Descriptive SRVC report transitions from recorded environment reports."""
from pathlib import Path
from collections import Counter,defaultdict
import json
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
counts=defaultdict(Counter);trans=defaultdict(Counter);totals=defaultdict(Counter)
for p in sorted((ROOT/'long_horizon_results/by_cell').glob('*/*/*/state_report*/*/*/results_final.json')):
 model,task,diff,cond,hist,shard,_=p.relative_to(ROOT/'long_horizon_results/by_cell').parts
 for r in json.loads(p.read_text())['single_results']:
  statuses=r['env'].get('vi_report_statuses',[])
  for scope in ['all',model,task,hist]:
   counts[scope].update(statuses);totals[scope]['trajectories']+=1;totals[scope]['corrections']+=r['env'].get('correction_count',0)
   totals[scope]['missing_status_trajectories']+=not bool(statuses)
   for a,b in zip(statuses,statuses[1:]):trans[scope][a+' -> '+b]+=1
out={s:{'statuses':dict(counts[s]),'transitions':dict(trans[s]),**totals[s]} for s in counts}
(OUT/'srvc_diagnostics.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
