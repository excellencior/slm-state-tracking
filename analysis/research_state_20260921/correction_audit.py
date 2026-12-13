"""Audit temporal conflicts in recorded SRVC prompts, without changing sources."""
from pathlib import Path
from collections import Counter,defaultdict
import json,re
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
counts=defaultdict(Counter);examples=[]
for p in sorted((ROOT/'long_horizon_results/by_cell').glob('*/*/*/state_report*/*/*/results_final.json')):
 model,task,diff,cond,hist,shard,_=p.relative_to(ROOT/'long_horizon_results/by_cell').parts
 for idx,r in enumerate(json.loads(p.read_text())['single_results']):
  affected=False;req=r['history']['request_history']
  for turn,q in enumerate(req):
   prompt=q['actual_user_prompt'];state=re.search(r'\[STATE\](.*?)\[/STATE\]',prompt,re.S)
   if not state:continue
   cur=re.search(r'current_node:\s*(\d+)',state[1]);vis=re.search(r'visited:\s*\[([^\]]*)\]',state[1]);current=int(cur[1]);visited={int(x.strip()) for x in vis[1].split(',') if x.strip()}
   correction=prompt.split('[CORRECTION]',1)[1] if '[CORRECTION]' in prompt else ''
   old=re.search(r"verified current node is '(\d+)'",correction);oldvis=re.search(r'The verified visited set is \[([^\]]*)\]',correction)
   conflict_current=bool(old and int(old[1])!=current);conflict_vis=bool(oldvis and {int(x.strip()) for x in oldvis[1].split(',') if x.strip()}!=visited)
   conflict=conflict_current or conflict_vis;affected|=conflict
   report=re.search(r'\[MY_STATE\](.*?)\[/MY_STATE\]',q['visible_assistant_reply'],re.S);rc=re.search(r'current_node:\s*(\d+)',report[1]) if report else None
   prev= req[turn-1]['actual_user_prompt'] if turn else ''
   prevmatch=re.search(r'\[STATE\]\s*current_node:\s*(\d+)',prev)
   for scope in ['all',model,task,hist]:
    c=counts[scope];c['requests']+=1;c['correction_requests']+=bool(correction);c['current_conflicts']+=conflict_current;c['visited_conflicts']+=conflict_vis;c['any_conflicts']+=conflict
    if conflict_current:
     c['conflict_old_matches_previous_current']+=bool(prevmatch and int(prevmatch[1])==int(old[1]))
     c['conflict_reply_reports_older_current']+=bool(rc and int(rc[1])==int(old[1]));c['conflict_reply_reports_current']+=bool(rc and int(rc[1])==current)
   if conflict and len(examples)<12:examples.append({'source':str(p.relative_to(ROOT)),'trajectory_index':idx,'dataset_index':r['env']['dataset_index'],'turn':turn,'prompt':prompt,'reply':q['visible_assistant_reply'],'reasoning':q['separately_captured_reasoning']})
  for scope in ['all',model,task,hist]:counts[scope]['trajectories']+=1;counts[scope]['affected_trajectories']+=affected
out={'method':'Regex audit of actual_user_prompt: correction verified current node / visited values differ from same-prompt STATE. This measures conflicting temporal references, not a counterfactual causal effect.','counts':{k:dict(v) for k,v in counts.items()},'examples':examples}
(OUT/'correction_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['counts'],indent=2))
