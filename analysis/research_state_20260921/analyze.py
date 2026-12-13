"""Read-only source audit and exploratory analysis. Requires NumPy; no model calls."""
from pathlib import Path
from collections import Counter, defaultdict
import json, csv, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
LABEL={'raw':'RAW','prose_state_reminder_psr':'PSR','structured_state_reminder_ssr':'SSR','state_report_verification_and_correction_srvc':'SRVC'}
DIMS=['state_tracking_quality','algorithmic_reasoning_action_coherence','history_feedback_use','visible_response_quality','judge_score_mean']
MET=['completion','traversal_correctness','strict_success','valid_move_rate','format_failures','invalid_action_attempts','rounds']
KEY=['model','task','difficulty','history_policy','dataset_index']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def csvwrite(p,rows):
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def key(r):return tuple(r[k] for k in KEY)
def avg(rows,ms):return {m:float(np.mean([r[m] for r in rows])) for m in ms}
def groups(rows,names,ms):
 g=defaultdict(list)
 for r in rows:g[tuple(r[n] for n in names)].append(r)
 return [{**dict(zip(names,k)),'n':len(v),**avg(v,ms)} for k,v in sorted(g.items())]
def interval(pairs,ms):
 # Exact graph clusters, stratified by difficulty; preserve repeated observations.
 grouped=defaultdict(lambda:defaultdict(list))
 for a,b in pairs:grouped[a['difficulty']][a['graph']].append([b[m]-a[m] for m in ms])
 rng=np.random.default_rng(20260921);res=np.zeros((5000,len(ms)));den=np.zeros(5000)
 for g in grouped.values():
  vals=list(g.values());sums=np.array([np.sum(v,axis=0) for v in vals]);ns=np.array([len(v) for v in vals])
  for st in range(0,5000,100):
   ix=rng.integers(0,len(vals),(min(100,5000-st),len(vals)))
   res[st:st+len(ix)]+=sums[ix].sum(axis=1);den[st:st+len(ix)]+=ns[ix].sum(axis=1)
 ci=np.quantile(res/den[:,None],[.025,.975],axis=0)
 return {m:{'delta':float(np.mean([b[m]-a[m] for a,b in pairs])),'low':float(ci[0,i]),'high':float(ci[1,i])} for i,m in enumerate(ms)}
def contrasts(rows,ms):
 idx={(key(r),r['condition']):r for r in rows};out=[]
 for a,b in [('RAW','PSR'),('RAW','SSR'),('RAW','SRVC'),('PSR','SSR'),('SSR','SRVC')]:
  pairs=[(r,idx[key(r),b]) for r in rows if r['condition']==a]
  for task in ['all','bfs','dfs']:
   pp=[p for p in pairs if task=='all' or p[0]['task']==task]
   out.append({'contrast':b+' - '+a,'task':task,'pairs':len(pp),'graphs':len({p[0]['graph'] for p in pp}),'metrics':interval(pp,ms)})
 return out
def histories(rows,ms):
 idx={(r['model'],r['task'],r['difficulty'],r['dataset_index'],r['condition'],r['history_policy']):r for r in rows};out=[]
 for cond in LABEL.values():
  pp=[(r,idx[r['model'],r['task'],r['difficulty'],r['dataset_index'],cond,'retain']) for r in rows if r['condition']==cond and r['history_policy']=='clear_injection']
  out.append({'condition':cond,'pairs':len(pp),'metrics':interval(pp,ms)})
 return out

def main():
 judge=[json.loads(l) for l in (OUT/'judge/trajectory_results.jsonl').open()]
 ji={(key(r),LABEL[r['condition']]):r for r in judge};sources=[];rows=[];seen=set();sample=[];tokens=defaultdict(list);reports=Counter();settings=defaultdict(set)
 for p in sorted((ROOT/'long_horizon_results/by_cell').glob('*/*/*/*/*/*/results_final.json')):
  model,task,diff,condition,hist,shard,_=p.relative_to(ROOT/'long_horizon_results/by_cell').parts
  payload=json.loads(p.read_text());digest=sha(p)
  sources.append({'path':str(p.relative_to(ROOT)),'sha256':digest,'rows':len(payload['single_results'])})
  for i,r in enumerate(payload['single_results']):
   env=r['env'];m=r['metric'];req=r['history']['request_history'];obj=r['objective']
   graph=hashlib.sha256(json.dumps([sorted(env['nodes']),sorted(sorted(e) for e in env['edges'])],separators=(',',':')).encode()).hexdigest()
   row={'model':model,'task':task,'difficulty':diff,'condition':LABEL[condition],'history_policy':hist,'dataset_index':env['dataset_index'],'graph':graph,'node_count':len(env['nodes']),**{x:m[x] for x in MET if x!='strict_success'},'strict_success':int(m['completion']==1 and m['traversal_correctness']==1),'source':str(p.relative_to(ROOT)),'source_sha256':digest,'trajectory_index':i}
   assert row['strict_success']==m['failure_none']
   assert all(m[x]==obj[x] for x in MET if x!='strict_success')
   ident=(key(row),row['condition']);assert ident not in seen;seen.add(ident)
   settings[model].add(json.dumps(req[0].get('sampling'),sort_keys=True))
   row['context_exhaustions']=m['context_exhaustions']; row['request_count']=len(req)
   usage=[q.get('usage') or {} for q in req];ct=[u.get('completion_tokens',0) or 0 for u in usage];pt=[u.get('prompt_tokens',0) or 0 for u in usage]
   row['completion_tokens']=sum(ct);row['cap_requests']=sum(t==4096 for t in ct);row['cap_trajectory']=int(row['cap_requests']>0);row['mean_completion_tokens']=sum(ct)/len(req) if req else 0
   row['near_context_requests']=sum(a+b>=.95*32768 for a,b in zip(ct,pt));row['max_context']=max((a+b for a,b in zip(ct,pt)),default=0)
   row['missing_usage_requests']=sum(not u for u in usage)
   for q in req:
    status=q.get('state_report_status')
    if status is not None:reports[str(status)]+=1
   rows.append(row)
   if ident in ji:
    j=ji[ident];assert digest==j['source_sha256'];assert i==j['trajectory_index']
    assert all(row[x]==j['objective_'+x] for x in MET if x!='strict_success')
    sample.append({**row,**{x:j[x] for x in DIMS},'trajectory_id':j['trajectory_id'],'dominant_failure':j['dominant_failure'],'first_failure':j['first_reasoning_failure_turn'],'turn_count':j['turn_count']})
  print(f"Read {len(sources)} source files / {len(rows)} trajectories",flush=True)
 cells=Counter(tuple(r[k] for k in ['model','task','difficulty','condition','history_policy']) for r in rows)
 assert len(rows)==25600 and len(cells)==128 and set(cells.values())=={200}
 assert len(sample)==2560
 # All conditions/models/histories share graph and problem populations per stratum.
 pop=defaultdict(dict)
 for r in rows:
  k=(r['model'],r['task'],r['difficulty'],r['condition'],r['history_policy']);pop[k][r['dataset_index']]=r['graph']
 for task in ['bfs','dfs']:
  for diff in ['normal','hard']:
   v=[p for k,p in pop.items() if k[1:3]==(task,diff)];assert all(p==v[0] for p in v)
 csvwrite(OUT/'objective_trajectories.csv',rows);csvwrite(OUT/'objective_cells.csv',groups(rows,['model','task','difficulty','condition','history_policy'],MET))
 write(OUT/'source_manifest.json',sources)
 print('Coverage, pairing, strict-success definition and all judged source hashes verified. Computing clustered intervals.',flush=True)
 result={'audit':{'trajectories':len(rows),'cells':len(cells),'cell_sizes':dict(Counter(cells.values())),'source_files':len(sources),'graphs':len({r['graph'] for r in rows}),'judged_graphs':len({r['graph'] for r in sample}),'judged':len(sample),'settings':{k:sorted(v) for k,v in settings.items()},'state_report_fields':dict(reports)},'method':{'seed':20260921,'replicates':5000,'unit':'exact graph clustered across models/history/tasks, resampled within difficulty','interpretation':'Exploratory percentile 95% intervals; no multiplicity-adjusted significance claims. Conditional on tested models, prompts, runs.'}}
 for name,data,ms in [('full',rows,MET),('judge',sample,MET+DIMS)]:
  result[name]={}
  for grouping in [['condition'],['task','condition'],['model','condition'],['difficulty','condition'],['condition','history_policy']]:
   result[name]['_'.join(grouping)]=groups(data,grouping,ms)
  result[name]['contrasts']=contrasts(data,ms[:3] if name=='full' else DIMS)
  result[name]['history']=histories(data,ms[:3] if name=='full' else DIMS)
 result['tokens']=[]
 for model in sorted({r['model'] for r in rows}):
  v=[r for r in rows if r['model']==model]
  result['tokens'].append({'model':model,'trajectories':len(v),'requests':sum(r['request_count'] for r in v),'completion_tokens':sum(r['completion_tokens'] for r in v),'cap_requests':sum(r['cap_requests'] for r in v),'cap_trajectories':sum(r['cap_trajectory'] for r in v),'near_context_requests':sum(r['near_context_requests'] for r in v),'max_context':max(r['max_context'] for r in v),'context_exhaustions':sum(r['context_exhaustions'] for r in v),'missing_usage_requests':sum(r['missing_usage_requests'] for r in v)})
 result['failure_labels']={cond:dict(Counter(r['dominant_failure'] for r in sample if r['condition']==cond)) for cond in LABEL.values()}
 result['correlations']={scope:{m:float(np.corrcoef([r[m] for r in v],[r['traversal_correctness'] for r in v])[0,1]) for m in DIMS} for scope,v in [('all',sample),('bfs',[r for r in sample if r['task']=='bfs']),('dfs',[r for r in sample if r['task']=='dfs'])]}
 result['disagreements']={'high_score_incomplete':sum(r['judge_score_mean']>=4 and not r['completion'] for r in sample),'high_score_non_strict':sum(r['judge_score_mean']>=4 and not r['strict_success'] for r in sample),'low_score_complete':sum(r['judge_score_mean']<=2 and r['completion'] for r in sample),'none_non_strict':sum(r['dominant_failure']=='none' and not r['strict_success'] for r in sample)}
 result['failure_timing']=[]
 for cond in LABEL.values():
  v=[r for r in sample if r['condition']==cond];t=[r['first_failure']/r['turn_count'] for r in v if r['first_failure'] is not None]
  result['failure_timing'].append({'condition':cond,'observed':len(t),'median_fraction':float(np.median(t)),'failure_turn_0_or_1':sum(r['first_failure'] is not None and r['first_failure']<=1 for r in v)})
 audit=json.loads((OUT/'judge/audit.json').read_text());flagged={i for ids in audit['judge_semantic_warning_trajectory_ids'].values() for i in ids}
 result['warning_sensitivity']=groups([r for r in sample if r['trajectory_id'] not in flagged],['condition'],DIMS)
 write(OUT/'summary.json',result)
 # Reproducible broad illustrative selection: median-score cases per condition/task,
 # plus highest-score objective disagreements and all semantic warnings.
 chosen={}
 for cond in LABEL.values():
  for task in ['bfs','dfs']:
   v=[r for r in sample if r['condition']==cond and r['task']==task];median=float(np.median([r['judge_score_mean'] for r in v]));pick=min(v,key=lambda r:(abs(r['judge_score_mean']-median),r['trajectory_id']))
   chosen[pick['trajectory_id']]=['median score '+cond+' '+task]
 for title,pred in [('high score incomplete',lambda r:r['judge_score_mean']>=4 and not r['completion']),('low score complete',lambda r:r['judge_score_mean']<=2 and r['completion']),('none non-strict',lambda r:r['dominant_failure']=='none' and not r['strict_success'])]:
  v=sorted([r for r in sample if pred(r)],key=lambda r:(-r['judge_score_mean'],r['trajectory_id']))[:2]
  for r in v:chosen.setdefault(r['trajectory_id'],[]).append(title)
 for tid in flagged:chosen.setdefault(tid,[]).append('semantic warning')
 selected=[{**j,'selection_reasons':chosen[j['trajectory_id']]} for j in judge if j['trajectory_id'] in chosen]
 cache={};traceout=[]
 for j in selected:
  p=j['source_file']
  if p not in cache:cache={p:json.loads(Path(p).read_text())['single_results']}
  r=cache[p][j['trajectory_index']]
  traceout.append({'judge':j,'source':r})
 write(OUT/'trace_review_cases.json',traceout)
 print('Saved summaries and '+str(len(traceout))+' trace-review cases.',flush=True)
if __name__=='__main__':main()
