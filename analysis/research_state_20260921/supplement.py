from analyze import *
rows=list(csv.DictReader((OUT/'objective_trajectories.csv').open()))
for r in rows:
 for m in MET:r[m]=float(r[m])
 r['dataset_index']=int(r['dataset_index']);r['zero_error_success']=float(r['strict_success']==1 and r['format_failures']==0 and r['invalid_action_attempts']==0)
result={'zero_error_success':groups(rows,['condition'],['strict_success','zero_error_success'])}
idx={(key(r),r['condition']):r for r in rows}
result['history_interactions']=[]
for cond in ['PSR','SSR','SRVC']:
 pp=[]
 for r in rows:
  if r['condition']!=cond or r['history_policy']!='clear_injection':continue
  k=key(r);kr=k[:3]+('retain',)+k[4:];rc=idx[k,'RAW'];rr=idx[kr,'RAW'];retain=idx[kr,cond]
  a={**r,**{m:rr[m]-rc[m] for m in MET[:3]}};b={**r,**{m:retain[m]-r[m] for m in MET[:3]}};pp.append((a,b))
 result['history_interactions'].append({'condition_minus_raw':cond,'metrics':interval(pp,MET[:3])})
js=[json.loads(l) for l in (OUT/'judge/trajectory_results.jsonl').open()];audit=json.loads((OUT/'judge/audit.json').read_text());flags={x for v in audit['judge_semantic_warning_trajectory_ids'].values() for x in v}
for j in js:j['condition']=LABEL[j['condition']];j['graph']=idx[key(j),j['condition']]['graph']
jidx={(key(r),r['condition']):r for r in js};result['warning_excluded_paired']=[]
for a,b in [('RAW','PSR'),('RAW','SSR'),('RAW','SRVC'),('PSR','SSR'),('SSR','SRVC')]:
 pp=[(r,jidx[key(r),b]) for r in js if r['condition']==a and r['trajectory_id'] not in flags and jidx[key(r),b]['trajectory_id'] not in flags]
 result['warning_excluded_paired'].append({'contrast':b+' - '+a,'pairs':len(pp),'metrics':interval(pp,DIMS)})
write(OUT/'supplement.json',result)
# Verify the four previously saved paired trace excerpts against current source records.
checks=[]
for p in (ROOT/'research-results-dashboard/dist/evidence').glob('example-*.json'):
 d=json.loads(p.read_text());pair=d['pair'];k=tuple(pair[x] for x in KEY)
 for side,cond in [('prose','PSR'),('structured','SSR')]:
  src=idx[k,cond];raw=json.loads((ROOT/src['source']).read_text())['single_results'][int(src['trajectory_index'])]
  assert raw['history']['request_history']==d[side]['turns']
 checks.append({'file':str(p.relative_to(ROOT)),'sha256':sha(p),'verified':True})
write(OUT/'paired_excerpt_checks.json',checks)
