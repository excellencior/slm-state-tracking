#!/usr/bin/env python3
"""Check the public release without needing the original experiment directory."""
import csv,gzip,hashlib,json,re,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def digest(stream):
 h=hashlib.sha256()
 for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
with (R/'data/raw_release_manifest.csv').open(newline='') as f:raw=list(csv.DictReader(f))
assert len(raw)==544,len(raw)
assert sum(int(r['episodes']) for r in raw)==96000
for i,r in enumerate(raw,1):
 p=R/r['release_path']
 assert p.is_file() and p.stat().st_size<100_000_000,p
 with gzip.open(p,'rb') as f:assert digest(f)==r['sha256'],p
 if i%100==0:print(f'Raw files verified: {i}/{len(raw)}',flush=True)
with (R/'data/judge_release_manifest.csv').open(newline='') as f:judges=list(csv.DictReader(f))
assert len(judges)==9600,len(judges)
assert len({r['episode_id'] for r in judges})==9600
for r in judges:
 p=R/r['judge_path'];q=R/r['judge_input_path']
 assert p.is_file() and q.is_file(),(p,q)
 with p.open('rb') as f:assert digest(f)==r['source_sha256'],p
 with gzip.open(q,'rb') as f:assert digest(f)==r['judge_input_sha256'],q
with gzip.open(R/'data/inventory/episodes.csv.gz','rt') as f:
 assert sum(1 for _ in csv.DictReader(f))==96000
with gzip.open(R/'data/inventory/primary_judgments.csv.gz','rt') as f:
 assert sum(1 for _ in csv.DictReader(f))==9600
with (R/'data/excluded_release_manifest.csv').open(newline='') as f:excluded=list(csv.DictReader(f))
assert len(excluded)==64 and sum(int(r['episodes_excluded']) for r in excluded)==12800
for r in excluded:
 with gzip.open(R/r['release_path'],'rb') as f:assert digest(f)==r['source_sha256']
assert (R/'AQA-Bench/datasets/bfs_0.json').exists()
assert (R/'setup/run').exists()
for p in R.rglob('*'):
 if p.is_symlink():raise AssertionError(f'External symlink: {p}')
 if p.is_file() and (p.name in {'checkpoint.pkl','last_checkpoint'} or p.suffix in {'.pkl','.safetensors','.pt','.pth'}):raise AssertionError(f'Checkpoint: {p}')
for name in ('condition_crosswalk.csv','aqa_native_metrics_by_cell.csv','aqa_native_metrics_by_task_arm.csv','judge_campaigns.csv','judge_repeat_reliability.csv','judge_vs_executable_agreement.csv'):
 assert (R/'data/summaries'/name).is_file(),name
with (R/'data/summaries/judge_campaigns.csv').open(newline='') as f:camps=list(csv.DictReader(f))
assert sum(int(r['repeat_pairs_primary']) for r in camps)==960
assert sum(1 for _ in (R/'data/judgment_repeats').rglob('*.json'))==sum(int(r['repeat_pairs_primary'])+int(r['repeat_pairs_excluded_protocol'])+int(r['repeat_pairs_left_out']) for r in camps)
personal=re.compile(r'/home/[A-Za-z]|/run/media/|/Users/[A-Za-z]|[A-Za-z]:\\\\Users\\\\|192\.168\.[0-9]|\b10\.[0-9]+\.[0-9]+\.[0-9]+\b')
skip={'.git','raw','judge_inputs','judgments','judgment_repeats','excluded_prior_memory_protocol'}
for p in R.rglob('*'):
 if not p.is_file() or skip & set(p.relative_to(R).parts) or p.suffix in {'.gz','.png','.pdf','.svg','.zip'}:continue
 if p.name=='verify_release.py':continue  # holds the search pattern itself
 try:text=p.read_text(encoding='utf-8')
 except (UnicodeDecodeError,OSError):continue
 m=personal.search(text)
 assert not m,f'Personal or absolute path in {p.relative_to(R)}: {text[max(0,m.start()-20):m.end()+20]!r}'
print('PASS: 96,000 episodes; 9,600 judge decisions and inputs; 960 repeat pairs; relative paths only; no checkpoints or external symlinks.')
