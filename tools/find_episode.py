#!/usr/bin/env python3
"""Print the release file and array index for an episode ID."""
import csv,gzip,sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
if len(sys.argv)!=2:raise SystemExit('Usage: python3 tools/find_episode.py EPISODE_ID')
with (R/'data/raw_release_manifest.csv').open(newline='') as f:lookup={r['source']:r['release_path'] for r in csv.DictReader(f)}
with gzip.open(R/'data/inventory/episodes.csv.gz','rt') as f:
 for row in csv.DictReader(f):
  if row['episode_id']==sys.argv[1]:
   print('Raw file:',lookup[row['source']]);print('Index in single_results:',row['trajectory_index']);print('Cell:',*[row[x] for x in ('model','task','difficulty','condition','history_policy')]);break
 else:raise SystemExit('Episode ID not found')
