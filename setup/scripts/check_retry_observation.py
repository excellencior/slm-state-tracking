"""Check the versioned retry-observation run before copying or judging it."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
from setup.scripts.validate_results import validate_run


def check(root: Path, require_complete: bool = False) -> dict:
    plan = json.loads((root / 'campaign.resolved.json').read_text())
    paths = sorted(root.glob('*/manifests/bundle-*.json'))
    errors = []
    manifests = [(p, json.loads(p.read_text())) for p in paths]
    if len(manifests) != 32 or {p.parent.parent.name for p, _ in manifests} != {'raw_anchor', 'oracle_anchor'}:
        errors.append('Expected exactly 32 manifests across raw_anchor and oracle_anchor')
    if sorted(m['manifest_sha256'] for _, m in manifests) != sorted(plan['manifests']):
        errors.append('Manifest inventory differs from frozen campaign plan')
    completed = partial = cells = checked_retries = 0
    expected_files = set()
    for p, m in manifests:
        if m['execution'] != {'trajectory_concurrency': 64, 'retry_observation_policy': 'current_observation_v1'}:
            errors.append(f'Wrong execution policy: {p}')
        run = p.parent.parent / 'results/v1' / m['run_id']
        if require_complete:
            _, run_errors = validate_run(run)
            errors.extend(run_errors)
            saved = run / 'manifest.resolved.json'
            if saved.exists():
                actual_manifest = json.loads(saved.read_text())
                expected_manifest = dict(m)
                actual_manifest.pop('resolved_at_utc', None)
                expected_manifest.pop('resolved_at_utc', None)
                if actual_manifest != expected_manifest:
                    errors.append(f'Run manifest differs from planned manifest: {run}')
        for cell in m['cells']:
            final = run / 'cells' / cell['task'] / cell['difficulty'] / cell['condition'] / cell['history_policy'] / 'results_final.json'
            expected_files.add(final)
            if not final.exists():
                interim = final.with_name('results_interim.json')
                if interim.exists():
                    partial += len(json.loads(interim.read_text()).get('single_results', []))
                continue
            records = json.loads(final.read_text()).get('single_results', [])
            cells += 1
            completed += len(records)
            if not require_complete:
                continue
            for i, record in enumerate(records):
                history = record.get('history', {}).get('model_history', [])
                attempts = record.get('objective', {}).get('attempts', [])
                if not history:
                    errors.append(f'Missing recorded requests: {final} trajectory {i}')
                    continue
                for turn, pair in enumerate(history):
                    q = pair[0]
                    adj = re.search(r'Adjacent nodes: \[[^\]]*\]', q)
                    if adj is None:
                        errors.append(f'Missing adjacency: {final} trajectory {i} turn {turn}')
                    if turn and turn - 1 < len(attempts) and attempts[turn - 1]['outcome'] in {'invalid_action', 'format_failure'}:
                        previous = re.search(r'Adjacent nodes: \[[^\]]*\]', history[turn - 1][0])
                        checked_retries += 1
                        if previous is None or adj is None or adj.group() != previous.group():
                            errors.append(f'Retry changed observation: {final} trajectory {i} turn {turn}')
    extras = set(root.glob('*/results/v1/*/cells/**/results_final.json')) - expected_files
    if extras:
        errors.append(f'Unexpected result files: {len(extras)}')
    if require_complete and (cells != 64 or completed != 12800):
        errors.append(f'Incomplete: {cells}/64 cells, {completed}/12800 trajectories')
    return {'state': 'failed' if errors else ('complete' if cells == 64 and completed == 12800 else 'in_progress'),
            'complete_cells': cells, 'completed_trajectories': completed,
            'partial_cell_trajectories': partial, 'target_trajectories': 12800,
            'retry_observations_checked': checked_retries, 'errors': errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    result = check(args.root, args.require_complete)
    print(json.dumps(result, indent=2))
    return bool(result['errors'])


if __name__ == '__main__':
    raise SystemExit(main())
