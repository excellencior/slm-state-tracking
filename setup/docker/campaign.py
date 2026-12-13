"""Prepare immutable RTX 5090 manifests, or execute one model's bundles."""
import argparse
import os
from pathlib import Path

from setup.manifest import load_yaml, materialize_manifest, write_or_validate_manifest
from setup.runner.run_matrix import run_bundle, _configure_console_logging

ROOT = Path('/workspace')
OUTPUT = Path('/output')
PROTOCOL = Path('setup/configs/experiments/dfs_no_stack_5090.yaml')
SPLIT = Path('setup/configs/splits/traversal_v1.json')
PROTOCOLS = {
    'dfs': PROTOCOL,
    'full': Path('setup/configs/experiments/symmetric_followup_5090.yaml'),
}


def manifests(root=ROOT, campaign='dfs'):
    from setup.manifest import expand_bundles
    protocol_path = root / PROTOCOLS[campaign]
    protocol = load_yaml(protocol_path)
    return [materialize_manifest(
        project_root=root, protocol_path=protocol_path,
        split_path=root / SPLIT, bundle_index=i,
    ) for i, _ in enumerate(expand_bundles(protocol))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--model')
    parser.add_argument('--campaign', choices=tuple(PROTOCOLS),
                        default=os.environ.get('CAMPAIGN_MODE', 'dfs'))
    args = parser.parse_args()
    resolved = manifests(campaign=args.campaign)
    for manifest in resolved:
        write_or_validate_manifest(
            OUTPUT / 'manifests' / f"bundle-{manifest['bundle_index']:02d}.json", manifest)
    if args.plan:
        seen = set()
        for manifest in resolved:
            model = manifest['bundle']['model']
            if model not in seen:
                print(f"{manifest['bundle_index']:02d} {model}")
                seen.add(model)
        return
    if args.model not in {m['bundle']['model'] for m in resolved}:
        parser.error('--model must name a protocol model')
    _configure_console_logging()
    for manifest in resolved:
        if manifest['bundle']['model'] == args.model:
            result = run_bundle(project_root=ROOT, manifest=manifest,
                                output_root=OUTPUT, api_base='http://server:8000/v1',
                                stop_after_instances=None, require_resume_marker=False)
            if result['state'] != 'complete':
                raise RuntimeError(f'Run stopped before completion: {result}')


if __name__ == '__main__':
    main()
