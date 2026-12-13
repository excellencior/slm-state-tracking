"""Prepare or submit two resumable H100 jobs across the selected protocols."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from setup.manifest import (
    atomic_write_json, expand_bundles, fingerprint, load_yaml,
    materialize_manifest, write_or_validate_manifest,
)
from setup.runner.run_matrix import (
    _all_cells_complete, _configure_console_logging, _run_directory, run_bundle,
)


def prepare(project_root: Path, config_path: Path):
    config = load_yaml(config_path)
    for field, variable in config.get('environment_overrides', {}).items():
        if field not in {'run_root', 'model_root', 'python', 'partition', 'gres'}:
            raise ValueError(f'Unsupported campaign environment override: {field}')
        if os.environ.get(variable):
            config[field] = os.environ[variable]
    if config['walltime'] != '20:00:00':
        raise ValueError('This campaign requires a 20:00:00 job limit')
    if not 0 < config['checkpoint_after_seconds'] <= 70200:
        raise ValueError('Checkpoint deadline must leave at least 30 minutes')
    lanes = config['lanes']
    if len(lanes) != 2 or any(not lane for lane in lanes):
        raise ValueError('Define exactly two nonempty lanes')
    models = [model for lane in lanes for model in lane]
    if len(models) != len(set(models)):
        raise ValueError('A model must belong to exactly one lane')
    entries = []
    for variant, relative in config['protocols'].items():
        protocol_path = (config_path.parent / relative).resolve()
        protocol = load_yaml(protocol_path)
        if set(models) != set(protocol['models']):
            raise ValueError('Every protocol model must be assigned to one lane')
        if protocol['checkpointing']['segment_walltime'] != config['walltime']:
            raise ValueError('Protocol and job walltimes must match')
        for index, bundle in enumerate(expand_bundles(protocol)):
            manifest = materialize_manifest(
                project_root=project_root, protocol_path=protocol_path,
                split_path=project_root / 'setup/configs/splits/traversal_v1.json',
                bundle_index=index,
            )
            entries.append({'variant': variant, 'manifest': manifest,
                            'lane': next(i for i, lane in enumerate(lanes) if bundle['model'] in lane)})
    # One server is reused across variants only when the serving contract matches.
    for model in models:
        contracts = {fingerprint({k: e['manifest'][k] for k in ('model', 'serving', 'generation')})
                     for e in entries if e['manifest']['bundle']['model'] == model}
        if len(contracts) != 1:
            raise ValueError(f'Incompatible server settings across variants for {model}')
    return config, entries


def write_plan(config, entries):
    root = Path(config['run_root'])
    contract = {**config, 'manifests': [e['manifest']['manifest_sha256'] for e in entries]}
    # Reject reusing a result root after a protocol, lane, or runtime change.
    write_or_validate_manifest(root / 'campaign.resolved.json', contract)
    for e in entries:
        m = e['manifest']
        write_or_validate_manifest(manifest_path(root, e), m)


def manifest_path(root, entry):
    return root / entry['variant'] / 'manifests' / f"bundle-{entry['manifest']['bundle_index']:02d}.json"


def submission_commands(project_root, config_path, config, lanes):
    for lane in lanes:
        values = {'USER': os.environ['USER'], 'PATH': '/usr/bin:/bin',
                  'PROJECT_ROOT': str(project_root), 'CAMPAIGN_CONFIG': str(config_path),
                  'LHM_PYTHON': config['python'], 'LHM_MODEL_ROOT': config['model_root'],
                  'LANE': str(lane)}
        # Carry resolved values into both jobs; later edits to .env cannot alter them.
        for field, variable in config.get('environment_overrides', {}).items():
            values[variable] = config[field]
        if any(',' in value or '\n' in value for value in values.values()):
            raise ValueError('Slurm export values cannot contain commas or newlines')
        export = ','.join(f'{k}={v}' for k, v in values.items())
        yield ['sbatch', '--parsable', f"--job-name={config.get('job_name_prefix', 'slm-sym')}-{lane}",
               f"--partition={config['partition']}", f"--gres={config['gres']}",
               f"--time={config['walltime']}", f'--chdir={project_root}',
               f"--output={config['run_root']}/slurm-lane-{lane}-%j.out",
               f"--error={config['run_root']}/slurm-lane-{lane}-%j.err",
               f'--export={export}', str(project_root / 'setup/scripts/slurm/h100_followup.sbatch')]


class StopRequest:
    def __init__(self):
        from aqa.benchmarks.benchmark import request_checkpoint
        self.requested = False
        self._request_checkpoint = request_checkpoint

    def __call__(self, *_):
        self.requested = True
        self._request_checkpoint()


def wait_for_server(server, api_base, stop, timeout=900):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not stop.requested:
        if server.poll() is not None:
            raise RuntimeError(f'vLLM exited during startup: {server.returncode}; inspect server log')
        try:
            with urlopen(f'{api_base}/models', timeout=5) as response:
                if response.status == 200:
                    return True
        except OSError:
            pass
        time.sleep(2)
    if stop.requested:
        return False
    raise TimeoutError('vLLM did not become healthy within 15 minutes')


def stop_server(server):
    # vLLM launches worker children: terminate the whole isolated process group.
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait(timeout=30)


def cuda_preflight(root):
    code = '''import torch
assert torch.cuda.is_available(), "CUDA unavailable"
assert torch.cuda.device_count() == 1, "Expected one allocated GPU"
x = torch.ones(1024, device="cuda")
torch.cuda.synchronize()
assert x.sum().item() == 1024
p = torch.cuda.get_device_properties(0)
assert "H100" in p.name, f"Expected H100, got {p.name}"
print(p.name, p.total_memory, "bytes; CUDA allocation passed")
'''
    result = subprocess.run([sys.executable, '-c', code], text=True, capture_output=True)
    (root / f"gpu-{os.environ.get('SLURM_JOB_ID', 'local')}.txt").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('CUDA preflight failed; inspect gpu-<job-id>.txt')
    print(result.stdout, flush=True)


def execute_lane(project_root, config, entries, lane):
    from setup.runner.serve import vllm_args, vllm_environment
    root = Path(config['run_root'])
    sys.path.insert(0, str(project_root / 'AQA-Bench'))
    _configure_console_logging()
    stop = StopRequest()
    status_path = root / f'lane-{lane}.status.json'
    selected = [e for e in entries if e['lane'] == lane]
    job_id = os.environ.get('SLURM_JOB_ID', str(os.getpid()))
    # Concurrent retries of the same lane must not touch shared checkpoints.
    with (root / f'lane-{lane}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        old_handlers = {s: signal.signal(s, stop) for s in
                        (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT, signal.SIGALRM)}
        signal.setitimer(signal.ITIMER_REAL, config['checkpoint_after_seconds'])
        try:
            pending = [e for e in selected if not _all_cells_complete(
                _run_directory(root / e['variant'], e['manifest']), e['manifest'])]
            if pending:
                cuda_preflight(root)
            port = 18000 + int(job_id) % 10000
            api_base = f'http://127.0.0.1:{port}/v1'
            for model in config['lanes'][lane]:
                group = [e for e in pending if e['manifest']['bundle']['model'] == model]
                if not group or stop.requested:
                    continue
                m = group[0]['manifest']
                command = vllm_args(m, project_root, port)
                environment = {**os.environ, **vllm_environment(m)}
                atomic_write_json(root / f'server-{lane}-{model}-{job_id}.json',
                                  {'argv': command, 'environment_overrides': vllm_environment(m)})
                log_path = root / f'server-{lane}-{model}-{job_id}.log'
                print(f'Lane {lane}: serving {model}; log: {log_path}', flush=True)
                with log_path.open('a') as log:
                    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                              env=environment, start_new_session=True)
                    try:
                        if not wait_for_server(server, api_base, stop):
                            break
                        for e in group:
                            if stop.requested:
                                break
                            m = e['manifest']
                            output_root = root / e['variant']
                            run_dir = _run_directory(output_root, m)
                            result = run_bundle(
                                project_root=project_root, manifest=m, output_root=output_root,
                                api_base=api_base, stop_after_instances=None,
                                require_resume_marker=run_dir.exists(), on_checkpoint_request=stop,
                                should_checkpoint=lambda: stop.requested,
                            )
                            if result['state'] == 'segment_complete':
                                stop.requested = True
                                break
                    finally:
                        stop_server(server)
            remaining = [e['manifest']['run_id'] for e in selected if not _all_cells_complete(
                _run_directory(root / e['variant'], e['manifest']), e['manifest'])]
            status = {'state': 'checkpointed' if remaining else 'complete',
                      'lane': lane, 'job_id': job_id, 'remaining_runs': remaining}
            atomic_write_json(status_path, status)
            print(json.dumps(status), flush=True)
        except Exception as error:
            atomic_write_json(status_path, {'state': 'failed', 'lane': lane, 'job_id': job_id,
                                           'error': repr(error)})
            raise
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for s, handler in old_handlers.items():
                signal.signal(s, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--lane', type=int, choices=(0, 1))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--submit', action='store_true')
    mode.add_argument('--execute', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    config_path = (args.config or project_root / 'setup/configs/h100_followup.yaml').resolve()
    config, entries = prepare(project_root, config_path)
    lanes = [args.lane] if args.lane is not None else [0, 1]
    if args.execute:
        if args.lane is None or 'SLURM_JOB_ID' not in os.environ:
            parser.error('--execute requires a Slurm allocation and --lane')
        write_plan(config, entries)
        execute_lane(project_root, config, entries, args.lane)
        return
    selected = [e for e in entries if e['lane'] in lanes]
    total = 0
    for variant in config['protocols']:
        cells = [c for e in selected if e['variant'] == variant for c in e['manifest']['cells']]
        count = sum(len(c['dataset']['indices']) for c in cells)
        total += count
        print(f'{variant}: {len(cells)} cells; {count} trajectories')
    print(f'Total scheduled scope: {total} trajectories')
    for lane in lanes:
        work = [e for e in entries if e['lane'] == lane]
        count = sum(len(c['dataset']['indices']) for e in work for c in e['manifest']['cells'])
        print(f"Lane {lane}: {', '.join(config['lanes'][lane])}; {count} trajectories; max 20 hours")
    if args.submit:
        write_plan(config, entries)
    for command in submission_commands(project_root, config_path, config, lanes):
        if args.submit:
            job_id = subprocess.check_output(command, text=True).strip()
            print(f'Submitted {job_id}', flush=True)
        else:
            print(shlex.join(command))
    if not args.submit:
        print('Preview only. Add --submit to submit exactly these jobs.')


if __name__ == '__main__':
    main()
