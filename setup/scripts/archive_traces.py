#!/usr/bin/env python3
"""Archive completed trajectory records as JSONL-Zstandard without source deletion."""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import zstandard as zstd
    except ImportError as error:
        raise RuntimeError("zstandard is required for the protocol's trace.jsonl.zst archives") from error

    result_paths = sorted(args.run_dir.glob("**/results_final.json"))
    if not result_paths:
        parser.error("No completed result files found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=".tmp-", suffix=".zst", dir=args.output.parent)
    count = 0
    try:
        with os.fdopen(fd, "wb") as raw, zstd.ZstdCompressor(level=8).stream_writer(raw) as writer:
            for result_path in result_paths:
                result = json.loads(result_path.read_text(encoding="utf-8"))
                for index, single_result in enumerate(result.get("single_results", [])):
                    record = {
                        "source": str(result_path.relative_to(args.run_dir)),
                        "trajectory_index": index,
                        "metric": single_result.get("metric"),
                        "objective": single_result.get("objective"),
                        "output": single_result.get("output"),
                        "env": single_result.get("env"),
                        "history": single_result.get("history"),
                    }
                    writer.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
                    count += 1
        Path(temporary_name).replace(args.output)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    with args.output.open("rb") as raw, zstd.ZstdDecompressor().stream_reader(raw) as reader:
        text_reader = io.TextIOWrapper(reader, encoding="utf-8")
        verified = sum(1 for line in text_reader if json.loads(line))
    if verified != count:
        raise RuntimeError(f"Archive verification failed: wrote {count} records, reread {verified}")
    print(f"Archived and verified {count} trajectories to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
