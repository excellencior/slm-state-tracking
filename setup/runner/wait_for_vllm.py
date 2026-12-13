"""Wait for the job-local vLLM OpenAI endpoint without extra dependencies."""

from __future__ import annotations

import argparse
import time
from urllib.error import URLError
from urllib.request import urlopen


def wait_for_vllm(api_base: str, timeout_seconds: int, interval_seconds: float = 2.0) -> None:
    endpoint = f"{api_base.rstrip('/')}/models"
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urlopen(endpoint, timeout=min(10, timeout_seconds)) as response:
                if 200 <= response.status < 300:
                    return
                last_error = RuntimeError(f"HTTP {response.status}")
        except (OSError, URLError, RuntimeError) as error:
            last_error = error
        time.sleep(interval_seconds)
    raise TimeoutError(f"vLLM did not become ready at {endpoint}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    args = parser.parse_args()
    wait_for_vllm(args.api_base, args.timeout_seconds)
    print(f"vLLM ready: {args.api_base}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
