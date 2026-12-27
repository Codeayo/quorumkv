"""Start a 3-node QuorumKV cluster on localhost.

python scripts/local_cluster.py                 # run until Ctrl+C
python scripts/local_cluster.py --bench         # start, benchmark, stop
python scripts/local_cluster.py --no-fsync ...  # faster, NOT crash safe
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import urllib.request

CLUSTER = "1=127.0.0.1:7001:8001,2=127.0.0.1:7002:8002,3=127.0.0.1:7003:8003"


def wait_ready(timeout: float = 15.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            for port in (8001, 8002, 8003):
                urllib.request.urlopen(f"http://127.0.0.1:{port}/status", timeout=1).read()
            return
        except OSError:
            time.sleep(0.2)
    raise SystemExit("cluster did not come up")


def main() -> None:
    args = sys.argv[1:]
    data = tempfile.mkdtemp(prefix="quorumkv-")
    extra = ["--no-fsync"] if "--no-fsync" in args else []
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "quorumkv.cli",
                "serve",
                "--id",
                str(i),
                "--cluster",
                CLUSTER,
                "--data",
                f"{data}/n{i}",
                *extra,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for i in (1, 2, 3)
    ]
    try:
        wait_ready()
        print(f"cluster up (fsync {'off' if extra else 'on'}), data in {data}")
        if "--bench" in args:
            subprocess.run(
                [sys.executable, "-m", "quorumkv.cli", "put", "greeting", "hello"], check=True
            )
            subprocess.run([sys.executable, "-m", "quorumkv.cli", "get", "greeting"], check=True)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "quorumkv.cli",
                    "bench",
                    "--ops",
                    "3000",
                    "--concurrency",
                    "32",
                ],
                check=True,
            )
            return
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            p.terminate()
        for p in procs:
            p.wait(timeout=10)


if __name__ == "__main__":
    main()
