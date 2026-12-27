"""Replay the published R11 to R13 statistics on CPU with a shared worker limit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1",
       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
CHECKS = {
    "12": ["joint"],
    "13": ["i1", "i1_hierarchy", "indoor_score", "wild_score", "timing",
           "transfer_score", "wild_transfer", "transfer_scope", "rooms", "fast", "factor_score",
           "refit_score", "i1_spatial", "i1_vote", "i1_errors", "i1_pair", "i1_combined"],
}
NO_STAGE = {"round13_wild_transfer", "round13_transfer_scope", "round13_rooms",
            "round13_i1_errors", "round13_i1_pair"}


def command(name):
    return [sys.executable, "-B", str(HERE / (name + ".py"))]


def verify(name):
    cmd = command(name)
    if name not in NO_STAGE:
        cmd.append("verify")
    result = subprocess.run(cmd, cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace")
    if result.returncode:
        print(f"FAIL {name} (exit {result.returncode})\n{result.stdout[-2000:]}", flush=True)
        return False
    print("PASS", name, flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["all", "11", "12", "13"], default="all",
                        help="round to verify (default: all)")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3,
                        help="maximum simultaneous checks (default: 3)")
    args = parser.parse_args()
    success = True
    if args.group in ("all", "11"):
        # R11 manages its own pool and prints its own 25-check summary.
        print("Verifying R11", flush=True)
        cmd = command("round11_verify") + ["--jobs", str(args.jobs)]
        success = subprocess.run(cmd, cwd=ROOT, env=ENV).returncode == 0
        if not success:
            print("FAIL round11_verify", flush=True)
    for group, keys in CHECKS.items():
        if args.group not in ("all", group):
            continue
        print("Verifying R" + group, flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            passed = list(pool.map(verify, [f"round{group}_{key}" for key in keys]))
        print(f"R{group} verified {sum(passed)}/{len(keys)}", flush=True)
        success = success and all(passed)
    print("PASS" if success else "FAIL", "requested rounds", flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
