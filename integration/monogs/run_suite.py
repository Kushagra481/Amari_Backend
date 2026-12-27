"""Runs every combination of variant, budget and seed. Finished runs are skipped, so it can be resumed.

    python run_suite.py --dataset <tum sequence> --output runs/desk --budgets 8000 --seeds 0 1 2
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def main():
    variants = ["baseline", *yaml.safe_load((HERE / "config.yaml").read_text())["variants"]]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--variants", nargs="+", choices=variants, default=variants)
    parser.add_argument("--budgets", nargs="+", type=int, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--frames", type=int)
    parser.add_argument("--parallel", type=int, default=3, help="simultaneous runs; each needs about 1 GB of GPU memory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    jobs = []
    # Seeds vary slowest: an unfinished suite still compares all variants on the first seeds.
    for seed in args.seeds:
        for variant in args.variants:
            for budget in [None] if variant == "baseline" else args.budgets:
                name = f"{variant}-{budget}-{seed}" if budget else f"{variant}-{seed}"
                if not (args.output / f"{name}.json").exists():
                    jobs.append((name, variant, budget, seed))
    print(f"{len(jobs)} runs to do", flush=True)

    # The work is on the GPU; idle OpenMP threads would only spin and slow the other runs down.
    environment = {**os.environ, "OMP_NUM_THREADS": "2", "OMP_WAIT_POLICY": "PASSIVE", "RAYON_NUM_THREADS": "4"}

    def run(job):
        name, variant, budget, seed = job
        command = [sys.executable, HERE / "run_experiment.py", "--dataset", args.dataset, "--variant", variant,
                   "--seed", seed, "--output", args.output / f"{name}.json"]
        command += ["--budget", budget] if budget else []
        command += ["--frames", args.frames] if args.frames else []
        start = time.monotonic()
        with open(args.output / f"{name}.log", "w") as log:
            code = subprocess.run([str(c) for c in command], stdout=log, stderr=subprocess.STDOUT, env=environment).returncode
        print(f"{'ok    ' if code == 0 else 'FAILED'} {name} after {time.monotonic() - start:.0f} s", flush=True)
        return code

    with ThreadPoolExecutor(args.parallel) as pool:
        failures = sum(code != 0 for code in pool.map(run, jobs))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
