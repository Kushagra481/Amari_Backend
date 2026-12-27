"""Runs MonoGS on a sequence with one memory policy and writes every metric as JSON.

    python run_experiment.py --dataset <tum sequence> --variant amari --budget 8000 --output runs/x.json
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def fingerprint():
    """Hash of the code and settings that determine a result: the Rust crates, the adapter, this file."""
    root = HERE.parents[1]
    files = [HERE / "run_experiment.py", HERE / "config.yaml", *(HERE / "amari_monogs").glob("*.py")]
    for crate in ("core", "fim", "memory", "policy", "bridge"):
        files += (root / "crates" / f"amari-{crate}" / "src").rglob("*.rs")
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(root).as_posix().encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def main():
    settings = yaml.safe_load((HERE / "config.yaml").read_text())
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--config", default="configs/rgbd/tum/fr1_desk.yaml", help="relative to the MonoGS checkout")
    parser.add_argument("--variant", required=True, choices=["baseline", *settings["variants"]])
    parser.add_argument("--budget", type=int, help="maximum number of Gaussians in the optimised map")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--mapping-iterations", type=int, default=settings["mapping_iterations"])
    parser.add_argument("--record", type=Path, help="write a session file for `amari-bench replay`")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.variant != "baseline" and not args.budget:
        parser.error("--budget is required for every variant except the baseline")
    output, dataset = args.output.resolve(), args.dataset.resolve()
    record = str(args.record.resolve()) if args.record else None

    source = fingerprint()
    from amari_monogs import environment, evaluation, harness

    os.chdir(environment.activate())
    config = harness.load_monogs_config(args.config, dataset, args.mapping_iterations)
    controller = None
    if args.variant != "baseline":
        from amari_monogs.controller import MemoryController

        policy = {**settings["policy"], **settings["variants"][args.variant], "budget": args.budget}
        controller = MemoryController(policy, settings["views_per_update"], record)

    import torch

    session = harness.Session(config, seed=args.seed, max_frames=args.frames, controller=controller)
    counts = []
    push = session.backend.push_to_frontend

    def counted(tag=None):
        push(tag)
        counts.append(len(session.backend.gaussians.get_xyz))
        frame = session.frontend.kf_indices[-1]
        print(f"frame {frame}/{len(session.dataset)}, {counts[-1]} Gaussians", flush=True)

    session.backend.push_to_frontend = counted
    seconds = session.run()
    result = {
        "variant": args.variant,
        "budget": args.budget,
        "seed": args.seed,
        "sequence": dataset.name,
        "mapping_iterations": args.mapping_iterations,
        "source": source,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "date": time.strftime("%Y-%m-%d"),
        "seconds": seconds,
        "backend_seconds": session.requests.seconds,
        "gaussians": {"final": counts[-1], "peak": max(counts), "per_keyframe": counts},
        "trajectory": evaluation.trajectory_metrics(session),
        "rendering": evaluation.rendering_metrics(session, session.backend.gaussians),
    }
    if controller is not None:
        result["policy"] = controller.policy
        result["archived"] = controller.manager.archived
        result["archive_bytes"] = controller.manager.archive_bytes
        result["updates"] = controller.log
        if controller.manager.archived:
            result["rendering_with_history"] = evaluation.rendering_metrics(session, evaluation.with_history(session))
    output.parent.mkdir(parents=True, exist_ok=True)
    # Written under another name first: a file with the final name is always complete.
    partial = output.with_suffix(".partial")
    partial.write_text(json.dumps(result, indent=1))
    partial.replace(output)
    print(json.dumps({k: result[k] for k in ("variant", "seconds", "trajectory", "rendering")}, indent=1))


if __name__ == "__main__":
    main()
