"""Measures how well the removal model predicts the information of a map that was really reduced.

Removes sets of Gaussians from a real MonoGS map, renders again and compares the measured information with
the bounds `F - 2A(S)` and `F - A(S)`. The model ignores that removal uncovers what lies behind.

    python validate_model.py --dataset <tum sequence> --output runs/model.json
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TRANSLATION_PRIOR = ROTATION_PRIOR = 0.05  # PosePrior::default


def unpack(values):
    m = np.zeros((8, 8))
    m[np.triu_indices(8)] = values
    return m + np.triu(m, 1).T


def marginal(f, depth):
    exposure = f[6:, 6:] + np.eye(2)
    pose = f[:6, :6] - f[:6, 6:] @ np.linalg.solve(exposure, f[6:, :6])
    scale = np.array([depth] * 3 + [1.0] * 3)
    prior = np.diag([TRANSLATION_PRIOR**-2] * 3 + [ROTATION_PRIOR**-2] * 3)
    return pose * np.outer(scale, scale) + prior


def retained(reference, reduced):
    """Fractions of information kept: worst direction and geometric mean."""
    inverse = np.linalg.inv(np.linalg.cholesky(reference))
    values = np.linalg.eigvalsh(inverse @ reduced @ inverse.T).clip(1e-9)
    return float(values.min()), float(np.exp(np.log(values).mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=30)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output, dataset = args.output.resolve(), args.dataset.resolve()

    from amari_monogs import environment, harness
    from amari_monogs.controller import MemoryController
    from amari_monogs.measurement import measure

    os.chdir(environment.activate())
    config = harness.load_monogs_config("configs/rgbd/tum/fr1_desk.yaml", dataset, 50)
    unlimited = MemoryController({"budget": 10**7, "refinement": False})
    session = harness.Session(config, seed=0, max_frames=args.frames, controller=unlimited)
    session.run()
    b = session.backend
    view = b.current_window[0]

    def measured(gaussians):
        return measure(view, b.viewpoints[view], gaussians, b.pipeline_params, b.background, b.config)

    full = measured(b.gaussians)
    depth, total, ids = full.arguments[4], unpack(full.arguments[7]), full.ids
    shares, visual = full.arguments[9].astype(np.float64), full.visual
    # Noise and correlation are re-estimated per render, and removing Gaussians changes them. `measured`
    # restores the original noise scale, which is what the bounds are about; `with_noise` keeps the new one.
    from amari_monogs import measurement

    def scale_of(gaussians):
        from gaussian_splatting.gaussian_renderer import render
        import torch

        with torch.no_grad():
            package = render(b.viewpoints[view], gaussians, b.pipeline_params, b.background)
        s, _, kappa = measurement.frame_information(b.viewpoints[view], package, b.config)["noise"]
        return s * s * kappa

    base = scale_of(b.gaussians)
    reference = marginal(total, depth)
    trace = shares[:, [0, 8, 15, 21, 26, 30]].sum(1)
    rng = np.random.default_rng(0)
    orders = {
        "random": rng.permutation(len(ids)),
        "smallest visual": np.argsort(visual),
        "smallest pose": np.argsort(trace),
    }
    rows = []
    print(f"{'removed':>8} {'order':<16} {'lower':>7} {'upper':>7} {'measured':>9} {'with noise':>11}   (information kept, mean over directions)")
    for fraction in (0.02, 0.05, 0.1, 0.2, 0.4):
        for name, order in orders.items():
            chosen = order[: int(fraction * len(ids))]
            removed = unpack(shares[chosen].sum(0))
            reduced = copy.deepcopy(b.gaussians)
            reduced.remove(ids[chosen])
            again = measured(reduced)
            with_noise = unpack(again.arguments[7])
            f = with_noise * scale_of(reduced) / base
            row = {"fraction": fraction, "order": name}
            for key, matrix in (("lower", total - 2 * removed), ("upper", total - removed), ("measured", f), ("with_noise", with_noise)):
                row[f"{key}_worst"], row[f"{key}_mean"] = retained(reference, marginal(matrix, depth))
            rows.append(row)
            print(f"{fraction:>8.0%} {name:<16} {row['lower_mean']:>7.3f} {row['upper_mean']:>7.3f} {row['measured_mean']:>9.3f} {row['with_noise_mean']:>11.3f}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"gaussians": len(ids), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
