"""Turns the runs of a suite into Markdown tables.

    python summarize.py runs/desk --reference significance

Differences are paired by seed. With few seeds they indicate a tendency and prove nothing.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

# key path, heading, decimals, whether larger is better
METRICS = [
    (("trajectory", "ate_cm"), "ATE cm", 2, False),
    (("trajectory", "rpe_cm"), "RPE cm", 2, False),
    (("trajectory", "rpe_deg"), "RPE deg", 2, False),
    (("rendering", "psnr"), "PSNR dB", 2, True),
    (("rendering", "lpips"), "LPIPS", 3, False),
    (("rendering", "dssim"), "DSSIM", 3, False),
    (("rendering", "depth_l1_cm"), "Depth L1 cm", 2, False),
]


def value(run, path):
    for key in path:
        run = run.get(key)
        if run is None:
            return float("nan")
    return run


def row(cells):
    return "| " + " | ".join(cells) + " |"


def table(headings):
    return [row(headings), row(["---"] * len(headings))]


def spread(values, digits):
    values = np.asarray(values, float)
    if np.isnan(values).all():
        return "-"
    deviation = f" ± {values.std(ddof=1):.{digits}f}" if len(values) > 1 else ""
    return f"{values.mean():.{digits}f}{deviation}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("--reference", default="significance", help="variant the paired differences refer to")
    args = parser.parse_args()
    groups = defaultdict(dict)
    for path in sorted(args.runs.glob("*.json")):
        run = json.loads(path.read_text())
        if "variant" in run:
            groups[run["variant"], run["budget"]][run["seed"]] = run
    if not groups:
        parser.error(f"no runs in {args.runs}")
    any_run = next(iter(next(iter(groups.values())).values()))
    sources = {r["source"] for g in groups.values() for r in g.values()}
    frames = {r["trajectory"]["frames"] for g in groups.values() for r in g.values()}
    print(f"Sequence `{any_run['sequence']}`, {'/'.join(map(str, sorted(frames)))} frames, "
          f"{any_run['mapping_iterations']} mapping iterations per keyframe, {any_run['gpu']}, "
          f"source {', '.join(sorted(sources))}.\n")

    order = ["baseline", "opacity", "significance", "hierarchy", "amari"]
    rank = lambda key: (key[1] or 0, order.index(key[0]) if key[0] in order else len(order), key[0])
    print("Mean ± standard deviation over seeds. Rendering uses the active map alone.\n")
    print("\n".join(table(["Budget", "Variant", "Seeds", *(m[1] for m in METRICS), "Gaussians, end", "Peak"])))
    for key in sorted(groups, key=rank):
        runs = list(groups[key].values())
        cells = [str(key[1] or "none"), key[0], str(len(runs))]
        cells += [spread([value(r, path) for r in runs], digits) for path, _, digits, _ in METRICS]
        cells += [f"{np.mean([r['gaussians'][k] for r in runs]):.0f}" for k in ("final", "peak")]
        print(row(cells))

    print(f"\nPaired difference to `{args.reference}` at the same budget and seed. "
          "In brackets: seeds in which the variant is better.\n")
    print("\n".join(table(["Budget", "Variant", *(m[1] for m in METRICS)])))
    for key in sorted(groups, key=rank):
        reference = groups.get((args.reference, key[1]))
        if key[0] == args.reference or not reference:
            continue
        seeds = sorted(set(groups[key]) & set(reference))
        cells = [str(key[1]), key[0]]
        for path, _, digits, larger in METRICS:
            d = np.array([value(groups[key][s], path) - value(reference[s], path) for s in seeds])
            better = int(((d > 0) if larger else (d < 0)).sum())
            cells.append(f"{d.mean():+.{digits}f} ({better}/{len(seeds)})" if len(d) else "-")
        print(row(cells))

    managed = [k for k in sorted(groups, key=rank) if k[1]]
    if managed:
        print("\nWhat the policy did, mean per run.\n")
        kinds = ["evict", "archive", "retrieve", "merge", "refine"]
        print("\n".join(table(["Budget", "Variant", *(k.capitalize() for k in kinds), "Uncertified", "Guarded updates",
                               "Archive KB", "PSNR with archive", "Seconds per update", "Update share of run"])))
        for key in managed:
            runs = list(groups[key].values())
            mean = lambda f: np.mean([f(r) for r in runs])
            cells = [str(key[1]), key[0]]
            cells += [f"{mean(lambda r: sum(u['counts'][k] for u in r['updates'])):.0f}" for k in kinds]
            cells.append(f"{mean(lambda r: sum(u['report']['uncertified'] for u in r['updates'])):.0f}")
            cells.append(f"{mean(lambda r: np.mean([u['report']['mode'] == 'Guarded' for u in r['updates']])):.0%}")
            cells.append(f"{mean(lambda r: r['archive_bytes'] / 1024):.0f}")
            cells.append(spread([value(r, ("rendering_with_history", "psnr")) for r in runs], 2))
            cost = lambda r: [sum(u["seconds"].values()) for u in r["updates"]]
            cells.append(f"{mean(lambda r: np.mean(cost(r))):.2f}")
            cells.append(f"{mean(lambda r: sum(cost(r)) / r['seconds']):.1%}")
            print(row(cells))


if __name__ == "__main__":
    main()
