"""Makes an external MonoGS checkout importable. Nothing in that checkout is modified."""

import os
import sys
import types
from pathlib import Path

COMPAT = Path(__file__).resolve().parents[1] / "compat"


def monogs_root():
    root = Path(os.environ.get("MONOGS_ROOT", Path.home() / "amari-monogs" / "MonoGS"))
    if not (root / "utils" / "slam_backend.py").is_file():
        raise FileNotFoundError(
            f"No MonoGS checkout at {root}. Run scripts/setup_monogs_env.sh or set MONOGS_ROOT."
        )
    return root


def activate():
    root = monogs_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        import simple_knn._C  # noqa: F401
    except ImportError:
        sys.modules.pop("simple_knn", None)
        sys.path.append(str(COMPAT))
    # evo selects a Tk window backend on import, which fails on a headless machine.
    from evo.tools.settings import SETTINGS

    SETTINGS.plot_backend = "Agg"
    try:
        import wandb  # noqa: F401
    except ImportError:
        # MonoGS imports wandb at module level for logging; the harness keeps its own records.
        stub = types.ModuleType("wandb")
        stub.log = lambda *args, **kwargs: None
        sys.modules["wandb"] = stub
    return root
