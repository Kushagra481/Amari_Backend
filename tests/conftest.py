"""Fixtures for the Python side. Run inside the MonoGS environment: `bash scripts/test_python.sh`."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "integration" / "monogs"))
DATASET = Path(
    os.environ.get("AMARI_TUM", Path.home() / "amari" / "data" / "tum" / "rgbd_dataset_freiburg1_desk")
)


@pytest.fixture(scope="session")
def session():
    """A short real MonoGS run under a tight budget, so that every kind of decision can occur."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("diff_gaussian_rasterization")
    if not torch.cuda.is_available() or not DATASET.is_dir():
        pytest.skip("needs a CUDA GPU and TUM RGB-D fr1_desk (set AMARI_TUM)")
    from amari_monogs import environment, harness
    from amari_monogs.controller import MemoryController

    previous = os.getcwd()
    os.chdir(environment.activate())
    config = harness.load_monogs_config("configs/rgbd/tum/fr1_desk.yaml", DATASET, mapping_iterations=30)
    config["Training"]["init_itr_num"] = 300
    config["Training"]["tracking_itr_num"] = 40
    run = harness.Session(config, seed=0, max_frames=24, controller=MemoryController({"budget": 7000}))
    run.run()
    yield run
    os.chdir(previous)


@pytest.fixture
def gaussians():
    """Two pairs of near-identical Gaussians and one that stands alone."""
    position = np.array([[0, 0, 2], [0.01, 0, 2], [0.5, 0, 2], [0.51, 0, 2], [-0.5, 0.3, 2]], np.float32)
    n = len(position)
    return {
        "ids": np.arange(n, dtype=np.int64),
        "position": position,
        "scale": np.full((n, 3), 0.02, np.float32),
        "rotation": np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1)),
        "opacity": np.full(n, 0.9, np.float32),
        "appearance": np.full((n, 3), 0.1, np.float32),
        "keyframe": np.zeros(n, np.int32),
    }


@pytest.fixture
def policy():
    return lambda **fields: json.dumps(fields)
