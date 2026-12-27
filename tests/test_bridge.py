"""The Python module on its own: no GPU and no MonoGS."""

import json

import numpy as np
import pytest

amari = pytest.importorskip("amari")


def select(gaussians, ids):
    rows = np.searchsorted(gaussians["ids"], ids)
    return {k: v[rows] for k, v in gaussians.items()}


def begin(manager, g, version=0, window=()):
    manager.begin(version, g["ids"], g["position"], g["opacity"], list(window))


def frame(height=48, width=64, **changes):
    y, x = np.mgrid[:height, :width].astype(np.float32)
    image = np.stack([0.5 + 0.2 * np.sin(0.5 * x) * np.cos(0.4 * y)] * 3).astype(np.float32)
    rng = np.random.default_rng(0)
    values = dict(
        size=(height, width),
        intrinsics=(60.0, 60.0, 32.0, 24.0),
        color=image.reshape(-1),
        depth=np.full(height * width, 2, np.float32),
        opacity=np.ones(height * width, np.float32),
        target=(image + rng.laplace(0, 0.02, image.shape)).astype(np.float32).reshape(-1),
        target_depth=None,
        mask=np.ones(height * width, bool),
        exposure=(0.0, 0.0),
    )
    return {**values, **changes}


def test_pixel_information_is_consistent():
    info = amari.pixel_information(**frame())
    assert info["planes"].shape == (36, 48, 64)
    # Off-diagonal entries cancel, so rounding scales with the largest entry and not with each one.
    largest = np.abs(info["total"]).max()
    np.testing.assert_allclose(info["planes"].sum((1, 2)), info["total"], atol=1e-6 * largest)
    assert np.linalg.eigvalsh(info["pose_information"]).min() > 0
    summary = json.loads(info["observability"])
    assert summary["rank"] == 6 and summary["condition"] > 1


def test_wrong_shapes_raise():
    with pytest.raises(ValueError, match="expected length"):
        amari.pixel_information(**frame(depth=np.ones(5, np.float32)))
    # A non-contiguous view must not be read as if it were contiguous.
    with pytest.raises(Exception):
        amari.pixel_information(**frame(depth=np.full(48 * 64 * 2, 2, np.float32)[::2]))


def test_unknown_settings_raise(policy):
    with pytest.raises(ValueError, match="unknown field"):
        amari.MemoryManager(policy(bugdet=5))
    with pytest.raises(ValueError, match="budget"):
        amari.MemoryManager(policy(budget=0))


def test_an_update_merges_duplicates_and_respects_the_budget(gaussians, policy):
    manager = amari.MemoryManager(policy(budget=3, low_watermark=1.0, archive=False))
    begin(manager, gaussians)
    decision = manager.decide(select(gaussians, manager.plan()))
    assert sorted(sorted(children) for _, children in decision["merged"]) == [[0, 1], [2, 3]]
    assert len(decision["evict"]) == 0
    inserted = decision["insert"]
    assert (inserted["ids"] >= amari.FIRST_OWN_ID).all()
    np.testing.assert_allclose(np.sort(inserted["position"][:, 0]), [0.005, 0.505], atol=1e-5)
    assert inserted["appearance"].shape == (2, 3)
    manager.commit(1)
    assert manager.archived == 4  # originals are kept
    assert json.loads(decision["report"])["active_after"] == 3


def test_stale_versions_and_missing_parameters_raise(gaussians, policy):
    manager = amari.MemoryManager(policy(budget=3, low_watermark=1.0))
    begin(manager, gaussians, version=4)
    manager.plan()
    with pytest.raises(ValueError, match="not in the active map"):
        manager.decide(select(gaussians, np.array([], np.int64)))
    manager.abort()
    begin(manager, gaussians, version=4)
    manager.decide(select(gaussians, manager.plan()))
    with pytest.raises(ValueError, match="does not follow"):
        manager.commit(4)
    manager.commit(5)
    with pytest.raises(ValueError, match="does not follow"):
        begin(manager, gaussians, version=4)


def test_recording_is_written(gaussians, policy, tmp_path):
    path = tmp_path / "run.session"
    manager = amari.MemoryManager(policy(budget=3), str(path))
    begin(manager, gaussians)
    manager.decide(select(gaussians, manager.plan()))
    manager.commit(1)
    assert path.stat().st_size > 200
