"""Amari against the real MonoGS code, rasterizer and data."""

import copy
import json

import numpy as np
import pytest


def newest_view(session):
    return session.backend.viewpoints[session.backend.current_window[0]]


def rendered(session, viewpoint, gaussians=None):
    import torch
    from gaussian_splatting.gaussian_renderer import render

    with torch.no_grad():
        return render(viewpoint, gaussians or session.backend.gaussians, session.pipe, session.background)


def at_perturbed_pose(viewpoint, tau, action):
    """Runs `action` with the camera moved by MonoGS's own exponential map."""
    import torch
    from utils.pose_utils import SE3_exp

    R, T = viewpoint.R.clone(), viewpoint.T.clone()
    pose = torch.eye(4, device="cuda")
    pose[:3, :3], pose[:3, 3] = R, T
    moved = SE3_exp(torch.tensor(tau, dtype=torch.float32, device="cuda")) @ pose
    viewpoint.update_RT(moved[:3, :3], moved[:3, 3])
    try:
        return action()
    finally:
        viewpoint.update_RT(R, T)


def test_tracking_and_mapping_still_work(session):
    from amari_monogs.evaluation import rendering_metrics, trajectory_metrics

    assert trajectory_metrics(session)["ate_cm"] < 5
    assert rendering_metrics(session, session.backend.gaussians)["psnr"] > 14


def test_every_update_ended_within_the_budget(session):
    log = session.controller.log
    assert len(log) >= 3
    budget = session.controller.policy["budget"]
    assert all(entry["active"] <= budget for entry in log)
    assert sum(sum(entry["counts"].values()) for entry in log) > 0


def test_identities_are_unique_and_parallel_to_the_rows(session):
    gaussians = session.backend.gaussians
    n = len(gaussians.get_xyz)
    assert len(gaussians.ids) == len(gaussians.ids.unique()) == n
    assert len(gaussians.unique_kfIDs) == len(gaussians.n_obs) == n
    for group in gaussians.optimizer.param_groups:
        assert len(group["params"][0]) == n
        assert len(gaussians.optimizer.state[group["params"][0]]["exp_avg"]) == n
    for visibility in session.backend.occ_aware_visibility.values():
        assert len(visibility) == n


def test_removed_gaussians_return_unchanged(session):
    import torch

    gaussians = copy.deepcopy(session.backend.gaussians)
    ids = gaussians.ids[::7].cpu().numpy()
    before = gaussians.parameters_of(ids)
    count, untouched = len(gaussians.ids), gaussians.ids[1].item()
    row = gaussians.get_xyz[1].clone()
    gaussians.remove(ids)
    with pytest.raises(KeyError):
        gaussians.remove(ids[:1])
    with torch.no_grad():
        gaussians.insert(before)
    with pytest.raises(KeyError):
        gaussians.insert(before)
    after = gaussians.parameters_of(ids)
    assert len(gaussians.ids) == count
    for key, value in before.items():
        np.testing.assert_allclose(after[key], value, rtol=1e-4, atol=1e-6, err_msg=key)
    assert torch.equal(gaussians.get_xyz[gaussians.rows_of([untouched])[0]], row)


def test_a_bad_decision_leaves_the_map_untouched(session):
    gaussians = session.backend.gaussians
    version = gaussians.map_version
    nothing = {"ids": np.array([], np.int64)}
    bad = {"remove": np.array([gaussians.ids[0].item(), 10**12]), "insert": nothing}
    with pytest.raises(KeyError):
        session.controller.apply(gaussians, bad)
    assert gaussians.map_version == version


def test_fast_camera_math_equals_upstream(session):
    import torch
    from utils.pose_utils import update_pose as upstream  # the harness replaces only the importers
    from utils.slam_frontend import update_pose as fast

    viewpoint = newest_view(session)
    view = viewpoint.world_view_transform
    torch.testing.assert_close(viewpoint.camera_center, view.inverse()[3, :3], atol=1e-5, rtol=1e-5)
    results = []
    for function in (upstream, fast):
        camera = copy.deepcopy(viewpoint)
        camera.cam_trans_delta.data[:] = torch.tensor([0.01, -0.02, 0.03])
        camera.cam_rot_delta.data[:] = torch.tensor([0.02, 0.01, -0.03])
        assert not function(camera)
        results.append(torch.cat([camera.R, camera.T[:, None]], dim=1).float())
    torch.testing.assert_close(*results, atol=1e-5, rtol=1e-5)


def test_shares_sum_to_the_information_of_the_view(session):
    from amari_monogs.measurement import measure

    b = session.backend
    view = measure(0, newest_view(session), b.gaussians, b.pipeline_params, b.background, b.config)
    total, shares = view.arguments[7], view.arguments[9]
    np.testing.assert_allclose(shares.sum(0), total, atol=1e-3 * np.abs(total).max())


def test_information_matches_finite_differences_of_the_rasterizer(session):
    """The transport model against the derivative of MonoGS's actual rendering."""
    import torch
    from amari_monogs.measurement import frame_information, photometric_mask

    viewpoint = newest_view(session)
    package = rendered(session, viewpoint)
    info = frame_information(viewpoint, package, session.config)
    step, columns = 3e-4, []
    for k in range(6):
        tau = np.zeros(6)
        tau[k] = step
        plus = at_perturbed_pose(viewpoint, tau, lambda: rendered(session, viewpoint)["render"])
        minus = at_perturbed_pose(viewpoint, -tau, lambda: rendered(session, viewpoint)["render"])
        columns.append((plus - minus) / (2 * step))
    jacobian = torch.stack(columns).double()
    opacity = package["opacity"][0].double()
    scale, _, correlation = info["noise"]
    inner = torch.zeros_like(opacity, dtype=torch.bool)
    inner[1:-1, 1:-1] = True
    use = photometric_mask(viewpoint, session.config) & inner & (opacity >= 0.5)
    weight = use * opacity**2 / (scale**2 * correlation)
    numeric = torch.einsum("achw,bchw,hw->ab", jacobian, jacobian, weight).cpu().numpy()
    upper = np.zeros((8, 8))
    upper[np.triu_indices(8)] = info["total"]
    analytic = upper[:6, :6]
    ratio = numeric.diagonal() / analytic.diagonal()
    # Central differences of a sharp image underestimate its gradient, hence the asymmetric range.
    assert (ratio > 0.8).all() and (ratio < 2.0).all(), ratio


def test_replay_skips_keyframes_whose_content_is_archived(session):
    controller = session.controller
    saved = controller.rendered, controller.away
    try:
        controller.rendered = {1: (np.array([1, 2]), np.array([1.0, 9.0])), 2: (np.array([3]), np.array([1.0]))}
        controller.away = {2}
        assert controller.hidden_keyframes([5]) == {1}
        assert controller.hidden_keyframes([1]) == set()
    finally:
        controller.rendered, controller.away = saved


def test_reports_are_complete(session):
    report = session.controller.log[-1]["report"]
    assert report["observability"]["rank"] == 6
    assert sum(report["importance"]) == report["active_before"]
    assert json.dumps(report)
