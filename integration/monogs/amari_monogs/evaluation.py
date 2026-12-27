"""Localisation and reconstruction metrics, following MonoGS's protocol where it defines one."""

import copy

import cv2
import numpy as np
import torch

EVALUATION_INTERVAL = 5  # as in MonoGS's eval_rendering


def camera_to_world(R, T):
    pose = np.eye(4)
    pose[:3, :3] = R.detach().double().cpu().numpy()
    pose[:3, 3] = T.detach().double().cpu().numpy()
    return np.linalg.inv(pose)


def align(estimate, reference, scale):
    """Least-squares similarity (Umeyama) from estimated to reference positions."""
    mean_e, mean_r = estimate.mean(0), reference.mean(0)
    e, r = estimate - mean_e, reference - mean_r
    U, S, Vt = np.linalg.svd(r.T @ e / len(e))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (e**2).sum(1).mean() if scale else 1.0
    return s, R, mean_r - s * R @ mean_e


def ate_rmse(estimate, reference, scale=False):
    e, r = estimate[:, :3, 3], reference[:, :3, 3]
    s, R, t = align(e, r, scale)
    return float(np.sqrt(((s * e @ R.T + t - r) ** 2).sum(1).mean()))


def rpe_rmse(estimate, reference, delta=1):
    """Translation in metres and rotation in degrees over `delta` frames."""
    translation, rotation = [], []
    for i in range(len(estimate) - delta):
        e = np.linalg.inv(estimate[i]) @ estimate[i + delta]
        r = np.linalg.inv(reference[i]) @ reference[i + delta]
        d = np.linalg.inv(r) @ e
        translation.append(np.linalg.norm(d[:3, 3]))
        rotation.append(np.degrees(np.arccos(np.clip((np.trace(d[:3, :3]) - 1) / 2, -1, 1))))
    rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
    return rms(translation), rms(rotation)


def trajectory_metrics(session):
    cameras = session.frontend.cameras
    frames = sorted(cameras)
    estimate = np.stack([camera_to_world(cameras[i].R, cameras[i].T) for i in frames])
    reference = np.stack([camera_to_world(cameras[i].R_gt, cameras[i].T_gt) for i in frames])
    monocular = session.config["Training"]["monocular"]
    keyframes = np.isin(frames, session.frontend.kf_indices)
    rpe_t, rpe_r = rpe_rmse(estimate, reference)
    return {
        "ate_cm": 100 * ate_rmse(estimate, reference, monocular),
        "ate_keyframes_cm": 100 * ate_rmse(estimate[keyframes], reference[keyframes], monocular),
        "rpe_cm": 100 * rpe_t,
        "rpe_deg": rpe_r,
        "frames": len(frames),
        "keyframes": int(keyframes.sum()),
    }


def rendering_metrics(session, gaussians):
    """PSNR, DSSIM, LPIPS and depth error on every fifth frame that is not a keyframe.

    DSSIM is (1 - SSIM) / 2. The depth error is the mean absolute difference between rendered and sensor
    depth where both exist: TUM RGB-D has no ground-truth surface.
    """
    from gaussian_splatting.gaussian_renderer import render
    from gaussian_splatting.utils.image_utils import psnr
    from gaussian_splatting.utils.loss_utils import ssim
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda()
    cameras, keyframes = session.frontend.cameras, set(session.frontend.kf_indices)
    values = {"psnr": [], "dssim": [], "lpips": [], "depth_l1_cm": [], "coverage": []}
    with torch.no_grad():
        for index in range(0, len(cameras) - 1, EVALUATION_INTERVAL):
            if index in keyframes:
                continue
            target, depth, _ = session.dataset[index]
            package = render(cameras[index], gaussians, session.pipe, session.background)
            image = package["render"].clamp(0, 1)
            valid = target > 0
            values["psnr"].append(psnr(image[valid][None], target[valid][None]).item())
            values["dssim"].append((1 - ssim(image[None], target[None]).item()) / 2)
            values["lpips"].append(lpips(image[None], target[None]).item())
            opacity = package["opacity"][0]
            values["coverage"].append((opacity > 0.5).float().mean().item())
            if depth is not None:
                sensor = torch.from_numpy(np.asarray(depth, np.float32)).cuda()
                both = (sensor > 0.01) & (opacity > 0.5)
                error = (package["depth"][0] / opacity.clamp(min=1e-6) - sensor).abs()
                values["depth_l1_cm"].append(100 * error[both].mean().item())
    return {k: float(np.mean(v)) for k, v in values.items() if v}


def with_history(session):
    """The active map plus everything the archive could restore."""
    gaussians = copy.deepcopy(session.backend.gaussians)
    if session.controller is not None:
        historical = session.controller.manager.historical()
        if len(historical["ids"]):
            with torch.no_grad():
                gaussians.insert(historical)
    return gaussians
