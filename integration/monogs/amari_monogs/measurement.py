"""Measures what a view's pose estimate rests on, using MonoGS's own rasterizer.

The rasterizer blends per-Gaussian colours, C(p) = sum_i w_i(p) c_i. The gradient of sum_p v(p) C(p) with
respect to c_i is therefore sum_p w_i(p) v(p). With v set to an entry of the per-pixel information matrix
F_p, this is that entry of the Gaussian's share A_i. A share has 36 distinct entries and a pass carries
three, so twelve backward passes give the shares of all Gaussians exactly, occlusion included.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

import amari


@dataclass
class ViewMeasurement:
    arguments: tuple
    ids: np.ndarray
    visual: np.ndarray
    touched: torch.Tensor
    observability: str


def world_to_camera(viewpoint):
    matrix = np.eye(4)
    matrix[:3, :3] = viewpoint.R.detach().cpu().numpy()
    matrix[:3, 3] = viewpoint.T.detach().cpu().numpy()
    return matrix


def photometric_mask(viewpoint, config):
    """The pixels of `get_loss_tracking_rgb`."""
    boundary = viewpoint.original_image.sum(dim=0) > config["Training"]["rgb_boundary_threshold"]
    return boundary & (viewpoint.grad_mask.reshape(boundary.shape) > 0)


def frame_information(viewpoint, package, config):
    """Per-pixel information of MonoGS's tracking residual for a rendered view."""
    flat = lambda t: t.detach().float().reshape(-1).cpu().numpy()
    monocular = config["Training"]["monocular"]
    return amari.pixel_information(
        size=(viewpoint.image_height, viewpoint.image_width),
        intrinsics=(viewpoint.fx, viewpoint.fy, viewpoint.cx, viewpoint.cy),
        color=flat(package["render"]),
        depth=flat(package["depth"]),
        opacity=flat(package["opacity"]),
        target=flat(viewpoint.original_image),
        target_depth=None if monocular else np.ascontiguousarray(viewpoint.depth, np.float32).reshape(-1),
        mask=photometric_mask(viewpoint, config).reshape(-1).cpu().numpy(),
        exposure=(viewpoint.exposure_a.item(), viewpoint.exposure_b.item()),
    )


def blend_shares(viewpoint, gaussians, images):
    """sum_p w_i(p) v(p) for every Gaussian i and every image v. `images` is K x H x W."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    settings = GaussianRasterizationSettings(
        image_height=int(viewpoint.image_height),
        image_width=int(viewpoint.image_width),
        tanfovx=math.tan(viewpoint.FoVx * 0.5),
        tanfovy=math.tan(viewpoint.FoVy * 0.5),
        bg=torch.zeros(3, device="cuda"),
        scale_modifier=1.0,
        viewmatrix=viewpoint.world_view_transform,
        projmatrix=viewpoint.full_proj_transform,
        projmatrix_raw=viewpoint.projection_matrix,
        sh_degree=0,
        campos=viewpoint.camera_center,
        prefiltered=False,
        debug=False,
    )
    xyz = gaussians.get_xyz.detach()
    colors = torch.zeros_like(xyz, requires_grad=True)
    zero = torch.zeros(3, device="cuda")
    image, *_ = GaussianRasterizer(settings)(
        means3D=xyz,
        means2D=torch.zeros_like(xyz),
        shs=None,
        colors_precomp=colors,
        opacities=gaussians.get_opacity.detach(),
        scales=gaussians.get_scaling.detach().expand(-1, 3),
        rotations=gaussians.get_rotation.detach(),
        cov3D_precomp=None,
        theta=zero,
        rho=zero,
    )
    shares = []
    for start in range(0, len(images), 3):
        chunk = images[start : start + 3]
        weights = torch.zeros_like(image)
        weights[: len(chunk)] = chunk
        (gradient,) = torch.autograd.grad(image, colors, weights, retain_graph=True)
        shares.append(gradient[:, : len(chunk)])
    return torch.cat(shares, dim=1)


def measure(view_id, viewpoint, gaussians, pipe, background, config):
    from gaussian_splatting.gaussian_renderer import render

    with torch.no_grad():
        package = render(viewpoint, gaussians, pipe, background)
    info = frame_information(viewpoint, package, config)
    opacity = package["opacity"][0].clamp(min=1e-6)
    planes = torch.from_numpy(info["planes"]).cuda() / opacity
    residual = torch.from_numpy(info["residual"]).cuda()
    extra = torch.stack([torch.ones_like(residual), residual])
    shares = blend_shares(viewpoint, gaussians, torch.cat([planes, extra]))
    seen = shares[:, 36] > 0
    shares = shares[seen].cpu().numpy()
    ids = gaussians.ids[seen].cpu().numpy()
    visual = np.ascontiguousarray(shares[:, 36])
    mask = photometric_mask(viewpoint, config)
    arguments = (
        view_id,
        world_to_camera(viewpoint),
        (viewpoint.fx, viewpoint.fy, viewpoint.cx, viewpoint.cy),
        (viewpoint.image_height, viewpoint.image_width),
        info["median_depth"],
        float(opacity.numel()),
        float(residual[mask].median()) if mask.any() else 0.0,
        info["total"],
        ids,
        np.ascontiguousarray(shares[:, :36]),
        visual,
        np.ascontiguousarray(shares[:, 37]),
    )
    return ViewMeasurement(arguments, ids, visual, package["n_touched"], info["observability"])
