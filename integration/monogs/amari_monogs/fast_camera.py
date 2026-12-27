"""Closed forms for three MonoGS camera helpers, applied by the harness to every variant alike.

MonoGS inverts 4x4 matrices on the GPU several times per tracking iteration. With its default arguments
`getWorld2View2` computes inv(inv(T)), which is T, and the camera centre of a rigid transform is -R^T t.
The pose update is evaluated on the CPU. The results agree with upstream to float rounding
(tests/test_monogs_integration.py) and no MonoGS file changes.
"""

import torch


def world_to_view(R, t, translate=None, scale=1.0):
    if scale != 1.0 or (translate is not None and bool(torch.any(translate != 0))):
        raise ValueError("Only the default translate and scale are supported")
    Rt = torch.zeros((4, 4), device=R.device)
    Rt[:3, :3] = R
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0
    return Rt


def camera_center(self):
    return -(self.R.T @ self.T).float()


def make_update_pose(SE3_exp):
    def update_pose(camera, converged_threshold=1e-4):
        with torch.no_grad():
            state = torch.cat(
                [camera.cam_trans_delta, camera.cam_rot_delta, camera.R.reshape(-1), camera.T]
            ).float().cpu()
            tau = state[:6]
            T_w2c = torch.eye(4)
            T_w2c[:3, :3] = state[6:15].reshape(3, 3)
            T_w2c[:3, 3] = state[15:18]
            new_w2c = (SE3_exp(tau) @ T_w2c).to(camera.R.device)
            camera.update_RT(new_w2c[:3, :3], new_w2c[:3, 3])
            camera.cam_rot_delta.data.fill_(0)
            camera.cam_trans_delta.data.fill_(0)
            return bool(tau.norm() < converged_threshold)

    return update_pose


def install():
    import gaussian_splatting.scene.gaussian_model as gaussian_model
    import utils.camera_utils as camera_utils
    import utils.pose_utils as pose_utils
    import utils.slam_backend as slam_backend
    import utils.slam_frontend as slam_frontend

    for module in (gaussian_model, camera_utils, slam_frontend):
        module.getWorld2View2 = world_to_view
    camera_utils.Camera.camera_center = property(camera_center)
    update = make_update_pose(pose_utils.SE3_exp)
    slam_frontend.update_pose = update
    slam_backend.update_pose = update
