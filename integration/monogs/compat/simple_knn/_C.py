"""Stand-in for the `simple-knn` CUDA extension.

MonoGS uses one function from it, `distCUDA2`, to initialise Gaussian scales. The upstream repository
(gitlab.inria.fr/bkerbl/simple-knn) no longer resolves, so this computes the same quantity, the mean
squared distance to the three nearest neighbours, exactly. It is used only if the extension is absent.
"""

import torch
from scipy.spatial import cKDTree


def distCUDA2(points):
    xyz = points.detach().cpu().numpy()
    k = min(4, len(xyz))
    if k < 2:
        return torch.full((len(xyz),), 1e-7, device=points.device)
    distances, _ = cKDTree(xyz).query(xyz, k=k, workers=-1)
    mean_sq = (distances[:, 1:] ** 2).mean(axis=1)
    return torch.from_numpy(mean_sq).float().to(points.device)
