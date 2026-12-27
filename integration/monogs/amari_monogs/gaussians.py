"""Stable identities for MonoGS's Gaussians, which upstream addresses by row only."""

import numpy as np
import torch


def with_identities(base):
    """Subclasses GaussianModel. Every row change goes through the two overridden methods."""

    class IdentifiedGaussians(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ids = torch.empty(0, dtype=torch.long, device="cuda")
            self.next_id = 0
            self.map_version = 0

        def prune_points(self, mask):
            super().prune_points(mask)
            self.ids = self.ids[~mask]
            self.map_version += 1

        def densification_postfix(self, new_xyz, *args, **kwargs):
            super().densification_postfix(new_xyz, *args, **kwargs)
            count = new_xyz.shape[0]
            fresh = torch.arange(self.next_id, self.next_id + count, device=self.ids.device)
            self.ids = torch.cat([self.ids, fresh])
            self.next_id += count
            self.map_version += 1

        def rows_of(self, ids):
            """Rows of the given identities. Raises if one is not in the map."""
            ids = torch.as_tensor(ids, dtype=torch.long, device=self.ids.device)
            order = torch.argsort(self.ids)
            position = torch.searchsorted(self.ids[order], ids)
            rows = order[position.clamp(max=max(len(order) - 1, 0))] if len(order) else position
            if len(ids) and (not len(order) or not torch.equal(self.ids[rows], ids)):
                raise KeyError("a decision refers to Gaussians that are not in the map")
            return rows

        def parameters_of(self, ids):
            rows = self.rows_of(ids)
            with torch.no_grad():
                return {
                    "ids": np.ascontiguousarray(ids, dtype=np.int64),
                    "position": self._xyz[rows].cpu().numpy(),
                    "scale": self.get_scaling[rows].expand(-1, 3).contiguous().cpu().numpy(),
                    "rotation": self.get_rotation[rows].cpu().numpy(),
                    "opacity": self.get_opacity[rows, 0].cpu().numpy(),
                    "appearance": self.get_features[rows].flatten(1).cpu().numpy(),
                    "keyframe": self.unique_kfIDs[rows.cpu()].numpy().astype(np.int32),
                }

        def remove(self, ids):
            mask = torch.zeros(len(self.ids), dtype=torch.bool, device=self.ids.device)
            mask[self.rows_of(ids)] = True
            self.prune_points(mask)

        def insert(self, gaussians):
            """Adds Gaussians under the identities they carry."""
            count = len(gaussians["ids"])
            if count == 0:
                return
            ids = torch.from_numpy(gaussians["ids"]).to(self.ids.device)
            if torch.isin(ids, self.ids).any():
                raise KeyError("a decision inserts Gaussians that are already in the map")
            to = lambda key: torch.from_numpy(gaussians[key]).to(self.ids.device)
            features = to("appearance").reshape(count, -1, 3)
            opacity = to("opacity").clamp(1e-6, 1 - 1e-6)[:, None]
            first_fresh = self.next_id
            self.densification_postfix(
                to("position"),
                features[:, :1].contiguous(),
                features[:, 1:].contiguous(),
                self.inverse_opacity_activation(opacity),
                self.scaling_inverse_activation(to("scale"))[:, : self._scaling.shape[1]],
                to("rotation"),
                new_kf_ids=torch.from_numpy(gaussians["keyframe"]).int(),
                new_n_obs=torch.zeros(count).int(),
            )
            self.next_id = first_fresh
            self.ids[-count:] = ids

        def split(self, ids):
            """Densifies chosen Gaussians with upstream's own split rule."""
            chosen = torch.zeros((len(self.ids), 1), device=self.ids.device)
            chosen[self.rows_of(ids)] = 1.0
            # Extent zero makes upstream's size test accept every selected Gaussian.
            self.densify_and_split(chosen, 0.5, 0.0)

    return IdentifiedGaussians
