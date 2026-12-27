"""Runs Amari inside MonoGS's backend, once per keyframe, after mapping and before the frontend syncs."""

import json
import time

import numpy as np
import torch

import amari

from .gaussians import with_identities
from .measurement import measure

# A keyframe is left out of MonoGS's random replay once this much of what it showed is archived.
# Otherwise the optimiser would stretch the remaining Gaussians over the gap.
REPLAY_ARCHIVED_LIMIT = 0.05


class MemoryController:
    def __init__(self, policy, views_per_update=3, record=None):
        self.policy = dict(policy)
        self.views_per_update = views_per_update
        self.record = record
        self.manager = None
        self.log = []
        self.cursor = 0
        self.rendered = {}  # keyframe -> (ids, rendered mass) when last measured
        self.away = set()

    def classes(self, gaussian_model, backend):
        controller = self

        class ManagedBackEnd(backend):
            def push_to_frontend(self, tag=None):
                if tag == "keyframe":
                    controller.step(self)
                super().push_to_frontend(tag)

            def map(self, current_window, prune=False, iters=1):
                hidden = controller.hidden_keyframes(current_window)
                if not hidden:
                    return super().map(current_window, prune=prune, iters=iters)
                everything = self.viewpoints
                self.viewpoints = {k: v for k, v in everything.items() if k not in hidden}
                try:
                    return super().map(current_window, prune=prune, iters=iters)
                finally:
                    self.viewpoints = everything

        return with_identities(gaussian_model), ManagedBackEnd

    def attach(self, session):
        self.manager = amari.MemoryManager(json.dumps(self.policy), self.record)
        self.policy = json.loads(self.manager.config())

    def hidden_keyframes(self, window):
        if not self.away:
            return set()
        away = np.fromiter(self.away, dtype=np.int64)
        hidden = set()
        for keyframe, (ids, mass) in self.rendered.items():
            if keyframe in window or not mass.sum():
                continue
            if mass[np.isin(ids, away)].sum() > REPLAY_ARCHIVED_LIMIT * mass.sum():
                hidden.add(keyframe)
        return hidden

    def views_to_measure(self, window):
        """The newest keyframe always, the rest of the window in turn."""
        others = window[1:]
        count = min(self.views_per_update - 1, len(others))
        chosen = [others[(self.cursor + i) % len(others)] for i in range(count)]
        self.cursor += count
        return [window[0], *chosen]

    def step(self, backend):
        gaussians, window = backend.gaussians, list(backend.current_window)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            ids = gaussians.ids.cpu().numpy()
            positions = gaussians.get_xyz.cpu().numpy()
            opacities = gaussians.get_opacity[:, 0].cpu().numpy()
        version = gaussians.map_version
        self.manager.begin(version, ids, positions, opacities, window)
        try:
            for keyframe in self.views_to_measure(window):
                view = measure(
                    keyframe, backend.viewpoints[keyframe], gaussians,
                    backend.pipeline_params, backend.background, backend.config,
                )
                self.manager.observe(*view.arguments)
                self.rendered[keyframe] = (view.ids, view.visual)
            torch.cuda.synchronize()
            measured = time.perf_counter()
            needed = self.manager.plan()
            decision = self.manager.decide(gaussians.parameters_of(needed))
            decided = time.perf_counter()
            if gaussians.map_version != decision["version"]:
                raise RuntimeError("the map changed while a decision was pending")
            changed = self.apply(gaussians, decision)
        except Exception:
            self.manager.abort()
            raise
        if not changed:
            gaussians.map_version += 1
        self.manager.commit(gaussians.map_version)
        if len(decision["refine"]):
            gaussians.split(decision["refine"])
        if changed or len(decision["refine"]):
            self.refresh_visibility(backend, window)
        self.away.update(decision["archive"].tolist())
        self.away.difference_update(decision["retrieve"].tolist())
        torch.cuda.synchronize()
        end = time.perf_counter()
        self.log.append(
            {
                "keyframe": int(window[0]),
                "counts": {
                    "evict": len(decision["evict"]),
                    "archive": len(decision["archive"]),
                    "merge": len(decision["merged"]),
                    "retrieve": len(decision["retrieve"]),
                    "refine": len(decision["refine"]),
                },
                "active": len(gaussians.ids),
                "seconds": {
                    "measure": measured - start,
                    "decide": decided - measured,
                    "apply": end - decided,
                },
                "report": json.loads(decision["report"]),
            }
        )

    @staticmethod
    def apply(gaussians, decision):
        """Validates everything before the first change, so a bad decision leaves the map as it was."""
        remove, insert = decision["remove"], decision["insert"]
        gaussians.rows_of(remove)
        if np.isin(insert["ids"], gaussians.ids.cpu().numpy()).any():
            raise KeyError("a decision inserts Gaussians that are already in the map")
        if len(remove):
            gaussians.remove(remove)
        gaussians.insert(insert)
        return bool(len(remove) or len(insert["ids"]))

    @staticmethod
    def refresh_visibility(backend, window):
        """MonoGS keeps one visibility flag per row and keyframe, which a changed map invalidates."""
        from gaussian_splatting.gaussian_renderer import render

        with torch.no_grad():
            backend.occ_aware_visibility = {
                keyframe: (
                    render(
                        backend.viewpoints[keyframe], backend.gaussians,
                        backend.pipeline_params, backend.background,
                    )["n_touched"] > 0
                ).long()
                for keyframe in window
            }
