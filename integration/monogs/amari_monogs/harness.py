"""Runs MonoGS's own FrontEnd.run and BackEnd.run in one process, in a fixed order.

Upstream runs the two loops as separate processes, so how many mapping iterations fall between two
frames depends on timing. That makes variants incomparable: a variant that is faster gets more
optimisation. Here every message to the backend is processed to completion before the frontend
continues (upstream's `single_thread` semantics), so all variants get the same number of iterations.
"""

import queue
import random
import time

import numpy as np
import torch
from munch import munchify

from . import environment, fast_camera


class _BackendOutbox:
    """The backend's view of the frontend queue. It looks empty so BackEnd.run cannot drain it."""

    def __init__(self, target, requests):
        self._target, self._requests = target, requests

    def put(self, message):
        self._target.put(message)
        self._requests.answered = True

    def empty(self):
        return True


class _SynchronousBackendQueue:
    """Delivers each message by running the unmodified BackEnd.run loop until it has answered.

    The loop is ended by a "stop" that becomes visible only once the backend has replied, because
    BackEnd.reset drains whatever is in the queue while handling "init".
    """

    def __init__(self):
        self._pending = queue.Queue()
        self.answered = False
        self.backend = None
        self.seconds = 0.0

    def put(self, message):
        if message[0] in ("pause", "unpause"):
            return
        if message[0] in ("init", "keyframe"):
            # Across processes a camera arrives without gradients; in one process the ones left by
            # tracking would leak into the first mapping step.
            for parameter in message[2].parameters():
                parameter.grad = None
        self._pending.put(message)
        self.answered = False
        start = time.perf_counter()
        self.backend.run()
        self.seconds += time.perf_counter() - start

    def get(self):
        if not self._pending.empty():
            return self._pending.get()
        self.answered = False
        return ["stop"]

    def empty(self):
        return self._pending.empty() and not self.answered


def seed_everything(seed):
    import open3d as o3d

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    o3d.utility.random.seed(seed)


def load_monogs_config(config_path, dataset_path, mapping_iterations=None):
    environment.activate()
    from utils.config_utils import load_config

    config = load_config(str(config_path))
    config["Dataset"]["dataset_path"] = str(dataset_path)
    config["Dataset"]["single_thread"] = True
    config["Training"]["single_thread"] = True
    config["Training"]["monocular"] = config["Dataset"]["sensor_type"] == "monocular"
    config["Results"].update(save_results=False, use_gui=False, save_dir=None)
    if mapping_iterations is not None:
        config["Training"]["mapping_itr_num"] = int(mapping_iterations)
    return config


class Session:
    def __init__(self, config, seed=0, max_frames=None, controller=None):
        environment.activate()
        from gaussian_splatting.scene.gaussian_model import GaussianModel
        from utils.dataset import load_dataset
        from utils.multiprocessing_utils import FakeQueue
        from utils.slam_backend import BackEnd
        from utils.slam_frontend import FrontEnd

        fast_camera.install()
        seed_everything(seed)
        self.config = config
        self.controller = controller
        model, opt, pipe = (munchify(config[k]) for k in ("model_params", "opt_params", "pipeline_params"))
        model.sh_degree = 3 if config["Training"]["spherical_harmonics"] else 0

        if controller is not None:
            model_class, backend_class = controller.classes(GaussianModel, BackEnd)
        else:
            model_class, backend_class = GaussianModel, BackEnd

        gaussians = model_class(model.sh_degree, config=config)
        gaussians.init_lr(6.0)
        self.dataset = load_dataset(model, model.source_path, config=config)
        if max_frames is not None:
            self.dataset.num_imgs = min(self.dataset.num_imgs, max_frames)
        gaussians.training_setup(opt)
        self.background = torch.zeros(3, device="cuda")
        self.pipe = pipe

        inbox = queue.Queue()
        self.requests = _SynchronousBackendQueue()
        self.frontend, self.backend = FrontEnd(config), backend_class(config)

        frontend = self.frontend
        frontend.dataset, frontend.background, frontend.pipeline_params = self.dataset, self.background, pipe
        frontend.frontend_queue, frontend.backend_queue = inbox, self.requests
        frontend.q_main2vis, frontend.q_vis2main = FakeQueue(), FakeQueue()
        frontend.set_hyperparams()

        backend = self.backend
        backend.gaussians, backend.background, backend.cameras_extent = gaussians, self.background, 6.0
        backend.pipeline_params, backend.opt_params = pipe, opt
        backend.frontend_queue, backend.backend_queue = _BackendOutbox(inbox, self.requests), self.requests
        backend.set_hyperparams()
        self.requests.backend = backend
        if controller is not None:
            controller.attach(self)

    def run(self):
        start = time.perf_counter()
        self.frontend.run()
        torch.cuda.synchronize()
        return time.perf_counter() - start
