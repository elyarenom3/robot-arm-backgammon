"""A trained LeRobot policy (ACT or SmolVLA) behind the DicePolicy interface.

`path` is the `pretrained_model` folder that `lerobot-train` writes (or a Hub repo id).
Its saved processors handle normalisation and moving tensors to the device, exactly as
in training, so all I do here is hand over the observation and take back the action.
I've written this against LeRobot 0.5.1.
"""

from __future__ import annotations

import numpy as np

from .skill import TASK


class LeRobotPolicy:
    def __init__(self, path: str, device: str = "cpu", task: str = TASK, robot_type: str = "roarm_m3"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.utils.control_utils import predict_action

        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.pretrained_path = path
        cfg.device = device
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.to(device)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}})
        # A policy fine-tuned with --rename_map (SmolVLA wants camera1, not overhead) keeps
        # the renaming in its preprocessor, so the old names have to get through to it.
        renames = {}
        for step in getattr(self.pre, "steps", []):
            renames.update(getattr(step, "rename_map", None) or {})
        self.keys = set(cfg.input_features) | set(renames)
        self.device = torch.device(device)
        self.task = task
        self.robot_type = robot_type
        self.name = f"{cfg.type}:{path}"
        self._predict = predict_action

    def reset(self) -> None:
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def act(self, obs: dict) -> np.ndarray:
        # Only what the policy was trained on: the gate also passes privileged extras
        # (where the die is) that a scripted policy uses and a learned one mustn't see.
        o = {k: np.asarray(v) for k, v in obs.items() if k in self.keys}
        a = self._predict(o, self.policy, self.device, self.pre, self.post, use_amp=False, task=self.task,
                          robot_type=self.robot_type)
        return np.asarray(a.detach().cpu().numpy(), np.float32).reshape(-1)


__all__ = ["LeRobotPolicy"]
