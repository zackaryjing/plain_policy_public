"""Minimal, explicit LIBERO HDF5 window reader.

The dataset owns storage conventions only.  It does not concatenate cameras, resize
images, normalize actions, or silently shift action labels.  In particular, sample ``t``
contains the observation at ``t`` and actions ``[t, t + horizon)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from plain_policy.contracts import ObservationBatch


ImageOrientation = Literal["stored", "upright"]


def _demo_number(name: str) -> tuple[int, str]:
    match = re.search(r"(\d+)$", name)
    return (int(match.group(1)), name) if match else (2**31 - 1, name)


def _task_from_path(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_demo"):
        stem = stem[:-5]
    return stem.replace("_", " ")


@dataclass(frozen=True)
class LiberoSample:
    """One causal policy-training window, without a batch dimension."""

    rgb: torch.Tensor  # [T, V, C, H, W], uint8
    proprio: torch.Tensor  # [8] = ee_states[6] + gripper_states[2]
    actions: torch.Tensor  # [H, 7]
    action_valid: torch.Tensor  # [H], bool
    language: str
    demo_key: str
    timestep: int
    future_rgb: torch.Tensor | None = None  # [F,V,C,H,W], starts one step after current


@dataclass(frozen=True)
class LiberoBatch:
    observation: ObservationBatch
    actions: torch.Tensor
    action_valid: torch.Tensor
    language: tuple[str, ...]
    demo_key: tuple[str, ...]
    timestep: torch.Tensor
    future_rgb: torch.Tensor | None = None  # [B,F,V,C,H,W]


class LiberoHDF5Dataset(Dataset[LiberoSample]):
    """Read full action chunks from one raw LIBERO demonstration file.

    LIBERO's raw camera arrays use the simulator storage orientation.  ``upright``
    applies the same 180-degree spatial rotation to every camera.  Keeping this choice
    in the constructor makes it impossible for train and rollout code to disagree
    accidentally.
    """

    camera_keys = {
        "agentview": "agentview_rgb",
        "eye_in_hand": "eye_in_hand_rgb",
    }

    def __init__(
        self,
        path: str | Path,
        *,
        horizon: int = 16,
        cameras: Sequence[str] = ("agentview", "eye_in_hand"),
        orientation: ImageOrientation = "upright",
        demo_ids: Sequence[int] | None = None,
        stride: int = 1,
        observation_frames: int = 1,
        frame_stride: int = 1,
        future_frames: int = 0,
        future_frame_stride: int = 1,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        self.horizon = int(horizon)
        self.cameras = tuple(cameras)
        self.orientation = orientation
        self.stride = int(stride)
        self.observation_frames = int(observation_frames)
        self.frame_stride = int(frame_stride)
        self.future_frames = int(future_frames)
        self.future_frame_stride = int(future_frame_stride)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.stride <= 0:
            raise ValueError("stride must be positive")
        if self.observation_frames <= 0:
            raise ValueError("observation_frames must be positive")
        if self.frame_stride <= 0:
            raise ValueError("frame_stride must be positive")
        if self.future_frames < 0:
            raise ValueError("future_frames must be non-negative")
        if self.future_frame_stride <= 0:
            raise ValueError("future_frame_stride must be positive")
        if not self.cameras:
            raise ValueError("at least one camera is required")
        unknown = set(self.cameras) - self.camera_keys.keys()
        if unknown:
            raise ValueError(f"unknown cameras: {sorted(unknown)}")
        if orientation not in ("stored", "upright"):
            raise ValueError(f"unknown image orientation {orientation!r}")

        selected_ids = None if demo_ids is None else set(int(i) for i in demo_ids)
        self.language = _task_from_path(self.path)
        self._index: list[tuple[str, int]] = []
        with h5py.File(self.path, "r") as handle:
            if "data" not in handle:
                raise ValueError(f"{self.path} has no /data group")
            demo_keys = sorted(handle["data"].keys(), key=_demo_number)
            for demo_key in demo_keys:
                number, _ = _demo_number(demo_key)
                if selected_ids is not None and number not in selected_ids:
                    continue
                demo = handle["data"][demo_key]
                self._validate_demo(demo, demo_key)
                length = int(demo["actions"].shape[0])
                # Only complete chunks enter the index: no implicit padding or mask bugs.
                # Future clips start after the observed frame to avoid an identity
                # target that leaks the current observation into the auxiliary loss.
                future_extent = self.future_frames * self.future_frame_stride + 1
                last_start = length - max(self.horizon, future_extent) + 1
                for timestep in range(0, last_start, self.stride):
                    self._index.append((demo_key, timestep))
        if not self._index:
            raise ValueError(
                f"no complete horizon-{self.horizon} windows found in {self.path}"
            )

    def _validate_demo(self, demo: h5py.Group, demo_key: str) -> None:
        required = [
            "actions",
            "obs/ee_states",
            "obs/gripper_states",
            *(f"obs/{self.camera_keys[camera]}" for camera in self.cameras),
        ]
        missing = [key for key in required if key not in demo]
        if missing:
            raise ValueError(f"{demo_key} is missing datasets: {missing}")
        length = int(demo["actions"].shape[0])
        mismatched = [key for key in required[1:] if demo[key].shape[0] != length]
        if mismatched:
            raise ValueError(
                f"{demo_key} arrays do not match actions length {length}: {mismatched}"
            )
        if demo["actions"].shape[1:] != (7,):
            raise ValueError(f"{demo_key}/actions must have trailing shape [7]")
        if demo["obs/ee_states"].shape[1:] != (6,):
            raise ValueError(f"{demo_key}/obs/ee_states must have trailing shape [6]")
        if demo["obs/gripper_states"].shape[1:] != (2,):
            raise ValueError(
                f"{demo_key}/obs/gripper_states must have trailing shape [2]"
            )

    def __len__(self) -> int:
        return len(self._index)

    @property
    def window_index(self) -> tuple[tuple[str, int], ...]:
        """Immutable ``(demo_key, timestep)`` metadata for deterministic splits."""

        return tuple(self._index)

    def indices_for_demo(self, demo_id: int) -> list[int]:
        demo_key = f"demo_{int(demo_id)}"
        return [index for index, item in enumerate(self._index) if item[0] == demo_key]

    def __getitem__(self, index: int) -> LiberoSample:
        demo_key, timestep = self._index[index]
        with h5py.File(self.path, "r") as handle:
            demo = handle["data"][demo_key]
            history = [
                max(0, timestep - offset * self.frame_stride)
                for offset in reversed(range(self.observation_frames))
            ]
            frames = []
            for frame_timestep in history:
                images = []
                for camera in self.cameras:
                    image = np.asarray(
                        demo[f"obs/{self.camera_keys[camera]}"][frame_timestep],
                        dtype=np.uint8,
                    )
                    if image.ndim != 3 or image.shape[-1] != 3:
                        raise ValueError(
                            f"{demo_key} camera {camera} at {frame_timestep} is not "
                            "[H,W,3]"
                        )
                    if self.orientation == "upright":
                        image = image[::-1, ::-1]
                    # Negative strides from rotation cannot be represented by torch.
                    images.append(
                        torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
                    )
                frames.append(torch.stack(images))

            ee = torch.from_numpy(
                np.asarray(demo["obs/ee_states"][timestep], dtype=np.float32)
            )
            gripper = torch.from_numpy(
                np.asarray(demo["obs/gripper_states"][timestep], dtype=np.float32)
            )
            actions = torch.from_numpy(
                np.asarray(
                    demo["actions"][timestep : timestep + self.horizon],
                    dtype=np.float32,
                )
            )
            future_rgb = None
            if self.future_frames:
                future_frames = []
                future_timesteps = (
                    timestep + offset * self.future_frame_stride
                    for offset in range(1, self.future_frames + 1)
                )
                for future_timestep in future_timesteps:
                    images = []
                    for camera in self.cameras:
                        image = np.asarray(
                            demo[f"obs/{self.camera_keys[camera]}"][future_timestep],
                            dtype=np.uint8,
                        )
                        if self.orientation == "upright":
                            image = image[::-1, ::-1]
                        images.append(
                            torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
                        )
                    future_frames.append(torch.stack(images))
                future_rgb = torch.stack(future_frames)
        return LiberoSample(
            rgb=torch.stack(frames),
            proprio=torch.cat((ee, gripper)),
            actions=actions,
            action_valid=torch.ones(self.horizon, dtype=torch.bool),
            language=self.language,
            demo_key=demo_key,
            timestep=timestep,
            future_rgb=future_rgb,
        )


def collate_libero(samples: Sequence[LiberoSample]) -> LiberoBatch:
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    observation = ObservationBatch(
        rgb=torch.stack([sample.rgb for sample in samples]),
        proprio=torch.stack([sample.proprio for sample in samples]),
    ).validate()
    future_rgb = None
    if any(sample.future_rgb is not None for sample in samples):
        if not all(sample.future_rgb is not None for sample in samples):
            raise ValueError("all samples must agree on future_rgb presence")
        future_rgb = torch.stack([sample.future_rgb for sample in samples])
    return LiberoBatch(
        observation=observation,
        actions=torch.stack([sample.actions for sample in samples]),
        action_valid=torch.stack([sample.action_valid for sample in samples]),
        language=tuple(sample.language for sample in samples),
        demo_key=tuple(sample.demo_key for sample in samples),
        timestep=torch.tensor([sample.timestep for sample in samples]),
        future_rgb=future_rgb,
    )
