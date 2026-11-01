# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

NAMES = (
    "TTIOM_MODEL_DIR",
    "TTIOM_DATA_DIR",
    "TTIOM_LOCK_DIR",
    "TTIOM_DEVICE_RESET",
    "TTIOM_CHECKPOINT_DIR",
    "TTIOM_ISTA_DIR",
)


class PathNotSet(RuntimeError):
    pass


def get(name: str) -> Path | None:
    if name not in NAMES:
        raise ValueError(f"{name} is not a path option; known: {', '.join(NAMES)}")
    value = os.environ.get(name)
    if not value:
        return None
    return Path(value).expanduser()


def require(name: str) -> Path:
    path = get(name)
    if path is None:
        raise PathNotSet(f'{name} is not set; see README "Path options"')
    return path


def model_dir() -> Path:
    return require("TTIOM_MODEL_DIR")


def data_dir() -> Path:
    return require("TTIOM_DATA_DIR")


def lock_dir() -> Path:
    return require("TTIOM_LOCK_DIR")


def device_reset() -> Path:
    return require("TTIOM_DEVICE_RESET")


def checkpoint_dir() -> Path:
    return require("TTIOM_CHECKPOINT_DIR")


def ista_dir() -> Path:
    return require("TTIOM_ISTA_DIR")
