# SPDX-License-Identifier: Apache-2.0
import os
import tempfile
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


def apply_tmp_dir() -> None:
    """Make this checkout's directory under TTIOM_TMP_DIR (when set and non-empty) this process's temp directory
    (TMPDIR, tempfile), creating it: TTIOM_TMP_DIR/<checkout dir name>, as the scripts do, so that scripts/clean-tmp
    can remove it. The checkout is this file's own (the package is installed editable).

    Not a path option in NAMES: environment only, and the scripts export it as TMPDIR themselves.
    """
    value = os.environ.get("TTIOM_TMP_DIR")
    if not value:
        return
    path = Path(value).expanduser() / Path(__file__).resolve().parents[3].name
    path.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(path)
    tempfile.tempdir = str(path)
