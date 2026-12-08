"""npz caches for the scripts' checkpoints: one file per result, keyed by the config it was made from.

A checkpoint file holds a dict of arrays plus the config it was made from: the CONFIG constants of the
pipeline modules it depends on (config_of), and the run's windows and frames. It is reused only when the
stored config matches the current one; otherwise it is computed again. The config's hash is in the file
name, so variants (such as the grid test's scans) sit side by side.

NOTE: the code itself is not in the config: delete temporal/cache/ after changing a pipeline step.
"""
import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import fields
from types import ModuleType

import numpy as np


#========================================#
# CONFIG
#========================================#

CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "cache"))    # temporal/cache, gitignored
KEY_HASH_LENGTH = 10            # hex characters of the config's hash in the file name
CONFIG_ENTRY = "_config"        # the npz entry holding the stored config
FOLDER_SUFFIX = "_DIR"          # constants naming a folder, left out of every config






#========================================#
# CONFIG KEYS
#========================================#

def _is_json(value: object) -> bool:
    """True if the value can be written as JSON (so it can be part of a config)."""
    try:
        json.dumps(value)
    except TypeError:
        return False
    return True


def config_of(*modules: ModuleType, **extra: object) -> dict:
    """Every JSON-able ALL_CAPS constant of the modules (their CONFIG), plus extra values, as one config dict.

    NOTE: folders (names ending in FOLDER_SUFFIX, such as DATA_DIR) are left out: where the files live does
    not change a result (SEQ and the video names do), and an absolute path's drive letter is C: or c:
    depending on how Python was started, which would miss every checkpoint.
    """
    config = {f"{module.__name__}.{name}": value for module in modules for name, value in vars(module).items()
              if name.isupper() and not name.endswith(FOLDER_SUFFIX) and _is_json(value)}
    config.update(extra)
    return config


def _cache_path(stem: str, config: dict) -> tuple[str, str]:
    """The cache file for a stem and config, and the config as one comparable string."""
    key = json.dumps(config, sort_keys=True)
    key_hash = hashlib.sha1(key.encode()).hexdigest()[:KEY_HASH_LENGTH]
    return os.path.join(CACHE_DIR, f"{stem}_{key_hash}.npz"), key






#========================================#
# CHECKPOINTS
#========================================#

def load_checkpoint(stem: str, config: dict) -> dict[str, np.ndarray] | None:
    """The arrays saved under stem with this config, or None if there are none."""
    path, key = _cache_path(stem, config)
    arrays = None
    if os.path.exists(path):
        with np.load(path) as stored:
            if str(stored[CONFIG_ENTRY]) == key:
                arrays = {name: stored[name] for name in stored.files if name != CONFIG_ENTRY}
    return arrays


def save_checkpoint(stem: str, config: dict, arrays: dict[str, np.ndarray]) -> None:
    """Save arrays under stem with this config (compressed; overwrites the same stem and config)."""
    path, key = _cache_path(stem, config)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **{CONFIG_ENTRY: key}, **arrays)


def checkpoints(files: dict[object, tuple[str, dict]], compute: Callable[[list], dict[object, dict]] | None
                ) -> dict[object, dict[str, np.ndarray]]:
    """{item: arrays} for every item in files ({item: (stem, config)}): loaded where cached, the rest computed.

    compute(missing items) -> {item: arrays} for those items, which are then saved; it gets every
    missing item at once (so tracking can run them in parallel). compute=None only loads, for the
    plot scripts: a missing item then raises.
    """
    arrays = {item: load_checkpoint(stem, config) for item, (stem, config) in files.items()}
    missing = [item for item, stored in arrays.items() if stored is None]
    if missing and compute is None:
        raise FileNotFoundError(f"no checkpoint {files[missing[0]][0]} with the current CONFIG: "
                                "run the check or run script that makes it first")
    if missing:
        computed = compute(missing)
        for item in missing:
            save_checkpoint(*files[item], computed[item])
        arrays.update(computed)
    return arrays


#----------# DATACLASSES #----------#

def to_arrays(record: object) -> dict[str, np.ndarray]:
    """A dataclass's fields, as a dict for save_checkpoint (arrays as is, plain values become 0-d arrays)."""
    return {field.name: getattr(record, field.name) for field in fields(record)}


def from_arrays(cls: type, arrays: dict[str, np.ndarray]) -> object:
    """A dataclass rebuilt from to_arrays' dict, as saved or as computed (0-d arrays back to plain values)."""
    values = {field.name: np.asarray(arrays[field.name]) for field in fields(cls)}
    return cls(**{name: value.item() if value.ndim == 0 else value for name, value in values.items()})
