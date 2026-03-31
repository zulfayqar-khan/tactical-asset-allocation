"""
utils.py -- Core infrastructure utilities for the Tactical Asset Allocation system.

Phase 1: Infrastructure. This module provides three foundational capabilities
used by every other module in the pipeline:

1. Configuration loading -- reads the master config.yaml file into a Python
   dictionary that is passed throughout the pipeline, ensuring all
   hyperparameters, paths, and thresholds are defined in one place.

2. Reproducibility setup -- fixes random seeds for Python, NumPy, and PyTorch,
   and enables PyTorch deterministic mode. This must be called at the top of
   every entry-point script so that results are reproducible across runs on
   the same operating system and hardware.

3. Directory management -- creates all required output directories
   (processed data, figures, tables, checkpoints) before any phase writes
   output files.

Cross-platform reproducibility note:
    Results may differ by approximately 5 percent across operating systems due
    to differences in the BLAS libraries used by NumPy and PyTorch. The reported
    results in this repository were produced on Windows 11 with Python 3.11.
    Re-running on the same machine with the same seed should reproduce results
    to within 0.01 Sharpe ratio.
"""

import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


# Absolute path to the project root directory, resolved relative to this file.
# All other path operations in the pipeline use this anchor so that scripts
# can be executed from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parent


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load the master configuration file and return it as a nested dictionary.

    The configuration file (config.yaml) is the single source of truth for all
    hyperparameters, date ranges, file paths, model architecture settings, and
    evaluation thresholds. No magic numbers should appear in any other module.

    Args:
        config_path: Optional file path override. If None, defaults to
                     PROJECT_ROOT/config.yaml.

    Returns:
        A nested dictionary representation of config.yaml.

    Raises:
        FileNotFoundError: If the configuration file does not exist at the
                           resolved path.
        yaml.YAMLError: If the file is not valid YAML.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seeds(config: Dict[str, Any] = None) -> None:
    """Fix all random number generator seeds for reproducibility.

    Sets seeds for Python's built-in random module, NumPy, and PyTorch.
    Also enables PyTorch's deterministic algorithm mode, which raises an
    error if a non-deterministic operation is attempted. This setting is
    stricter than simply fixing the seed: it guarantees bit-identical
    outputs on the same hardware.

    This function should be called once at the start of every pipeline
    script, before any numerical operations are performed.

    Args:
        config: Full configuration dictionary. If None, the configuration is
                loaded automatically from the default config.yaml path.
    """
    if config is None:
        config = load_config()

    seed_cfg = config["seeds"]
    python_seed = seed_cfg["python"]
    numpy_seed = seed_cfg["numpy"]
    torch_seed = seed_cfg["torch"]

    random.seed(python_seed)
    np.random.seed(numpy_seed)
    torch.manual_seed(torch_seed)
    torch.cuda.manual_seed_all(torch_seed)

    # Enforce deterministic operations: PyTorch will raise a RuntimeError if
    # a CUDA operation without a deterministic implementation is requested.
    # On CPU-only builds (as used in this project), this primarily affects
    # certain scatter/gather and reduction operations.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def ensure_directories(config: Dict[str, Any] = None) -> None:
    """Create all required output directories if they do not already exist.

    Directories are created with exist_ok=True so this function is safe to
    call multiple times. It creates all leaf directories and any missing
    intermediate parent directories.

    Args:
        config: Full configuration dictionary. If None, the configuration is
                loaded automatically from the default config.yaml path.
    """
    if config is None:
        config = load_config()

    for key in ["raw_data", "processed_data", "figures", "tables", "checkpoints"]:
        path = PROJECT_ROOT / config["paths"][key]
        path.mkdir(parents=True, exist_ok=True)
