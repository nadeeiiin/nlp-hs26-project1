"""Shared infrastructure for notebooks: seeding, device, W&B init.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def set_seed(seed: int = 42) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def init_wandb(config: dict, name: str | None = None, **kwargs):
    import wandb
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    return wandb.init(
        project=os.environ.get("WANDB_PROJECT", "nlp-art-hs26-project1"),
        entity=os.environ.get("WANDB_ENTITY"),
        config=config,
        name=name,
        **kwargs,
    )
