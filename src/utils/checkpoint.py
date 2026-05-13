"""
Checkpoint utilities for saving and loading PyTorch model weights.

Usage:
    from src.utils.checkpoint import save_checkpoint, load_checkpoint
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.config import DEVICE


def save_checkpoint(model: nn.Module, path: Path) -> None:
    """Save model state dict to *path*.

    Args:
        model: The PyTorch module whose weights to save.
        path:  Destination file path (usually a ``*.pt`` file).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(
    model: nn.Module,
    path: Path,
    strict: bool = True,
) -> nn.Module:
    """Load a state dict into *model* from *path*.

    Uses ``weights_only=True`` to avoid the PyTorch FutureWarning about
    pickle-based loading and to prevent arbitrary code execution.

    Args:
        model:  The PyTorch module to load weights into.
        path:   Source ``*.pt`` file written by :func:`save_checkpoint`.
        strict: Whether to strictly enforce that the keys in the state dict
                match the keys returned by ``model.state_dict()``.  Set to
                ``False`` when loading a checkpoint whose classification head
                has a different number of labels.

    Returns:
        The same *model* instance with weights loaded in-place.
    """
    state_dict = torch.load(Path(path), map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict, strict=strict)
    return model
