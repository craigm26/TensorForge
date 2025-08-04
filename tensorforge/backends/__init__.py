"""
Backend integrations for TensorForge.

This module provides backend-specific implementations for different
deep learning frameworks (PyTorch, TensorFlow, etc.).
"""

from .base_backend import BaseBackend
from .pytorch_backend import PyTorchBackend

__all__ = [
    "BaseBackend",
    "PyTorchBackend",
] 