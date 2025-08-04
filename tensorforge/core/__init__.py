"""
Core TensorForge functionality for MPO-based neural network compression.

This module contains the fundamental components for Matrix Product Operator
decomposition and neural network compression.
"""

from .mpo_layer import MPOLayer
from .decomposition import MPODecomposition
from .compression import TensorForge, compress_model
from .utils import analyze_model_for_compression, estimate_mpo_savings

__all__ = [
    "MPOLayer",
    "MPODecomposition", 
    "TensorForge",
    "compress_model",
    "analyze_model_for_compression",
    "estimate_mpo_savings",
] 