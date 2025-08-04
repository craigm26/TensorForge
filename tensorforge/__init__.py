"""
TensorForge - Quantum-Inspired Neural Network Compression

A cutting-edge neural network compression toolkit that leverages Matrix Product Operators (MPO)
to achieve unprecedented model efficiency while maintaining performance.

Example:
    >>> from tensorforge import TensorForge
    >>> forge = TensorForge()
    >>> compressed_model = forge.compress(model, target_compression=0.3)
"""

__version__ = "0.1.0"
__author__ = "TensorForge Contributors"
__email__ = "contributors@tensorforge.ai"
__license__ = "MIT"
__url__ = "https://github.com/tensorforge/tensorforge"

# Core imports
from .core.mpo_layer import MPOLayer
from .core.decomposition import MPODecomposition
from .core.compression import TensorForge, compress_model
from .core.utils import analyze_model_for_compression

# Backend imports
from .backends.pytorch_backend import PyTorchBackend
from .backends.base_backend import BaseBackend

# High-level API
__all__ = [
    # Core classes
    "TensorForge",
    "MPOLayer", 
    "MPODecomposition",
    
    # High-level functions
    "compress_model",
    "analyze_model_for_compression",
    
    # Backends
    "PyTorchBackend",
    "BaseBackend",
    
    # Version info
    "__version__",
    "__author__",
    "__email__",
    "__license__",
    "__url__",
]

# Package metadata
PACKAGE_NAME = "tensorforge"
DESCRIPTION = "Quantum-Inspired Neural Network Compression using Matrix Product Operators"
LONG_DESCRIPTION = __doc__

# Import warnings for optional dependencies
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    import warnings
    warnings.warn(
        "PyTorch is not installed. Some TensorForge features may not work properly.",
        ImportWarning
    )

try:
    import tensornetwork
    TENSORNETWORK_AVAILABLE = True
except ImportError:
    TENSORNETWORK_AVAILABLE = False
    import warnings
    warnings.warn(
        "TensorNetwork is not installed. TensorForge requires TensorNetwork for MPO operations.",
        ImportWarning
    )

# Version compatibility
def check_dependencies():
    """Check if all required dependencies are available."""
    issues = []
    
    if not TORCH_AVAILABLE:
        issues.append("PyTorch is required but not installed")
    
    if not TENSORNETWORK_AVAILABLE:
        issues.append("TensorNetwork is required but not installed")
    
    if issues:
        raise ImportError(
            f"TensorForge dependency issues: {'; '.join(issues)}. "
            "Please install missing dependencies with: pip install tensorforge[all]"
        )

# Optional: Check dependencies on import (can be disabled for development)
# check_dependencies() 