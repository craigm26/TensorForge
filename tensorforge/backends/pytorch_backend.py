"""
PyTorch backend implementation for TensorForge.

This module provides PyTorch-specific implementations of the backend interface
for TensorForge operations.
"""

from typing import Dict, List, Optional, Union, Any, Tuple
import torch
import torch.nn.functional as F
import numpy as np
from loguru import logger

from .base_backend import BaseBackend


class PyTorchBackend(BaseBackend):
    """
    PyTorch backend implementation for TensorForge.
    
    This class provides PyTorch-specific implementations of all backend
    operations required by TensorForge.
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize PyTorch backend.
        
        Args:
            device: Device to use for computations
        """
        super().__init__(device)
        
        # Validate device
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available, falling back to CPU")
            self.device = "cpu"
        elif device == "mps" and not hasattr(torch.backends, 'mps') or not torch.backends.mps.is_available():
            logger.warning("MPS requested but not available, falling back to CPU")
            self.device = "cpu"
    
    def create_tensor(self, data: Any, dtype: Optional[str] = None) -> torch.Tensor:
        """Create a PyTorch tensor.
        
        Args:
            data: Input data for tensor creation
            dtype: Data type for the tensor
            
        Returns:
            PyTorch tensor
        """
        if dtype is not None:
            dtype_map = {
                'float32': torch.float32,
                'float64': torch.float64,
                'int32': torch.int32,
                'int64': torch.int64,
                'bool': torch.bool,
            }
            torch_dtype = dtype_map.get(dtype, torch.float32)
        else:
            torch_dtype = None
        
        return torch.tensor(data, dtype=torch_dtype, device=self.device)
    
    def tensor_shape(self, tensor: torch.Tensor) -> Tuple[int, ...]:
        """Get the shape of a PyTorch tensor.
        
        Args:
            tensor: PyTorch tensor
            
        Returns:
            Tensor shape as tuple
        """
        return tuple(tensor.shape)
    
    def tensor_dtype(self, tensor: torch.Tensor) -> str:
        """Get the data type of a PyTorch tensor.
        
        Args:
            tensor: PyTorch tensor
            
        Returns:
            Tensor data type as string
        """
        dtype_map = {
            torch.float32: 'float32',
            torch.float64: 'float64',
            torch.int32: 'int32',
            torch.int64: 'int64',
            torch.bool: 'bool',
        }
        return dtype_map.get(tensor.dtype, str(tensor.dtype))
    
    def tensor_device(self, tensor: torch.Tensor) -> str:
        """Get the device of a PyTorch tensor.
        
        Args:
            tensor: PyTorch tensor
            
        Returns:
            Tensor device as string
        """
        return str(tensor.device)
    
    def move_tensor(self, tensor: torch.Tensor, device: str) -> torch.Tensor:
        """Move PyTorch tensor to specified device.
        
        Args:
            tensor: PyTorch tensor
            device: Target device
            
        Returns:
            Tensor on target device
        """
        return tensor.to(device)
    
    def tensor_to_numpy(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert PyTorch tensor to numpy array.
        
        Args:
            tensor: PyTorch tensor
            
        Returns:
            Numpy array
        """
        return tensor.detach().cpu().numpy()
    
    def numpy_to_tensor(self, array: np.ndarray, device: Optional[str] = None) -> torch.Tensor:
        """Convert numpy array to PyTorch tensor.
        
        Args:
            array: Numpy array
            device: Target device (optional)
            
        Returns:
            PyTorch tensor
        """
        target_device = device if device is not None else self.device
        return torch.from_numpy(array).to(target_device)
    
    def matmul(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Perform matrix multiplication.
        
        Args:
            a: First tensor
            b: Second tensor
            
        Returns:
            Result of matrix multiplication
        """
        return torch.matmul(a, b)
    
    def einsum(self, equation: str, *tensors: torch.Tensor) -> torch.Tensor:
        """Perform Einstein summation.
        
        Args:
            equation: Einstein summation equation
            *tensors: Tensors to contract
            
        Returns:
            Result of Einstein summation
        """
        return torch.einsum(equation, *tensors)
    
    def svd(self, tensor: torch.Tensor, full_matrices: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform Singular Value Decomposition.
        
        Args:
            tensor: Input tensor
            full_matrices: Whether to return full matrices
            
        Returns:
            Tuple of (U, S, V) matrices
        """
        return torch.svd(tensor, some=not full_matrices)
    
    def qr(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Perform QR decomposition.
        
        Args:
            tensor: Input tensor
            
        Returns:
            Tuple of (Q, R) matrices
        """
        return torch.qr(tensor)
    
    def norm(self, tensor: torch.Tensor, p: Optional[Union[int, str]] = None) -> torch.Tensor:
        """Calculate tensor norm.
        
        Args:
            tensor: Input tensor
            p: Norm type (optional)
            
        Returns:
            Norm value
        """
        if p is None:
            p = 2
        
        return torch.norm(tensor, p=p)
    
    def zeros(self, shape: Tuple[int, ...], dtype: Optional[str] = None) -> torch.Tensor:
        """Create tensor of zeros.
        
        Args:
            shape: Tensor shape
            dtype: Data type (optional)
            
        Returns:
            Zero tensor
        """
        if dtype is not None:
            dtype_map = {
                'float32': torch.float32,
                'float64': torch.float64,
                'int32': torch.int32,
                'int64': torch.int64,
                'bool': torch.bool,
            }
            torch_dtype = dtype_map.get(dtype, torch.float32)
        else:
            torch_dtype = torch.float32
        
        return torch.zeros(shape, dtype=torch_dtype, device=self.device)
    
    def ones(self, shape: Tuple[int, ...], dtype: Optional[str] = None) -> torch.Tensor:
        """Create tensor of ones.
        
        Args:
            shape: Tensor shape
            dtype: Data type (optional)
            
        Returns:
            Ones tensor
        """
        if dtype is not None:
            dtype_map = {
                'float32': torch.float32,
                'float64': torch.float64,
                'int32': torch.int32,
                'int64': torch.int64,
                'bool': torch.bool,
            }
            torch_dtype = dtype_map.get(dtype, torch.float32)
        else:
            torch_dtype = torch.float32
        
        return torch.ones(shape, dtype=torch_dtype, device=self.device)
    
    def randn(self, shape: Tuple[int, ...], dtype: Optional[str] = None) -> torch.Tensor:
        """Create tensor with random normal values.
        
        Args:
            shape: Tensor shape
            dtype: Data type (optional)
            
        Returns:
            Random normal tensor
        """
        if dtype is not None:
            dtype_map = {
                'float32': torch.float32,
                'float64': torch.float64,
                'int32': torch.int32,
                'int64': torch.int64,
                'bool': torch.bool,
            }
            torch_dtype = dtype_map.get(dtype, torch.float32)
        else:
            torch_dtype = torch.float32
        
        return torch.randn(shape, dtype=torch_dtype, device=self.device)
    
    def eye(self, n: int, dtype: Optional[str] = None) -> torch.Tensor:
        """Create identity matrix.
        
        Args:
            n: Matrix size
            dtype: Data type (optional)
            
        Returns:
            Identity matrix
        """
        if dtype is not None:
            dtype_map = {
                'float32': torch.float32,
                'float64': torch.float64,
                'int32': torch.int32,
                'int64': torch.int64,
                'bool': torch.bool,
            }
            torch_dtype = dtype_map.get(dtype, torch.float32)
        else:
            torch_dtype = torch.float32
        
        return torch.eye(n, dtype=torch_dtype, device=self.device)
    
    def reshape(self, tensor: torch.Tensor, shape: Tuple[int, ...]) -> torch.Tensor:
        """Reshape tensor.
        
        Args:
            tensor: Input tensor
            shape: Target shape
            
        Returns:
            Reshaped tensor
        """
        return tensor.reshape(shape)
    
    def transpose(self, tensor: torch.Tensor, dims: Optional[Tuple[int, ...]] = None) -> torch.Tensor:
        """Transpose tensor.
        
        Args:
            tensor: Input tensor
            dims: Transposition dimensions (optional)
            
        Returns:
            Transposed tensor
        """
        if dims is not None:
            return tensor.permute(dims)
        else:
            return tensor.t()
    
    def squeeze(self, tensor: torch.Tensor, dim: Optional[int] = None) -> torch.Tensor:
        """Remove dimensions of size 1.
        
        Args:
            tensor: Input tensor
            dim: Specific dimension to squeeze (optional)
            
        Returns:
            Squeezed tensor
        """
        if dim is not None:
            return tensor.squeeze(dim)
        else:
            return tensor.squeeze()
    
    def unsqueeze(self, tensor: torch.Tensor, dim: int) -> torch.Tensor:
        """Add dimension of size 1.
        
        Args:
            tensor: Input tensor
            dim: Dimension to add
            
        Returns:
            Tensor with added dimension
        """
        return tensor.unsqueeze(dim)
    
    def stack(self, tensors: List[torch.Tensor], dim: int = 0) -> torch.Tensor:
        """Stack tensors along a new dimension.
        
        Args:
            tensors: List of tensors to stack
            dim: Dimension to stack along
            
        Returns:
            Stacked tensor
        """
        return torch.stack(tensors, dim=dim)
    
    def cat(self, tensors: List[torch.Tensor], dim: int = 0) -> torch.Tensor:
        """Concatenate tensors along existing dimension.
        
        Args:
            tensors: List of tensors to concatenate
            dim: Dimension to concatenate along
            
        Returns:
            Concatenated tensor
        """
        return torch.cat(tensors, dim=dim)
    
    def is_available(self) -> bool:
        """Check if PyTorch backend is available.
        
        Returns:
            True if PyTorch is available, False otherwise
        """
        try:
            import torch
            return True
        except ImportError:
            return False
    
    def get_device_count(self) -> int:
        """Get number of available devices.
        
        Returns:
            Number of available devices
        """
        if torch.cuda.is_available():
            return torch.cuda.device_count()
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return 1  # MPS typically has one device
        else:
            return 1  # CPU
    
    def get_device_name(self, device: str) -> str:
        """Get device name.
        
        Args:
            device: Device identifier
            
        Returns:
            Device name
        """
        if device == "cpu":
            return "CPU"
        elif device == "cuda" and torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        elif device == "mps" and hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "Apple MPS"
        else:
            return "Unknown Device"
    
    # PyTorch-specific methods
    
    def backward(self, tensor: torch.Tensor) -> None:
        """Compute gradients.
        
        Args:
            tensor: Tensor to compute gradients for
        """
        tensor.backward()
    
    def no_grad(self):
        """Context manager for disabling gradient computation."""
        return torch.no_grad()
    
    def grad_enabled(self) -> bool:
        """Check if gradient computation is enabled.
        
        Returns:
            True if gradients are enabled, False otherwise
        """
        return torch.is_grad_enabled()
    
    def set_grad_enabled(self, enabled: bool) -> None:
        """Set gradient computation state.
        
        Args:
            enabled: Whether to enable gradient computation
        """
        torch.set_grad_enabled(enabled)
    
    def detach(self, tensor: torch.Tensor) -> torch.Tensor:
        """Detach tensor from computation graph.
        
        Args:
            tensor: Input tensor
            
        Returns:
            Detached tensor
        """
        return tensor.detach()
    
    def requires_grad(self, tensor: torch.Tensor) -> bool:
        """Check if tensor requires gradients.
        
        Args:
            tensor: Input tensor
            
        Returns:
            True if tensor requires gradients, False otherwise
        """
        return tensor.requires_grad
    
    def set_requires_grad(self, tensor: torch.Tensor, requires_grad: bool) -> None:
        """Set whether tensor requires gradients.
        
        Args:
            tensor: Input tensor
            requires_grad: Whether tensor should require gradients
        """
        tensor.requires_grad_(requires_grad)
    
    def clone(self, tensor: torch.Tensor) -> torch.Tensor:
        """Clone tensor.
        
        Args:
            tensor: Input tensor
            
        Returns:
            Cloned tensor
        """
        return tensor.clone()
    
    def to(self, tensor: torch.Tensor, dtype: Optional[str] = None, device: Optional[str] = None) -> torch.Tensor:
        """Convert tensor to specified dtype and/or device.
        
        Args:
            tensor: Input tensor
            dtype: Target data type (optional)
            device: Target device (optional)
            
        Returns:
            Converted tensor
        """
        if dtype is not None:
            dtype_map = {
                'float32': torch.float32,
                'float64': torch.float64,
                'int32': torch.int32,
                'int64': torch.int64,
                'bool': torch.bool,
            }
            torch_dtype = dtype_map.get(dtype, torch.float32)
        else:
            torch_dtype = None
        
        return tensor.to(dtype=torch_dtype, device=device)
    
    def save_tensor(self, tensor: torch.Tensor, path: str) -> None:
        """Save tensor to file.
        
        Args:
            tensor: Tensor to save
            path: File path
        """
        torch.save(tensor, path)
    
    def load_tensor(self, path: str, device: Optional[str] = None) -> torch.Tensor:
        """Load tensor from file.
        
        Args:
            path: File path
            device: Target device (optional)
            
        Returns:
            Loaded tensor
        """
        target_device = device if device is not None else self.device
        return torch.load(path, map_location=target_device) 