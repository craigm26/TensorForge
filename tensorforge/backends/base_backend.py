"""
Base backend interface for TensorForge.

This module defines the abstract base class for backend implementations
that provide framework-specific functionality for TensorForge.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Any, Tuple
import torch


class BaseBackend(ABC):
    """
    Abstract base class for TensorForge backend implementations.
    
    This class defines the interface that all backend implementations
    must follow to provide framework-specific functionality.
    """
    
    def __init__(self, device: str = "cpu"):
        """Initialize backend.
        
        Args:
            device: Device to use for computations
        """
        self.device = device
    
    @abstractmethod
    def create_tensor(self, data: Any, dtype: Optional[str] = None) -> Any:
        """Create a tensor in the backend's format.
        
        Args:
            data: Input data for tensor creation
            dtype: Data type for the tensor
            
        Returns:
            Backend-specific tensor object
        """
        pass
    
    @abstractmethod
    def tensor_shape(self, tensor: Any) -> Tuple[int, ...]:
        """Get the shape of a tensor.
        
        Args:
            tensor: Backend-specific tensor
            
        Returns:
            Tensor shape as tuple
        """
        pass
    
    @abstractmethod
    def tensor_dtype(self, tensor: Any) -> str:
        """Get the data type of a tensor.
        
        Args:
            tensor: Backend-specific tensor
            
        Returns:
            Tensor data type as string
        """
        pass
    
    @abstractmethod
    def tensor_device(self, tensor: Any) -> str:
        """Get the device of a tensor.
        
        Args:
            tensor: Backend-specific tensor
            
        Returns:
            Tensor device as string
        """
        pass
    
    @abstractmethod
    def move_tensor(self, tensor: Any, device: str) -> Any:
        """Move tensor to specified device.
        
        Args:
            tensor: Backend-specific tensor
            device: Target device
            
        Returns:
            Tensor on target device
        """
        pass
    
    @abstractmethod
    def tensor_to_numpy(self, tensor: Any) -> Any:
        """Convert tensor to numpy array.
        
        Args:
            tensor: Backend-specific tensor
            
        Returns:
            Numpy array
        """
        pass
    
    @abstractmethod
    def numpy_to_tensor(self, array: Any, device: Optional[str] = None) -> Any:
        """Convert numpy array to tensor.
        
        Args:
            array: Numpy array
            device: Target device (optional)
            
        Returns:
            Backend-specific tensor
        """
        pass
    
    @abstractmethod
    def matmul(self, a: Any, b: Any) -> Any:
        """Perform matrix multiplication.
        
        Args:
            a: First tensor
            b: Second tensor
            
        Returns:
            Result of matrix multiplication
        """
        pass
    
    @abstractmethod
    def einsum(self, equation: str, *tensors: Any) -> Any:
        """Perform Einstein summation.
        
        Args:
            equation: Einstein summation equation
            *tensors: Tensors to contract
            
        Returns:
            Result of Einstein summation
        """
        pass
    
    @abstractmethod
    def svd(self, tensor: Any, full_matrices: bool = False) -> Tuple[Any, Any, Any]:
        """Perform Singular Value Decomposition.
        
        Args:
            tensor: Input tensor
            full_matrices: Whether to return full matrices
            
        Returns:
            Tuple of (U, S, V) matrices
        """
        pass
    
    @abstractmethod
    def qr(self, tensor: Any) -> Tuple[Any, Any]:
        """Perform QR decomposition.
        
        Args:
            tensor: Input tensor
            
        Returns:
            Tuple of (Q, R) matrices
        """
        pass
    
    @abstractmethod
    def norm(self, tensor: Any, p: Optional[Union[int, str]] = None) -> Any:
        """Calculate tensor norm.
        
        Args:
            tensor: Input tensor
            p: Norm type (optional)
            
        Returns:
            Norm value
        """
        pass
    
    @abstractmethod
    def zeros(self, shape: Tuple[int, ...], dtype: Optional[str] = None) -> Any:
        """Create tensor of zeros.
        
        Args:
            shape: Tensor shape
            dtype: Data type (optional)
            
        Returns:
            Zero tensor
        """
        pass
    
    @abstractmethod
    def ones(self, shape: Tuple[int, ...], dtype: Optional[str] = None) -> Any:
        """Create tensor of ones.
        
        Args:
            shape: Tensor shape
            dtype: Data type (optional)
            
        Returns:
            Ones tensor
        """
        pass
    
    @abstractmethod
    def randn(self, shape: Tuple[int, ...], dtype: Optional[str] = None) -> Any:
        """Create tensor with random normal values.
        
        Args:
            shape: Tensor shape
            dtype: Data type (optional)
            
        Returns:
            Random normal tensor
        """
        pass
    
    @abstractmethod
    def eye(self, n: int, dtype: Optional[str] = None) -> Any:
        """Create identity matrix.
        
        Args:
            n: Matrix size
            dtype: Data type (optional)
            
        Returns:
            Identity matrix
        """
        pass
    
    @abstractmethod
    def reshape(self, tensor: Any, shape: Tuple[int, ...]) -> Any:
        """Reshape tensor.
        
        Args:
            tensor: Input tensor
            shape: Target shape
            
        Returns:
            Reshaped tensor
        """
        pass
    
    @abstractmethod
    def transpose(self, tensor: Any, dims: Optional[Tuple[int, ...]] = None) -> Any:
        """Transpose tensor.
        
        Args:
            tensor: Input tensor
            dims: Transposition dimensions (optional)
            
        Returns:
            Transposed tensor
        """
        pass
    
    @abstractmethod
    def squeeze(self, tensor: Any, dim: Optional[int] = None) -> Any:
        """Remove dimensions of size 1.
        
        Args:
            tensor: Input tensor
            dim: Specific dimension to squeeze (optional)
            
        Returns:
            Squeezed tensor
        """
        pass
    
    @abstractmethod
    def unsqueeze(self, tensor: Any, dim: int) -> Any:
        """Add dimension of size 1.
        
        Args:
            tensor: Input tensor
            dim: Dimension to add
            
        Returns:
            Tensor with added dimension
        """
        pass
    
    @abstractmethod
    def stack(self, tensors: List[Any], dim: int = 0) -> Any:
        """Stack tensors along a new dimension.
        
        Args:
            tensors: List of tensors to stack
            dim: Dimension to stack along
            
        Returns:
            Stacked tensor
        """
        pass
    
    @abstractmethod
    def cat(self, tensors: List[Any], dim: int = 0) -> Any:
        """Concatenate tensors along existing dimension.
        
        Args:
            tensors: List of tensors to concatenate
            dim: Dimension to concatenate along
            
        Returns:
            Concatenated tensor
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if backend is available.
        
        Returns:
            True if backend is available, False otherwise
        """
        pass
    
    @abstractmethod
    def get_device_count(self) -> int:
        """Get number of available devices.
        
        Returns:
            Number of available devices
        """
        pass
    
    @abstractmethod
    def get_device_name(self, device: str) -> str:
        """Get device name.
        
        Args:
            device: Device identifier
            
        Returns:
            Device name
        """
        pass
    
    def __str__(self) -> str:
        """String representation of backend."""
        return f"{self.__class__.__name__}(device={self.device})"
    
    def __repr__(self) -> str:
        """Detailed string representation of backend."""
        return f"{self.__class__.__name__}(device={self.device}, available={self.is_available()})" 