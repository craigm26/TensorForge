"""
Matrix Product Operator (MPO) Layer implementation.

This module provides the core MPO layer that can be used to compress neural network
layers by decomposing weight tensors into a product of smaller tensors.
"""

from typing import List, Optional, Tuple, Union, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from loguru import logger

from .decomposition import MPODecomposition


class MPOLayer(nn.Module):
    """
    Matrix Product Operator layer for neural network compression.
    
    This layer implements MPO decomposition for efficient tensor operations
    while maintaining model performance. It can be used to compress existing
    layers or train new models from scratch with MPO structure.
    
    Attributes:
        input_dims: List of input tensor dimensions
        output_dims: List of output tensor dimensions
        bond_dim: Controls compression ratio (lower = more compression)
        mode: 'compress' (compress existing layer) or 'native' (train from scratch)
        device: Device to place tensors on
        cores: List of MPO core tensors
        bias: Optional bias parameter
    """
    
    def __init__(
        self,
        input_dims: List[int],
        output_dims: List[int],
        bond_dim: int = 100,
        mode: str = "auto",
        device: str = "cpu",
        bias: bool = True,
        activation: Optional[str] = None,
    ) -> None:
        """Initialize MPO layer.
        
        Args:
            input_dims: List of input tensor dimensions
            output_dims: List of output tensor dimensions  
            bond_dim: Controls compression ratio (lower = more compression)
            mode: 'compress' (compress existing layer) or 'native' (train from scratch)
            device: Device to place tensors on
            bias: Whether to include bias parameter
            activation: Optional activation function ('relu', 'gelu', 'tanh', etc.)
        """
        super().__init__()
        
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.bond_dim = bond_dim
        self.mode = mode
        self.device = device
        self.bias = bias
        self.activation = activation
        
        # Calculate total dimensions
        self.total_input_dim = np.prod(input_dims)
        self.total_output_dim = np.prod(output_dims)
        
        # Initialize MPO decomposition
        self.mpo_decomposition = None
        self.cores = nn.ModuleList()
        
        # Initialize bias if requested
        if self.bias:
            self.bias_param = nn.Parameter(torch.zeros(self.total_output_dim))
        else:
            self.register_parameter('bias_param', None)
        
        # Initialize activation function
        self.activation_fn = self._get_activation_fn(activation)
        
        # Initialize parameters
        self._initialize_parameters()
        
        logger.debug(f"Initialized MPO layer: input_dims={input_dims}, "
                    f"output_dims={output_dims}, bond_dim={bond_dim}")
    
    def _initialize_parameters(self) -> None:
        """Initialize MPO core tensors."""
        if self.mode == "native":
            self._initialize_native_cores()
        else:
            # For compress mode, cores will be set during compression
            pass
    
    def _initialize_native_cores(self) -> None:
        """Initialize MPO cores for native training mode."""
        # Determine number of cores based on input/output dimensions
        num_cores = max(len(self.input_dims), len(self.output_dims))
        
        for i in range(num_cores):
            # Calculate core dimensions
            if i == 0:
                # First core: [bond_dim, input_dim, output_dim, bond_dim]
                core_shape = (1, self.input_dims[i], self.output_dims[i], self.bond_dim)
            elif i == num_cores - 1:
                # Last core: [bond_dim, input_dim, output_dim, 1]
                core_shape = (self.bond_dim, self.input_dims[i], self.output_dims[i], 1)
            else:
                # Middle cores: [bond_dim, input_dim, output_dim, bond_dim]
                core_shape = (self.bond_dim, self.input_dims[i], self.output_dims[i], self.bond_dim)
            
            # Initialize with Xavier/Glorot initialization
            core = nn.Parameter(torch.randn(*core_shape) * np.sqrt(2.0 / (core_shape[0] + core_shape[-1])))
            self.cores.append(core)
        
        logger.debug(f"Initialized {len(self.cores)} MPO cores for native training")
    
    def _get_activation_fn(self, activation: Optional[str]) -> Optional[nn.Module]:
        """Get activation function module."""
        if activation is None:
            return None
        
        activation_map = {
            'relu': nn.ReLU(),
            'gelu': nn.GELU(),
            'tanh': nn.Tanh(),
            'sigmoid': nn.Sigmoid(),
            'leaky_relu': nn.LeakyReLU(),
            'swish': lambda x: x * torch.sigmoid(x),
        }
        
        if activation not in activation_map:
            raise ValueError(f"Unsupported activation function: {activation}")
        
        return activation_map[activation]
    
    def compress_from_weight(self, weight: torch.Tensor) -> None:
        """Compress an existing weight tensor using MPO decomposition.
        
        Args:
            weight: Weight tensor to compress [output_dim, input_dim]
        """
        if weight.shape != (self.total_output_dim, self.total_input_dim):
            raise ValueError(
                f"Weight shape {weight.shape} doesn't match expected "
                f"shape ({self.total_output_dim}, {self.total_input_dim})"
            )
        
        # Reshape weight to tensor format for MPO decomposition
        weight_tensor = weight.view(*self.output_dims, *self.input_dims)
        
        # Perform MPO decomposition
        self.mpo_decomposition = MPODecomposition(weight_tensor, self.bond_dim)
        
        # Convert cores to nn.Parameters
        self.cores = nn.ModuleList([
            nn.Parameter(core) for core in self.mpo_decomposition.cores
        ])
        
        logger.info(f"Compressed weight tensor with MPO decomposition: "
                   f"original_params={weight.numel()}, "
                   f"compressed_params={sum(core.numel() for core in self.cores)}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through MPO layer.
        
        Args:
            x: Input tensor of shape [batch_size, *input_dims]
            
        Returns:
            Output tensor of shape [batch_size, *output_dims]
        """
        batch_size = x.shape[0]
        
        # Reshape input to 2D for matrix multiplication
        x_2d = x.view(batch_size, -1)
        
        if self.mpo_decomposition is not None:
            # Use pre-computed MPO decomposition
            output = self.mpo_decomposition.contract(x_2d)
        else:
            # Use native MPO cores
            output = self._contract_native_cores(x_2d)
        
        # Apply bias if present
        if self.bias_param is not None:
            output = output + self.bias_param
        
        # Apply activation function
        if self.activation_fn is not None:
            output = self.activation_fn(output)
        
        # Reshape output to original dimensions
        output = output.view(batch_size, *self.output_dims)
        
        return output
    
    def _contract_native_cores(self, x: torch.Tensor) -> torch.Tensor:
        """Contract native MPO cores with input tensor."""
        # This is a simplified implementation
        # In practice, you'd use TensorNetwork for efficient contraction
        
        # For now, we'll use a basic tensor contraction
        # This should be optimized with proper tensor network operations
        
        # Reshape input to match core dimensions
        x_reshaped = x.view(x.shape[0], *self.input_dims)
        
        # Perform tensor contraction (simplified)
        # This is a placeholder - actual implementation would use TensorNetwork
        result = torch.zeros(x.shape[0], self.total_output_dim, device=x.device)
        
        # TODO: Implement proper tensor contraction using TensorNetwork
        # For now, return a placeholder
        logger.warning("Native MPO contraction not yet implemented - using placeholder")
        
        return result
    
    def get_compression_ratio(self) -> float:
        """Calculate compression ratio achieved by MPO decomposition.
        
        Returns:
            Compression ratio (original_params / compressed_params)
        """
        if not self.cores:
            return 1.0
        
        original_params = self.total_input_dim * self.total_output_dim
        compressed_params = sum(core.numel() for core in self.cores)
        
        if self.bias:
            compressed_params += self.total_output_dim
        
        return original_params / compressed_params
    
    def get_memory_usage(self) -> Dict[str, int]:
        """Get memory usage statistics.
        
        Returns:
            Dictionary with memory usage information
        """
        total_params = sum(core.numel() for core in self.cores)
        if self.bias:
            total_params += self.total_output_dim
        
        original_params = self.total_input_dim * self.total_output_dim
        
        return {
            'original_parameters': original_params,
            'compressed_parameters': total_params,
            'compression_ratio': original_params / total_params,
            'memory_savings_mb': (original_params - total_params) * 4 / (1024 * 1024),  # Assuming float32
        }
    
    def extra_repr(self) -> str:
        """Extra representation string for the module."""
        return (f"input_dims={self.input_dims}, output_dims={self.output_dims}, "
                f"bond_dim={self.bond_dim}, mode={self.mode}, "
                f"compression_ratio={self.get_compression_ratio():.2f}")


class MPOLinear(nn.Module):
    """
    Linear layer with MPO compression.
    
    A drop-in replacement for nn.Linear that uses MPO decomposition
    for parameter compression.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bond_dim: int = 100,
        bias: bool = True,
        device: str = "cpu",
    ) -> None:
        """Initialize MPO linear layer.
        
        Args:
            in_features: Number of input features
            out_features: Number of output features
            bond_dim: MPO bond dimension for compression
            bias: Whether to include bias parameter
            device: Device to place tensors on
        """
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.bond_dim = bond_dim
        
        # Create MPO layer with 1D input/output dimensions
        self.mpo_layer = MPOLayer(
            input_dims=[in_features],
            output_dims=[out_features],
            bond_dim=bond_dim,
            mode="native",
            device=device,
            bias=bias,
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Args:
            x: Input tensor of shape [batch_size, in_features]
            
        Returns:
            Output tensor of shape [batch_size, out_features]
        """
        return self.mpo_layer(x)
    
    def compress_from_linear(self, linear_layer: nn.Linear) -> None:
        """Compress an existing linear layer.
        
        Args:
            linear_layer: nn.Linear layer to compress
        """
        if (linear_layer.in_features != self.in_features or 
            linear_layer.out_features != self.out_features):
            raise ValueError("Linear layer dimensions don't match MPO layer")
        
        self.mpo_layer.compress_from_weight(linear_layer.weight.data)
        
        if linear_layer.bias is not None and self.mpo_layer.bias:
            self.mpo_layer.bias_param.data = linear_layer.bias.data.clone()
    
    def extra_repr(self) -> str:
        """Extra representation string."""
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bond_dim={self.bond_dim}, compression_ratio={self.mpo_layer.get_compression_ratio():.2f}") 