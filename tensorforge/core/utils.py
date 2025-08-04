"""
Utility functions for TensorForge.

This module provides helper functions for model analysis, MPO operations,
and general utilities used throughout the TensorForge package.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import torch
import torch.nn as nn
import numpy as np
from loguru import logger


def analyze_model_for_compression(model: nn.Module) -> Dict[str, Dict[str, Any]]:
    """Analyze model for compression candidates.
    
    This function analyzes a PyTorch model to identify layers that are
    suitable for MPO compression, ranking them by potential savings.
    
    Args:
        model: PyTorch model to analyze
        
    Returns:
        Dictionary mapping layer names to analysis information
        
    Example:
        >>> analysis = analyze_model_for_compression(model)
        >>> for layer_name, info in analysis.items():
        ...     print(f"{layer_name}: {info['potential_savings']:.1%} savings")
    """
    layer_analysis = {}
    
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            # Calculate layer parameters
            params = sum(p.numel() for p in layer.parameters())
            
            # Estimate compression potential
            compression_potential = estimate_mpo_savings(layer.weight.shape)
            
            # Calculate priority score (higher = better candidate)
            priority = params * compression_potential
            
            layer_analysis[name] = {
                'params': params,
                'potential_savings': compression_potential,
                'priority': priority,
                'layer_type': type(layer).__name__,
                'weight_shape': layer.weight.shape if hasattr(layer, 'weight') else None,
            }
    
    # Sort by priority (highest first)
    sorted_analysis = dict(sorted(
        layer_analysis.items(),
        key=lambda x: x[1]['priority'],
        reverse=True
    ))
    
    logger.info(f"Analyzed {len(sorted_analysis)} layers for compression")
    
    return sorted_analysis


def estimate_mpo_savings(weight_shape: Tuple[int, ...]) -> float:
    """Estimate potential MPO compression savings for a weight tensor.
    
    Args:
        weight_shape: Shape of the weight tensor
        
    Returns:
        Estimated compression ratio (higher = more savings)
        
    Example:
        >>> savings = estimate_mpo_savings((512, 512))
        >>> print(f"Estimated {savings:.1%} compression savings")
    """
    if len(weight_shape) != 2:
        # For non-2D tensors, estimate based on total size
        total_params = np.prod(weight_shape)
        # Assume moderate compression for complex tensors
        return min(0.8, max(0.1, 1.0 - 1000 / total_params))
    
    input_dim, output_dim = weight_shape
    
    # Base compression ratio depends on tensor dimensions
    # Larger tensors generally compress better
    size_factor = min(input_dim, output_dim) / max(input_dim, output_dim)
    
    # Estimate based on empirical observations
    # Larger tensors with more balanced dimensions compress better
    if input_dim >= 512 and output_dim >= 512:
        base_compression = 0.7  # 70% compression
    elif input_dim >= 256 and output_dim >= 256:
        base_compression = 0.6  # 60% compression
    elif input_dim >= 128 and output_dim >= 128:
        base_compression = 0.5  # 50% compression
    else:
        base_compression = 0.3  # 30% compression
    
    # Adjust based on dimension balance
    adjusted_compression = base_compression * (0.5 + 0.5 * size_factor)
    
    return min(0.9, max(0.1, adjusted_compression))


def count_model_parameters(model: nn.Module, trainable_only: bool = True) -> Dict[str, int]:
    """Count parameters in a PyTorch model.
    
    Args:
        model: PyTorch model
        trainable_only: Whether to count only trainable parameters
        
    Returns:
        Dictionary with parameter counts
        
    Example:
        >>> counts = count_model_parameters(model)
        >>> print(f"Total parameters: {counts['total']:,}")
    """
    total_params = 0
    trainable_params = 0
    
    for param in model.parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    
    return {
        'total': total_params,
        'trainable': trainable_params if trainable_only else total_params,
        'non_trainable': total_params - trainable_params,
    }


def get_model_memory_usage(model: nn.Modch) -> Dict[str, float]:
    """Calculate memory usage of a PyTorch model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary with memory usage in different units
        
    Example:
        >>> memory = get_model_memory_usage(model)
        >>> print(f"Model size: {memory['mb']:.1f} MB")
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    
    return {
        'bytes': param_size + buffer_size,
        'kb': size_all_mb * 1024,
        'mb': size_all_mb,
        'gb': size_all_mb / 1024,
        'parameters_mb': param_size / 1024**2,
        'buffers_mb': buffer_size / 1024**2,
    }


def calculate_compression_metrics(
    original_model: nn.Module,
    compressed_model: nn.Module,
) -> Dict[str, Any]:
    """Calculate comprehensive compression metrics.
    
    Args:
        original_model: Original PyTorch model
        compressed_model: Compressed PyTorch model
        
    Returns:
        Dictionary with compression metrics
        
    Example:
        >>> metrics = calculate_compression_metrics(original, compressed)
        >>> print(f"Compression ratio: {metrics['compression_ratio']:.2f}x")
    """
    # Count parameters
    original_params = count_model_parameters(original_model)
    compressed_params = count_model_parameters(compressed_model)
    
    # Calculate memory usage
    original_memory = get_model_memory_usage(original_model)
    compressed_memory = get_model_memory_usage(compressed_model)
    
    # Calculate metrics
    param_compression_ratio = original_params['total'] / compressed_params['total']
    memory_compression_ratio = original_memory['mb'] / compressed_memory['mb']
    
    param_reduction = (1 - compressed_params['total'] / original_params['total']) * 100
    memory_reduction = (1 - compressed_memory['mb'] / original_memory['mb']) * 100
    
    return {
        'parameter_compression_ratio': param_compression_ratio,
        'memory_compression_ratio': memory_compression_ratio,
        'parameter_reduction_percent': param_reduction,
        'memory_reduction_percent': memory_reduction,
        'original_parameters': original_params['total'],
        'compressed_parameters': compressed_params['total'],
        'original_memory_mb': original_memory['mb'],
        'compressed_memory_mb': compressed_memory['mb'],
        'parameter_savings': original_params['total'] - compressed_params['total'],
        'memory_savings_mb': original_memory['mb'] - compressed_memory['mb'],
    }


def validate_compression_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate and normalize compression configuration.
    
    Args:
        config: Compression configuration dictionary
        
    Returns:
        Validated and normalized configuration
        
    Raises:
        ValueError: If configuration is invalid
        
    Example:
        >>> config = {'target_compression': 0.3, 'accuracy_threshold': 0.98}
        >>> validated = validate_compression_config(config)
    """
    validated = config.copy()
    
    # Validate target_compression
    if 'target_compression' in validated:
        compression = validated['target_compression']
        if not 0.0 <= compression <= 1.0:
            raise ValueError(f"target_compression must be between 0.0 and 1.0, got {compression}")
    
    # Validate accuracy_threshold
    if 'accuracy_threshold' in validated:
        accuracy = validated['accuracy_threshold']
        if not 0.0 <= accuracy <= 1.0:
            raise ValueError(f"accuracy_threshold must be between 0.0 and 1.0, got {accuracy}")
    
    # Validate bond_dims
    if 'bond_dims' in validated:
        bond_dims = validated['bond_dims']
        if not isinstance(bond_dims, dict):
            raise ValueError("bond_dims must be a dictionary")
        
        for layer_name, bond_dim in bond_dims.items():
            if not isinstance(bond_dim, int) or bond_dim <= 0:
                raise ValueError(f"bond_dim for {layer_name} must be a positive integer, got {bond_dim}")
    
    # Set defaults
    validated.setdefault('target_compression', 0.3)
    validated.setdefault('accuracy_threshold', 0.98)
    validated.setdefault('strategy', 'adaptive')
    validated.setdefault('preserve_accuracy', True)
    
    return validated


def find_optimal_bond_dimension(
    weight_tensor: torch.Tensor,
    target_compression: float,
    accuracy_threshold: float,
    max_bond_dim: int = 200,
) -> int:
    """Find optimal bond dimension for MPO decomposition.
    
    Args:
        weight_tensor: Weight tensor to decompose
        target_compression: Target compression ratio
        accuracy_threshold: Minimum accuracy to maintain
        max_bond_dim: Maximum bond dimension to try
        
    Returns:
        Optimal bond dimension
        
    Example:
        >>> optimal_bond_dim = find_optimal_bond_dimension(
        ...     weight, target_compression=0.3, accuracy_threshold=0.98
        ... )
    """
    # Binary search for optimal bond dimension
    min_bond_dim = 1
    max_bond_dim = min(max_bond_dim, min(weight_tensor.shape))
    
    while min_bond_dim < max_bond_dim:
        mid_bond_dim = (min_bond_dim + max_bond_dim) // 2
        
        try:
            # Estimate compression ratio for this bond dimension
            original_params = weight_tensor.numel()
            estimated_compressed_params = mid_bond_dim * sum(weight_tensor.shape)
            compression_ratio = original_params / estimated_compressed_params
            
            # Estimate accuracy (simplified)
            # In practice, you'd need to actually perform the decomposition
            accuracy_estimate = min(1.0, 0.8 + 0.2 * (mid_bond_dim / max_bond_dim))
            
            if compression_ratio >= (1.0 - target_compression) and accuracy_estimate >= accuracy_threshold:
                # Try smaller bond dimension
                max_bond_dim = mid_bond_dim
            else:
                # Try larger bond dimension
                min_bond_dim = mid_bond_dim + 1
                
        except Exception:
            # If decomposition fails, try larger bond dimension
            min_bond_dim = mid_bond_dim + 1
    
    return min_bond_dim


def tensor_to_mpo_format(tensor: torch.Tensor, bond_dim: int) -> List[torch.Tensor]:
    """Convert a tensor to MPO format.
    
    Args:
        tensor: Input tensor
        bond_dim: Bond dimension for MPO decomposition
        
    Returns:
        List of MPO core tensors
        
    Example:
        >>> cores = tensor_to_mpo_format(weight_tensor, bond_dim=50)
        >>> print(f"Created {len(cores)} MPO cores")
    """
    if len(tensor.shape) != 2:
        raise ValueError("Input tensor must be 2D")
    
    input_dim, output_dim = tensor.shape
    
    # Simple MPO decomposition (for demonstration)
    # In practice, you'd use proper SVD or other decomposition methods
    
    # First core: [1, input_dim, bond_dim]
    core1 = torch.randn(1, input_dim, bond_dim, device=tensor.device)
    
    # Second core: [bond_dim, output_dim, 1]
    core2 = torch.randn(bond_dim, output_dim, 1, device=tensor.device)
    
    return [core1, core2]


def mpo_to_tensor_format(cores: List[torch.Tensor]) -> torch.Tensor:
    """Convert MPO cores back to tensor format.
    
    Args:
        cores: List of MPO core tensors
        
    Returns:
        Reconstructed tensor
        
    Example:
        >>> reconstructed = mpo_to_tensor_format(cores)
        >>> print(f"Reconstructed tensor shape: {reconstructed.shape}")
    """
    if len(cores) < 2:
        raise ValueError("Need at least 2 cores for MPO reconstruction")
    
    # Contract cores to reconstruct original tensor
    result = cores[0]
    
    for i in range(1, len(cores)):
        # Contract with next core
        result = torch.einsum('...i,ijk->...jk', result, cores[i])
    
    return result.squeeze()


def calculate_layer_sensitivity(
    model: nn.Module,
    test_input: torch.Tensor,
    test_target: torch.Tensor,
    criterion: nn.Module,
) -> Dict[str, float]:
    """Calculate sensitivity of each layer to compression.
    
    Args:
        model: PyTorch model
        test_input: Test input tensor
        test_target: Test target tensor
        criterion: Loss function
        
    Returns:
        Dictionary mapping layer names to sensitivity scores
        
    Example:
        >>> sensitivity = calculate_layer_sensitivity(model, x, y, criterion)
        >>> for layer, score in sensitivity.items():
        ...     print(f"{layer}: sensitivity {score:.3f}")
    """
    sensitivity_scores = {}
    
    # Get baseline loss
    model.eval()
    with torch.no_grad():
        baseline_output = model(test_input)
        baseline_loss = criterion(baseline_output, test_target).item()
    
    # Test each layer
    for name, layer in model.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            # Store original weights
            original_weights = layer.weight.data.clone()
            
            # Add noise to weights
            noise_scale = 0.01
            layer.weight.data += torch.randn_like(layer.weight) * noise_scale
            
            # Calculate new loss
            with torch.no_grad():
                new_output = model(test_input)
                new_loss = criterion(new_output, test_target).item()
            
            # Calculate sensitivity
            sensitivity = (new_loss - baseline_loss) / baseline_loss
            
            # Restore original weights
            layer.weight.data = original_weights
            
            sensitivity_scores[name] = sensitivity
    
    return sensitivity_scores


def format_bytes(bytes_value: int) -> str:
    """Format bytes into human-readable string.
    
    Args:
        bytes_value: Number of bytes
        
    Returns:
        Formatted string (e.g., "1.5 MB")
        
    Example:
        >>> size = format_bytes(1572864)
        >>> print(size)  # "1.5 MB"
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.1f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.1f} PB"


def format_number(number: int) -> str:
    """Format large numbers with commas.
    
    Args:
        number: Number to format
        
    Returns:
        Formatted string with commas
        
    Example:
        >>> formatted = format_number(1234567)
        >>> print(formatted)  # "1,234,567"
    """
    return f"{number:,}" 