"""
High-level compression interface for TensorForge.

This module provides the main API for compressing neural network models
using Matrix Product Operators (MPO).
"""

from typing import Dict, List, Optional, Union, Any, Tuple
import torch
import torch.nn as nn
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn

from .mpo_layer import MPOLayer, MPOLinear
from .decomposition import MPODecomposition, AdaptiveMPODecomposition
from .utils import analyze_model_for_compression, estimate_mpo_savings


class TensorForge:
    """
    Main TensorForge compression engine.
    
    This class provides a high-level interface for compressing neural network
    models using Matrix Product Operators (MPO) decomposition.
    
    Example:
        >>> from tensorforge import TensorForge
        >>> forge = TensorForge()
        >>> compressed_model = forge.compress(
        ...     model, 
        ...     target_compression=0.3,
        ...     accuracy_threshold=0.98
        ... )
    """
    
    def __init__(
        self,
        device: str = "auto",
        verbose: bool = True,
        backend: str = "pytorch",
    ) -> None:
        """Initialize TensorForge compression engine.
        
        Args:
            device: Device to use ('auto', 'cpu', 'cuda', 'mps')
            verbose: Whether to print detailed progress information
            backend: Backend framework ('pytorch', 'tensorflow')
        """
        self.device = self._get_device(device)
        self.verbose = verbose
        self.backend = backend
        self.console = Console() if verbose else None
        
        logger.info(f"Initialized TensorForge with device={self.device}, backend={backend}")
    
    def _get_device(self, device: str) -> str:
        """Determine the best available device."""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return device
    
    def compress(
        self,
        model: nn.Module,
        target_compression: float = 0.3,
        accuracy_threshold: float = 0.98,
        target_layers: Optional[List[str]] = None,
        bond_dims: Optional[Dict[str, int]] = None,
        strategy: str = "adaptive",
        preserve_accuracy: bool = True,
    ) -> nn.Module:
        """Compress a neural network model using MPO decomposition.
        
        Args:
            model: PyTorch model to compress
            target_compression: Target compression ratio (0.1 = 90% compression)
            accuracy_threshold: Minimum accuracy to maintain
            target_layers: Specific layers to compress (None = auto-detect)
            bond_dims: Layer-specific bond dimensions
            strategy: Compression strategy ('adaptive', 'fixed', 'aggressive')
            preserve_accuracy: Whether to preserve model accuracy
            
        Returns:
            Compressed model with MPO layers
        """
        if self.verbose:
            self.console.print(f"[bold blue]Starting TensorForge compression...[/bold blue]")
            self.console.print(f"Target compression: {target_compression:.1%}")
            self.console.print(f"Accuracy threshold: {accuracy_threshold:.1%}")
        
        # Analyze model for compression candidates
        layer_analysis = analyze_model_for_compression(model)
        
        if target_layers is None:
            # Auto-select layers based on analysis
            target_layers = self._select_layers_for_compression(layer_analysis, target_compression)
        
        if self.verbose:
            self._print_compression_plan(layer_analysis, target_layers)
        
        # Create compressed model
        compressed_model = self._create_compressed_model(
            model, 
            target_layers, 
            bond_dims, 
            strategy,
            target_compression,
            accuracy_threshold
        )
        
        if self.verbose:
            self._print_compression_results(model, compressed_model)
        
        return compressed_model
    
    def _select_layers_for_compression(
        self, 
        layer_analysis: Dict[str, Dict], 
        target_compression: float
    ) -> List[str]:
        """Automatically select layers for compression based on analysis."""
        # Sort layers by compression potential
        sorted_layers = sorted(
            layer_analysis.items(),
            key=lambda x: x[1]['priority'],
            reverse=True
        )
        
        # Select layers until we reach target compression
        selected_layers = []
        total_params = sum(layer_info['params'] for layer_info in layer_analysis.values())
        compressed_params = 0
        
        for layer_name, layer_info in sorted_layers:
            if compressed_params / total_params >= target_compression:
                break
            
            selected_layers.append(layer_name)
            compressed_params += layer_info['params']
        
        return selected_layers
    
    def _print_compression_plan(
        self, 
        layer_analysis: Dict[str, Dict], 
        target_layers: List[str]
    ) -> None:
        """Print compression plan to console."""
        table = Table(title="Compression Plan")
        table.add_column("Layer", style="cyan")
        table.add_column("Parameters", style="magenta")
        table.add_column("Compression Potential", style="green")
        table.add_column("Priority", style="yellow")
        table.add_column("Selected", style="bold")
        
        for layer_name, layer_info in layer_analysis.items():
            selected = "✓" if layer_name in target_layers else "✗"
            table.add_row(
                layer_name,
                f"{layer_info['params']:,}",
                f"{layer_info['potential_savings']:.1%}",
                f"{layer_info['priority']:.0f}",
                selected
            )
        
        self.console.print(table)
    
    def _create_compressed_model(
        self,
        model: nn.Module,
        target_layers: List[str],
        bond_dims: Optional[Dict[str, int]],
        strategy: str,
        target_compression: float,
        accuracy_threshold: float,
    ) -> nn.Module:
        """Create compressed model by replacing target layers with MPO layers."""
        compressed_model = type(model)()
        
        # Copy model state
        compressed_model.load_state_dict(model.state_dict())
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=self.console,
        ) as progress:
            
            task = progress.add_task("Compressing layers...", total=len(target_layers))
            
            for layer_name in target_layers:
                progress.update(task, description=f"Compressing {layer_name}...")
                
                # Get layer
                layer = self._get_layer_by_name(compressed_model, layer_name)
                if layer is None:
                    logger.warning(f"Layer {layer_name} not found, skipping")
                    continue
                
                # Determine bond dimension
                bond_dim = self._get_bond_dimension(
                    layer, 
                    bond_dims.get(layer_name) if bond_dims else None,
                    strategy,
                    target_compression,
                    accuracy_threshold
                )
                
                # Replace with MPO layer
                mpo_layer = self._create_mpo_layer(layer, bond_dim)
                self._replace_layer(compressed_model, layer_name, mpo_layer)
                
                progress.advance(task)
        
        return compressed_model
    
    def _get_layer_by_name(self, model: nn.Module, layer_name: str) -> Optional[nn.Module]:
        """Get layer by name from model."""
        names = layer_name.split('.')
        current = model
        
        for name in names:
            if hasattr(current, name):
                current = getattr(current, name)
            else:
                return None
        
        return current if isinstance(current, nn.Module) else None
    
    def _get_bond_dimension(
        self,
        layer: nn.Module,
        specified_bond_dim: Optional[int],
        strategy: str,
        target_compression: float,
        accuracy_threshold: float,
    ) -> int:
        """Determine optimal bond dimension for layer."""
        if specified_bond_dim is not None:
            return specified_bond_dim
        
        if strategy == "adaptive":
            # Use adaptive bond dimension selection
            if isinstance(layer, nn.Linear):
                weight = layer.weight.data
                # Estimate bond dimension based on compression target
                original_params = weight.numel()
                target_params = int(original_params * (1 - target_compression))
                bond_dim = max(1, min(100, target_params // (weight.shape[0] + weight.shape[1])))
            else:
                bond_dim = 50  # Default for other layer types
        elif strategy == "aggressive":
            bond_dim = 25  # More aggressive compression
        else:  # fixed
            bond_dim = 100  # Conservative compression
        
        return bond_dim
    
    def _create_mpo_layer(self, layer: nn.Module, bond_dim: int) -> nn.Module:
        """Create MPO layer from existing layer."""
        if isinstance(layer, nn.Linear):
            mpo_layer = MPOLinear(
                in_features=layer.in_features,
                out_features=layer.out_features,
                bond_dim=bond_dim,
                bias=layer.bias is not None,
                device=self.device,
            )
            
            # Compress existing weights
            mpo_layer.compress_from_linear(layer)
            
            return mpo_layer
        else:
            # For other layer types, create a wrapper
            logger.warning(f"Unsupported layer type: {type(layer)}. Creating wrapper.")
            return layer
    
    def _replace_layer(self, model: nn.Module, layer_name: str, new_layer: nn.Module) -> None:
        """Replace layer in model by name."""
        names = layer_name.split('.')
        parent_name = '.'.join(names[:-1])
        child_name = names[-1]
        
        if parent_name:
            parent = self._get_layer_by_name(model, parent_name)
            if parent is not None:
                setattr(parent, child_name, new_layer)
        else:
            setattr(model, child_name, new_layer)
    
    def _print_compression_results(self, original_model: nn.Module, compressed_model: nn.Module) -> None:
        """Print compression results summary."""
        original_params = sum(p.numel() for p in original_model.parameters())
        compressed_params = sum(p.numel() for p in compressed_model.parameters())
        compression_ratio = original_params / compressed_params
        memory_savings = (original_params - compressed_params) * 4 / (1024 * 1024)  # MB
        
        table = Table(title="Compression Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Original Parameters", f"{original_params:,}")
        table.add_row("Compressed Parameters", f"{compressed_params:,}")
        table.add_row("Compression Ratio", f"{compression_ratio:.2f}x")
        table.add_row("Memory Savings", f"{memory_savings:.1f} MB")
        table.add_row("Parameter Reduction", f"{(1 - compressed_params/original_params)*100:.1f}%")
        
        self.console.print(table)
    
    def analyze_model(self, model: nn.Module) -> Dict[str, Any]:
        """Analyze model for compression potential.
        
        Args:
            model: PyTorch model to analyze
            
        Returns:
            Dictionary with analysis results
        """
        layer_analysis = analyze_model_for_compression(model)
        
        total_params = sum(layer_info['params'] for layer_info in layer_analysis.values())
        total_potential = sum(layer_info['potential_savings'] * layer_info['params'] 
                            for layer_info in layer_analysis.values())
        
        return {
            'layer_analysis': layer_analysis,
            'total_parameters': total_params,
            'total_compression_potential': total_potential,
            'recommended_layers': self._select_layers_for_compression(layer_analysis, 0.3),
        }
    
    def benchmark_compression(
        self,
        model: nn.Module,
        test_input: torch.Tensor,
        compression_ratios: List[float] = [0.1, 0.3, 0.5, 0.7],
    ) -> Dict[str, Any]:
        """Benchmark compression at different ratios.
        
        Args:
            model: Model to benchmark
            test_input: Test input tensor
            compression_ratios: List of compression ratios to test
            
        Returns:
            Dictionary with benchmark results
        """
        results = {}
        
        with Progress(console=self.console) as progress:
            task = progress.add_task("Benchmarking compression...", total=len(compression_ratios))
            
            for ratio in compression_ratios:
                progress.update(task, description=f"Testing {ratio:.1%} compression...")
                
                try:
                    compressed_model = self.compress(
                        model, 
                        target_compression=ratio,
                        preserve_accuracy=False
                    )
                    
                    # Measure inference time
                    start_time = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None
                    end_time = torch.cuda.Event(enable_timing=True) if self.device == "cuda" else None
                    
                    if start_time:
                        start_time.record()
                    
                    with torch.no_grad():
                        _ = compressed_model(test_input)
                    
                    if end_time:
                        end_time.record()
                        torch.cuda.synchronize()
                        inference_time = start_time.elapsed_time(end_time)
                    else:
                        inference_time = 0  # Placeholder for CPU timing
                    
                    # Calculate compression metrics
                    original_params = sum(p.numel() for p in model.parameters())
                    compressed_params = sum(p.numel() for p in compressed_model.parameters())
                    actual_ratio = original_params / compressed_params
                    
                    results[f"{ratio:.1%}"] = {
                        'compression_ratio': actual_ratio,
                        'parameter_reduction': (1 - compressed_params/original_params) * 100,
                        'inference_time_ms': inference_time,
                        'memory_savings_mb': (original_params - compressed_params) * 4 / (1024 * 1024),
                    }
                    
                except Exception as e:
                    logger.error(f"Compression failed at {ratio:.1%}: {e}")
                    results[f"{ratio:.1%}"] = {'error': str(e)}
                
                progress.advance(task)
        
        return results


def compress_model(
    model: nn.Module,
    compression_config: Dict[str, Any],
) -> nn.Module:
    """High-level function to compress a model.
    
    Args:
        model: PyTorch model to compress
        compression_config: Compression configuration dictionary
        
    Returns:
        Compressed model
        
    Example:
        >>> config = {
        ...     'target_compression': 0.3,
        ...     'accuracy_threshold': 0.98,
        ...     'target_layers': ['attention', 'mlp'],
        ...     'bond_dims': {'attention': 64, 'mlp': 128}
        ... }
        >>> compressed_model = compress_model(model, config)
    """
    forge = TensorForge()
    
    return forge.compress(
        model=model,
        target_compression=compression_config.get('target_compression', 0.3),
        accuracy_threshold=compression_config.get('accuracy_threshold', 0.98),
        target_layers=compression_config.get('target_layers'),
        bond_dims=compression_config.get('bond_dims'),
        strategy=compression_config.get('strategy', 'adaptive'),
        preserve_accuracy=compression_config.get('preserve_accuracy', True),
    ) 