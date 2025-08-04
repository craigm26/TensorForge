Quick Start Guide
================

This guide will help you get started with TensorForge compression in just a few minutes.

Basic Usage
----------

TensorForge makes neural network compression simple. Here's a basic example:

.. code-block:: python

    import torch
    import torch.nn as nn
    from tensorforge import TensorForge

    # Create a simple neural network
    model = nn.Sequential(
        nn.Linear(784, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 10)
    )

    # Initialize TensorForge
    forge = TensorForge(device="auto", verbose=True)

    # Compress the model
    compressed_model = forge.compress(
        model,
        target_compression=0.3,  # 70% parameter reduction
        accuracy_threshold=0.98
    )

    # Compare model sizes
    original_params = sum(p.numel() for p in model.parameters())
    compressed_params = sum(p.numel() for p in compressed_model.parameters())
    
    print(f"Original parameters: {original_params:,}")
    print(f"Compressed parameters: {compressed_params:,}")
    print(f"Compression ratio: {original_params/compressed_params:.2f}x")

Compressing Existing Models
--------------------------

You can easily compress pre-trained models:

.. code-block:: python

    import torch
    import torchvision.models as models
    from tensorforge import TensorForge

    # Load a pre-trained model
    model = models.resnet18(pretrained=True)
    
    # Initialize TensorForge
    forge = TensorForge(device="cuda" if torch.cuda.is_available() else "cpu")
    
    # Analyze the model first
    analysis = forge.analyze_model(model)
    print("Model analysis:")
    for layer_name, info in analysis['layer_analysis'].items():
        print(f"  {layer_name}: {info['params']:,} params, "
              f"{info['potential_savings']:.1%} compression potential")
    
    # Compress with specific layers
    compressed_model = forge.compress(
        model,
        target_compression=0.5,  # 50% parameter reduction
        target_layers=['fc'],    # Only compress the final layer
        strategy='adaptive'
    )

Advanced Compression
-------------------

For more control over the compression process:

.. code-block:: python

    from tensorforge import TensorForge, compress_model

    # Method 1: Using the TensorForge class
    forge = TensorForge(verbose=True)
    compressed_model = forge.compress(
        model,
        target_compression=0.4,
        accuracy_threshold=0.95,
        bond_dims={'fc': 64, 'layer1.0.conv1': 32},  # Layer-specific bond dimensions
        strategy='aggressive',  # More aggressive compression
        preserve_accuracy=True
    )

    # Method 2: Using the high-level function
    config = {
        'target_compression': 0.4,
        'accuracy_threshold': 0.95,
        'target_layers': ['fc', 'layer4.1.conv2'],
        'bond_dims': {'fc': 64, 'layer4.1.conv2': 32},
        'strategy': 'adaptive',
        'preserve_accuracy': True
    }
    
    compressed_model = compress_model(model, config)

Benchmarking Compression
-----------------------

Compare different compression ratios:

.. code-block:: python

    import torch
    from tensorforge import TensorForge

    # Create test input
    test_input = torch.randn(1, 3, 224, 224)
    
    forge = TensorForge()
    
    # Benchmark different compression ratios
    results = forge.benchmark_compression(
        model,
        test_input,
        compression_ratios=[0.1, 0.3, 0.5, 0.7]
    )
    
    print("Compression Benchmark Results:")
    for ratio, metrics in results.items():
        if 'error' not in metrics:
            print(f"  {ratio} compression:")
            print(f"    Parameter reduction: {metrics['parameter_reduction']:.1f}%")
            print(f"    Memory savings: {metrics['memory_savings_mb']:.1f} MB")
            print(f"    Inference time: {metrics['inference_time_ms']:.2f} ms")

Using MPO Layers Directly
------------------------

For more advanced usage, you can work with MPO layers directly:

.. code-block:: python

    from tensorforge.core import MPOLayer, MPOLinear
    import torch.nn as nn

    # Create an MPO linear layer
    mpo_layer = MPOLinear(
        in_features=784,
        out_features=512,
        bond_dim=50,  # Controls compression ratio
        bias=True
    )
    
    # Compress an existing linear layer
    original_layer = nn.Linear(784, 512)
    mpo_layer.compress_from_linear(original_layer)
    
    # Use in a model
    model = nn.Sequential(
        mpo_layer,
        nn.ReLU(),
        nn.Linear(512, 10)
    )
    
    # Check compression ratio
    compression_ratio = mpo_layer.get_compression_ratio()
    print(f"MPO layer compression ratio: {compression_ratio:.2f}x")

Working with Custom Models
-------------------------

TensorForge works with any PyTorch model:

.. code-block:: python

    import torch.nn as nn
    from tensorforge import TensorForge

    class CustomModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 64, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 128, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            self.classifier = nn.Sequential(
                nn.Linear(128, 256),
                nn.ReLU(),
                nn.Linear(256, 10)
            )
        
        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

    # Create and compress custom model
    model = CustomModel()
    forge = TensorForge()
    
    compressed_model = forge.compress(
        model,
        target_compression=0.3,
        target_layers=['classifier.0', 'classifier.2']  # Compress linear layers
    )

Error Handling and Validation
----------------------------

TensorForge includes comprehensive error handling:

.. code-block:: python

    from tensorforge import TensorForge
    from tensorforge.core.utils import validate_compression_config

    # Validate configuration before compression
    config = {
        'target_compression': 0.3,
        'accuracy_threshold': 0.98,
        'bond_dims': {'fc': 64}
    }
    
    try:
        validated_config = validate_compression_config(config)
        forge = TensorForge()
        compressed_model = forge.compress(model, **validated_config)
    except ValueError as e:
        print(f"Configuration error: {e}")
    except Exception as e:
        print(f"Compression failed: {e}")

Performance Tips
---------------

For optimal performance:

.. code-block:: python

    from tensorforge import TensorForge
    import torch

    # Use GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    forge = TensorForge(device=device)
    
    # For large models, use memory-efficient settings
    compressed_model = forge.compress(
        model,
        target_compression=0.3,
        strategy='adaptive',  # Automatically find optimal bond dimensions
        preserve_accuracy=True
    )
    
    # Enable mixed precision for better memory efficiency
    if device == "cuda":
        compressed_model = compressed_model.half()  # Use FP16

Next Steps
----------

Now that you've completed the quick start:

1. **Explore Examples**: Check out the :doc:`../examples/basic_compression` example
2. **Learn Advanced Features**: Read the :doc:`../guides/advanced` guide
3. **Understand the API**: Browse the :doc:`../api/core` reference
4. **Join the Community**: Visit our `GitHub discussions <https://github.com/tensorforge/tensorforge/discussions>`_

Common Issues
------------

**Compression is too aggressive**
    Try reducing the target compression or using the 'adaptive' strategy:

    .. code-block:: python

        compressed_model = forge.compress(
            model,
            target_compression=0.2,  # Less aggressive
            strategy='adaptive'
        )

**Model accuracy drops too much**
    Increase the accuracy threshold or use layer-specific bond dimensions:

    .. code-block:: python

        compressed_model = forge.compress(
            model,
            accuracy_threshold=0.99,  # Higher threshold
            bond_dims={'fc': 128}     # Larger bond dimension
        )

**Memory issues with large models**
    Use memory-efficient settings and consider model sharding:

    .. code-block:: python

        forge = TensorForge(device="cuda")
        compressed_model = forge.compress(
            model,
            target_compression=0.3,
            strategy='aggressive'  # More memory efficient
        )

For more help, see the :doc:`../development/faq` or open an issue on GitHub. 