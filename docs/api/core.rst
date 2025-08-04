Core API Reference
=================

This page documents the core TensorForge API for MPO-based neural network compression.

TensorForge Class
----------------

.. autoclass:: tensorforge.core.compression.TensorForge
   :members:
   :undoc-members:
   :show-inheritance:

MPO Layer Classes
----------------

MPOLayer
^^^^^^^^

.. autoclass:: tensorforge.core.mpo_layer.MPOLayer
   :members:
   :undoc-members:
   :show-inheritance:

MPOLinear
^^^^^^^^^

.. autoclass:: tensorforge.core.mpo_layer.MPOLinear
   :members:
   :undoc-members:
   :show-inheritance:

MPO Decomposition Classes
------------------------

MPODecomposition
^^^^^^^^^^^^^^^

.. autoclass:: tensorforge.core.decomposition.MPODecomposition
   :members:
   :undoc-members:
   :show-inheritance:

AdaptiveMPODecomposition
^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: tensorforge.core.decomposition.AdaptiveMPODecomposition
   :members:
   :undoc-members:
   :show-inheritance:

High-Level Functions
-------------------

.. autofunction:: tensorforge.core.compression.compress_model

.. autofunction:: tensorforge.core.utils.analyze_model_for_compression

.. autofunction:: tensorforge.core.utils.estimate_mpo_savings

.. autofunction:: tensorforge.core.utils.count_model_parameters

.. autofunction:: tensorforge.core.utils.get_model_memory_usage

.. autofunction:: tensorforge.core.utils.calculate_compression_metrics

.. autofunction:: tensorforge.core.utils.validate_compression_config

.. autofunction:: tensorforge.core.utils.find_optimal_bond_dimension

.. autofunction:: tensorforge.core.utils.tensor_to_mpo_format

.. autofunction:: tensorforge.core.utils.mpo_to_tensor_format

.. autofunction:: tensorforge.core.utils.calculate_layer_sensitivity

.. autofunction:: tensorforge.core.utils.format_bytes

.. autofunction:: tensorforge.core.utils.format_number

Usage Examples
-------------

Basic Compression
^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge import TensorForge
    import torch.nn as nn

    # Create a model
    model = nn.Sequential(
        nn.Linear(784, 512),
        nn.ReLU(),
        nn.Linear(512, 10)
    )

    # Compress the model
    forge = TensorForge()
    compressed_model = forge.compress(
        model,
        target_compression=0.3,
        accuracy_threshold=0.98
    )

Using MPO Layers Directly
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.core import MPOLayer, MPOLinear
    import torch

    # Create an MPO layer
    mpo_layer = MPOLayer(
        input_dims=[784],
        output_dims=[512],
        bond_dim=50,
        mode="native"
    )

    # Create an MPO linear layer
    mpo_linear = MPOLinear(
        in_features=784,
        out_features=512,
        bond_dim=50
    )

    # Use in forward pass
    x = torch.randn(32, 784)
    output = mpo_linear(x)

MPO Decomposition
^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.core import MPODecomposition, AdaptiveMPODecomposition
    import torch

    # Create a weight tensor
    weight = torch.randn(512, 784)

    # Basic MPO decomposition
    mpo = MPODecomposition(
        weight,
        bond_dim=50,
        method="svd"
    )

    # Adaptive MPO decomposition
    adaptive_mpo = AdaptiveMPODecomposition(
        weight,
        target_compression=0.3,
        accuracy_threshold=0.95
    )

    # Contract with input
    input_tensor = torch.randn(32, 784)
    output = mpo.contract(input_tensor)

Model Analysis
^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.core.utils import analyze_model_for_compression
    import torchvision.models as models

    # Load a model
    model = models.resnet18(pretrained=True)

    # Analyze for compression
    analysis = analyze_model_for_compression(model)

    # Print analysis results
    for layer_name, info in analysis.items():
        print(f"{layer_name}:")
        print(f"  Parameters: {info['params']:,}")
        print(f"  Compression potential: {info['potential_savings']:.1%}")
        print(f"  Priority score: {info['priority']:.0f}")

Compression Metrics
^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.core.utils import calculate_compression_metrics
    import torch.nn as nn

    # Original and compressed models
    original_model = nn.Sequential(nn.Linear(784, 512), nn.Linear(512, 10))
    compressed_model = nn.Sequential(nn.Linear(784, 256), nn.Linear(256, 10))

    # Calculate metrics
    metrics = calculate_compression_metrics(original_model, compressed_model)

    print(f"Parameter compression ratio: {metrics['parameter_compression_ratio']:.2f}x")
    print(f"Memory reduction: {metrics['memory_reduction_percent']:.1f}%")
    print(f"Memory savings: {metrics['memory_savings_mb']:.1f} MB")

Configuration Validation
^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.core.utils import validate_compression_config

    # Configuration to validate
    config = {
        'target_compression': 0.3,
        'accuracy_threshold': 0.98,
        'bond_dims': {'fc': 64},
        'strategy': 'adaptive'
    }

    # Validate configuration
    try:
        validated_config = validate_compression_config(config)
        print("Configuration is valid!")
    except ValueError as e:
        print(f"Configuration error: {e}")

Layer Sensitivity Analysis
^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.core.utils import calculate_layer_sensitivity
    import torch.nn as nn

    # Create model and test data
    model = nn.Sequential(nn.Linear(784, 512), nn.Linear(512, 10))
    test_input = torch.randn(32, 784)
    test_target = torch.randint(0, 10, (32,))
    criterion = nn.CrossEntropyLoss()

    # Calculate layer sensitivity
    sensitivity = calculate_layer_sensitivity(
        model, test_input, test_target, criterion
    )

    for layer_name, score in sensitivity.items():
        print(f"{layer_name}: sensitivity {score:.3f}")

Advanced Usage
-------------

Custom MPO Layer
^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.core import MPOLayer
    import torch.nn as nn

    class CustomMPOLayer(MPOLayer):
        def __init__(self, input_dims, output_dims, bond_dim=100):
            super().__init__(input_dims, output_dims, bond_dim)
            
        def forward(self, x):
            # Custom forward pass implementation
            return super().forward(x)

    # Use custom MPO layer
    custom_mpo = CustomMPOLayer([784], [512], bond_dim=50)

Batch Processing
^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge import TensorForge
    import torch

    # Process multiple models
    models = [torch.nn.Linear(784, 512) for _ in range(5)]
    forge = TensorForge()

    compressed_models = []
    for model in models:
        compressed = forge.compress(model, target_compression=0.3)
        compressed_models.append(compressed)

Memory-Efficient Compression
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge import TensorForge
    import torch

    # For large models, use memory-efficient settings
    forge = TensorForge(device="cuda")
    
    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()
    
    compressed_model = forge.compress(
        model,
        target_compression=0.3,
        strategy='aggressive',  # More memory efficient
        preserve_accuracy=False  # Disable accuracy preservation for speed
    )

Error Handling
-------------

.. code-block:: python

    from tensorforge import TensorForge
    from tensorforge.core.utils import validate_compression_config

    try:
        # Validate configuration
        config = {
            'target_compression': 0.3,
            'accuracy_threshold': 0.98
        }
        validated_config = validate_compression_config(config)
        
        # Compress model
        forge = TensorForge()
        compressed_model = forge.compress(model, **validated_config)
        
    except ValueError as e:
        print(f"Configuration error: {e}")
    except RuntimeError as e:
        print(f"Runtime error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")

Performance Optimization
-----------------------

GPU Acceleration
^^^^^^^^^^^^^^^^

.. code-block:: python

    import torch
    from tensorforge import TensorForge

    # Use GPU if available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    forge = TensorForge(device=device)

    # Enable mixed precision for better performance
    if device == "cuda":
        with torch.cuda.amp.autocast():
            compressed_model = forge.compress(model, target_compression=0.3)

Memory Optimization
^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge import TensorForge
    import torch

    # Use memory-efficient settings
    forge = TensorForge(device="cuda")
    
    # Enable gradient checkpointing
    model.gradient_checkpointing_enable()
    
    # Use mixed precision
    model = model.half()
    
    compressed_model = forge.compress(
        model,
        target_compression=0.3,
        strategy='aggressive'
    )

Batch Processing
^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge import TensorForge
    import torch

    # Process models in batches
    forge = TensorForge()
    
    def compress_batch(models, batch_size=4):
        compressed_models = []
        for i in range(0, len(models), batch_size):
            batch = models[i:i+batch_size]
            for model in batch:
                compressed = forge.compress(model, target_compression=0.3)
                compressed_models.append(compressed)
        return compressed_models

API Reference Index
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search` 