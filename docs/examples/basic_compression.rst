Basic Compression Example
========================

This example demonstrates how to use TensorForge for basic neural network compression, including a complete MNIST classification workflow.

Simple Linear Model Compression
------------------------------

Let's start with a simple example compressing a basic linear model:

.. code-block:: python

    import torch
    import torch.nn as nn
    import torch.optim as optim
    from tensorforge import TensorForge
    from tensorforge.core.utils import calculate_compression_metrics

    # Create a simple model
    class SimpleModel(nn.Module):
        def __init__(self, input_size=784, hidden_size=512, output_size=10):
            super().__init__()
            self.fc1 = nn.Linear(input_size, hidden_size)
            self.fc2 = nn.Linear(hidden_size, hidden_size)
            self.fc3 = nn.Linear(hidden_size, output_size)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.2)
        
        def forward(self, x):
            x = x.view(x.size(0), -1)  # Flatten
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.relu(self.fc2(x))
            x = self.dropout(x)
            x = self.fc3(x)
            return x

    # Create model and data
    model = SimpleModel()
    x = torch.randn(32, 28, 28)  # Batch of 32 MNIST-like images
    y = torch.randint(0, 10, (32,))  # Random labels

    # Train the model briefly
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for epoch in range(5):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

    # Compress the model
    forge = TensorForge(verbose=True)
    compressed_model = forge.compress(
        model,
        target_compression=0.3,  # 70% parameter reduction
        accuracy_threshold=0.95,
        target_layers=['fc1', 'fc2', 'fc3']  # Compress all linear layers
    )

    # Compare models
    metrics = calculate_compression_metrics(model, compressed_model)
    print(f"\nCompression Results:")
    print(f"Parameter compression ratio: {metrics['parameter_compression_ratio']:.2f}x")
    print(f"Memory reduction: {metrics['memory_reduction_percent']:.1f}%")
    print(f"Memory savings: {metrics['memory_savings_mb']:.1f} MB")

    # Test both models
    model.eval()
    compressed_model.eval()
    
    with torch.no_grad():
        original_output = model(x)
        compressed_output = compressed_model(x)
        
        # Compare outputs
        output_diff = torch.mean(torch.abs(original_output - compressed_output))
        print(f"Output difference: {output_diff:.6f}")

MNIST Classification with Compression
------------------------------------

Here's a complete example using MNIST dataset:

.. code-block:: python

    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torchvision
    import torchvision.transforms as transforms
    from tensorforge import TensorForge
    from tensorforge.core.utils import calculate_compression_metrics

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load MNIST dataset
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = torchvision.datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=64, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=64, shuffle=False
    )

    # Create a larger model for better compression demonstration
    class MNISTModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(784, 1024)
            self.fc2 = nn.Linear(1024, 512)
            self.fc3 = nn.Linear(512, 256)
            self.fc4 = nn.Linear(256, 10)
            self.relu = nn.ReLU()
            self.dropout = nn.Dropout(0.3)
        
        def forward(self, x):
            x = x.view(x.size(0), -1)  # Flatten
            x = self.relu(self.fc1(x))
            x = self.dropout(x)
            x = self.relu(self.fc2(x))
            x = self.dropout(x)
            x = self.relu(self.fc3(x))
            x = self.dropout(x)
            x = self.fc4(x)
            return x

    # Create and train the model
    model = MNISTModel().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    def train_epoch(model, loader, criterion, optimizer):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
            if batch_idx % 100 == 0:
                print(f'Batch {batch_idx}/{len(loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Accuracy: {100.*correct/total:.2f}%')
        
        return total_loss / len(loader), 100. * correct / total

    def test(model, loader, criterion):
        model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                total_loss += criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        return total_loss / len(loader), 100. * correct / total

    # Train the model
    print("Training original model...")
    for epoch in range(3):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        test_loss, test_acc = test(model, test_loader, criterion)
        print(f'Epoch {epoch+1}: Train Loss: {train_loss:.4f}, '
              f'Train Acc: {train_acc:.2f}%, '
              f'Test Loss: {test_loss:.4f}, '
              f'Test Acc: {test_acc:.2f}%')

    print(f"\nOriginal model test accuracy: {test_acc:.2f}%")

    # Analyze model for compression
    forge = TensorForge(device=device, verbose=True)
    analysis = forge.analyze_model(model)
    
    print("\nModel Analysis:")
    for layer_name, info in analysis['layer_analysis'].items():
        print(f"  {layer_name}: {info['params']:,} params, "
              f"{info['potential_savings']:.1%} compression potential")

    # Compress the model
    print("\nCompressing model...")
    compressed_model = forge.compress(
        model,
        target_compression=0.4,  # 60% parameter reduction
        accuracy_threshold=0.95,
        strategy='adaptive'
    )

    # Compare models
    metrics = calculate_compression_metrics(model, compressed_model)
    print(f"\nCompression Results:")
    print(f"Original parameters: {metrics['original_parameters']:,}")
    print(f"Compressed parameters: {metrics['compressed_parameters']:,}")
    print(f"Parameter compression ratio: {metrics['parameter_compression_ratio']:.2f}x")
    print(f"Memory reduction: {metrics['memory_reduction_percent']:.1f}%")
    print(f"Memory savings: {metrics['memory_savings_mb']:.1f} MB")

    # Test compressed model
    compressed_model = compressed_model.to(device)
    test_loss_compressed, test_acc_compressed = test(
        compressed_model, test_loader, criterion
    )
    
    print(f"\nCompressed model test accuracy: {test_acc_compressed:.2f}%")
    print(f"Accuracy difference: {test_acc - test_acc_compressed:.2f}%")

    # Benchmark inference speed
    import time
    
    def benchmark_inference(model, loader, num_runs=100):
        model.eval()
        times = []
        
        with torch.no_grad():
            for i, (data, _) in enumerate(loader):
                if i >= num_runs:
                    break
                data = data.to(device)
                
                start_time = time.time()
                _ = model(data)
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                end_time = time.time()
                
                times.append(end_time - start_time)
        
        return sum(times) / len(times)

    print("\nBenchmarking inference speed...")
    original_time = benchmark_inference(model, test_loader, num_runs=50)
    compressed_time = benchmark_inference(compressed_model, test_loader, num_runs=50)
    
    print(f"Original model inference time: {original_time*1000:.2f} ms")
    print(f"Compressed model inference time: {compressed_time*1000:.2f} ms")
    print(f"Speedup: {original_time/compressed_time:.2f}x")

Using MPO Layers Directly
------------------------

For more control, you can work with MPO layers directly:

.. code-block:: python

    import torch
    import torch.nn as nn
    from tensorforge.core import MPOLinear, MPOLayer

    # Create a model with MPO layers
    class MPOModel(nn.Module):
        def __init__(self, input_size=784, hidden_size=512, output_size=10):
            super().__init__()
            # Use MPO linear layers
            self.fc1 = MPOLinear(input_size, hidden_size, bond_dim=64)
            self.fc2 = MPOLinear(hidden_size, hidden_size, bond_dim=32)
            self.fc3 = MPOLinear(hidden_size, output_size, bond_dim=16)
            self.relu = nn.ReLU()
        
        def forward(self, x):
            x = x.view(x.size(0), -1)
            x = self.relu(self.fc1(x))
            x = self.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    # Create model
    mpo_model = MPOModel()
    
    # Compress existing weights into MPO layers
    original_model = nn.Sequential(
        nn.Linear(784, 512),
        nn.ReLU(),
        nn.Linear(512, 512),
        nn.ReLU(),
        nn.Linear(512, 10)
    )
    
    # Transfer weights to MPO layers
    mpo_model.fc1.compress_from_linear(original_model[0])
    mpo_model.fc2.compress_from_linear(original_model[2])
    mpo_model.fc3.compress_from_linear(original_model[4])
    
    # Check compression ratios
    print("MPO Layer Compression Ratios:")
    print(f"FC1: {mpo_model.fc1.get_compression_ratio():.2f}x")
    print(f"FC2: {mpo_model.fc2.get_compression_ratio():.2f}x")
    print(f"FC3: {mpo_model.fc3.get_compression_ratio():.2f}x")

    # Test the model
    x = torch.randn(32, 28, 28)
    output = mpo_model(x)
    print(f"Output shape: {output.shape}")

Advanced Compression Strategies
------------------------------

Demonstrate different compression strategies:

.. code-block:: python

    import torch
    import torch.nn as nn
    from tensorforge import TensorForge

    # Create a model
    model = nn.Sequential(
        nn.Linear(784, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Linear(512, 10)
    )

    forge = TensorForge(verbose=True)

    # Strategy 1: Adaptive compression
    print("Strategy 1: Adaptive compression")
    adaptive_model = forge.compress(
        model,
        target_compression=0.3,
        strategy='adaptive'
    )

    # Strategy 2: Aggressive compression
    print("\nStrategy 2: Aggressive compression")
    aggressive_model = forge.compress(
        model,
        target_compression=0.3,
        strategy='aggressive'
    )

    # Strategy 3: Fixed compression with specific bond dimensions
    print("\nStrategy 3: Fixed compression with specific bond dimensions")
    fixed_model = forge.compress(
        model,
        target_compression=0.3,
        strategy='fixed',
        bond_dims={'0': 128, '2': 64, '4': 32}
    )

    # Compare strategies
    from tensorforge.core.utils import calculate_compression_metrics
    
    strategies = {
        'Adaptive': adaptive_model,
        'Aggressive': aggressive_model,
        'Fixed': fixed_model
    }
    
    print("\nStrategy Comparison:")
    for name, compressed_model in strategies.items():
        metrics = calculate_compression_metrics(model, compressed_model)
        print(f"{name}:")
        print(f"  Compression ratio: {metrics['parameter_compression_ratio']:.2f}x")
        print(f"  Memory reduction: {metrics['memory_reduction_percent']:.1f}%")

Error Handling and Validation
---------------------------

Show how to handle errors and validate configurations:

.. code-block:: python

    from tensorforge import TensorForge
    from tensorforge.core.utils import validate_compression_config
    import torch.nn as nn

    # Create a model
    model = nn.Sequential(nn.Linear(784, 512), nn.Linear(512, 10))
    forge = TensorForge()

    # Example 1: Invalid configuration
    try:
        invalid_config = {
            'target_compression': 1.5,  # Invalid: > 1.0
            'accuracy_threshold': 0.98
        }
        validated = validate_compression_config(invalid_config)
    except ValueError as e:
        print(f"Configuration error caught: {e}")

    # Example 2: Valid configuration
    try:
        valid_config = {
            'target_compression': 0.3,
            'accuracy_threshold': 0.98,
            'bond_dims': {'0': 64, '2': 32}
        }
        validated = validate_compression_config(valid_config)
        print("Configuration is valid!")
        
        # Use validated configuration
        compressed_model = forge.compress(model, **validated)
        
    except Exception as e:
        print(f"Unexpected error: {e}")

    # Example 3: Handle compression errors
    try:
        # Try to compress with very aggressive settings
        compressed_model = forge.compress(
            model,
            target_compression=0.9,  # 90% compression
            accuracy_threshold=0.99  # Very high accuracy requirement
        )
    except RuntimeError as e:
        print(f"Compression failed: {e}")
        print("Trying with more conservative settings...")
        
        # Fallback to more conservative settings
        compressed_model = forge.compress(
            model,
            target_compression=0.3,
            accuracy_threshold=0.95
        )

Performance Monitoring
---------------------

Monitor compression performance and memory usage:

.. code-block:: python

    import torch
    import psutil
    import time
    from tensorforge import TensorForge
    from tensorforge.core.utils import get_model_memory_usage

    # Create a large model for demonstration
    model = nn.Sequential(
        nn.Linear(784, 2048),
        nn.ReLU(),
        nn.Linear(2048, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512),
        nn.ReLU(),
        nn.Linear(512, 10)
    )

    # Monitor system memory
    def get_memory_usage():
        process = psutil.Process()
        return process.memory_info().rss / 1024 / 1024  # MB

    print(f"Initial memory usage: {get_memory_usage():.1f} MB")

    # Get model memory usage
    model_memory = get_model_memory_usage(model)
    print(f"Model memory usage: {model_memory['mb']:.1f} MB")

    # Compress with memory monitoring
    forge = TensorForge(verbose=True)
    
    start_time = time.time()
    start_memory = get_memory_usage()
    
    compressed_model = forge.compress(
        model,
        target_compression=0.3,
        strategy='adaptive'
    )
    
    end_time = time.time()
    end_memory = get_memory_usage()
    
    compression_time = end_time - start_time
    memory_peak = end_memory - start_memory
    
    print(f"\nCompression Performance:")
    print(f"Compression time: {compression_time:.2f} seconds")
    print(f"Memory peak: {memory_peak:.1f} MB")
    
    # Compare memory usage
    compressed_memory = get_model_memory_usage(compressed_model)
    print(f"Original model: {model_memory['mb']:.1f} MB")
    print(f"Compressed model: {compressed_memory['mb']:.1f} MB")
    print(f"Memory savings: {model_memory['mb'] - compressed_memory['mb']:.1f} MB")

Next Steps
----------

After completing this basic compression example:

1. **Explore Advanced Features**: Try the :doc:`../guides/advanced` guide
2. **Transformer Compression**: Check out :doc:`../examples/transformer_compression`
3. **LLM Integration**: See :doc:`../examples/llm_integration`
4. **Performance Optimization**: Learn about GPU acceleration and memory optimization
5. **Custom Models**: Apply compression to your own models

For more examples and advanced usage, see the other example notebooks and the API reference. 