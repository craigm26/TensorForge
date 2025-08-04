Backend API Reference
====================

This page documents the backend system that provides framework-specific implementations for TensorForge.

Base Backend Interface
---------------------

.. autoclass:: tensorforge.backends.base_backend.BaseBackend
   :members:
   :undoc-members:
   :show-inheritance:

PyTorch Backend
--------------

.. autoclass:: tensorforge.backends.pytorch_backend.PyTorchBackend
   :members:
   :undoc-members:
   :show-inheritance:

Usage Examples
-------------

Basic Backend Usage
^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend
    import torch

    # Initialize PyTorch backend
    backend = PyTorchBackend(device="cuda")

    # Create tensors
    tensor = backend.create_tensor([[1, 2, 3], [4, 5, 6]], dtype="float32")
    print(f"Tensor shape: {backend.tensor_shape(tensor)}")
    print(f"Tensor device: {backend.tensor_device(tensor)}")

    # Perform operations
    zeros = backend.zeros((3, 3))
    ones = backend.ones((3, 3))
    random = backend.randn((3, 3))

    # Matrix operations
    result = backend.matmul(random, random.T)
    print(f"Matrix multiplication result shape: {backend.tensor_shape(result)}")

Advanced Backend Operations
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend
    import torch

    backend = PyTorchBackend(device="cuda")

    # SVD decomposition
    matrix = backend.randn((100, 50))
    U, S, V = backend.svd(matrix)
    print(f"U shape: {backend.tensor_shape(U)}")
    print(f"S shape: {backend.tensor_shape(S)}")
    print(f"V shape: {backend.tensor_shape(V)}")

    # QR decomposition
    Q, R = backend.qr(matrix)
    print(f"Q shape: {backend.tensor_shape(Q)}")
    print(f"R shape: {backend.tensor_shape(R)}")

    # Einstein summation
    a = backend.randn((3, 4))
    b = backend.randn((4, 5))
    c = backend.einsum("ij,jk->ik", a, b)
    print(f"Einsum result shape: {backend.tensor_shape(c)}")

Tensor Manipulation
^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend

    backend = PyTorchBackend()

    # Create and manipulate tensors
    tensor = backend.randn((2, 3, 4))

    # Reshape
    reshaped = backend.reshape(tensor, (6, 4))
    print(f"Reshaped: {backend.tensor_shape(reshaped)}")

    # Transpose
    transposed = backend.transpose(tensor, (0, 2, 1))
    print(f"Transposed: {backend.tensor_shape(transposed)}")

    # Squeeze and unsqueeze
    squeezed = backend.squeeze(tensor, dim=1)
    print(f"Squeezed: {backend.tensor_shape(squeezed)}")

    unsqueezed = backend.unsqueeze(squeezed, dim=1)
    print(f"Unsqueezed: {backend.tensor_shape(unsqueezed)}")

Device Management
^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend
    import torch

    # Check device availability
    backend = PyTorchBackend()
    print(f"Backend available: {backend.is_available()}")
    print(f"Device count: {backend.get_device_count()}")
    print(f"Device name: {backend.get_device_name('cuda')}")

    # Move tensors between devices
    tensor = backend.randn((3, 3))
    print(f"Original device: {backend.tensor_device(tensor)}")

    if torch.cuda.is_available():
        gpu_tensor = backend.move_tensor(tensor, "cuda")
        print(f"GPU device: {backend.tensor_device(gpu_tensor)}")

        cpu_tensor = backend.move_tensor(gpu_tensor, "cpu")
        print(f"CPU device: {backend.tensor_device(cpu_tensor)}")

Data Type Management
^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend

    backend = PyTorchBackend()

    # Create tensors with different data types
    float32_tensor = backend.create_tensor([1, 2, 3], dtype="float32")
    float64_tensor = backend.create_tensor([1, 2, 3], dtype="float64")
    int32_tensor = backend.create_tensor([1, 2, 3], dtype="int32")

    print(f"Float32 dtype: {backend.tensor_dtype(float32_tensor)}")
    print(f"Float64 dtype: {backend.tensor_dtype(float64_tensor)}")
    print(f"Int32 dtype: {backend.tensor_dtype(int32_tensor)}")

    # Convert between data types
    converted = backend.to(float32_tensor, dtype="float64")
    print(f"Converted dtype: {backend.tensor_dtype(converted)}")

Numpy Integration
^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend
    import numpy as np

    backend = PyTorchBackend()

    # Convert numpy array to tensor
    numpy_array = np.random.randn(3, 3)
    tensor = backend.numpy_to_tensor(numpy_array)
    print(f"Tensor from numpy: {backend.tensor_shape(tensor)}")

    # Convert tensor to numpy array
    numpy_result = backend.tensor_to_numpy(tensor)
    print(f"Numpy from tensor: {numpy_result.shape}")

    # Verify they're the same
    print(f"Arrays equal: {np.allclose(numpy_array, numpy_result)}")

PyTorch-Specific Features
^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend
    import torch

    backend = PyTorchBackend()

    # Gradient computation
    tensor = backend.randn((3, 3))
    backend.set_requires_grad(tensor, True)
    print(f"Requires grad: {backend.requires_grad(tensor)}")

    # Compute gradients
    result = backend.matmul(tensor, tensor.T)
    backend.backward(result.sum())

    # Gradient context management
    with backend.no_grad():
        # Operations in this context won't compute gradients
        result = backend.matmul(tensor, tensor.T)

    # Clone tensors
    cloned = backend.clone(tensor)
    print(f"Cloned tensor shape: {backend.tensor_shape(cloned)}")

    # Detach from computation graph
    detached = backend.detach(tensor)
    print(f"Detached requires grad: {backend.requires_grad(detached)}")

Saving and Loading
^^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend
    import tempfile
    import os

    backend = PyTorchBackend()

    # Create a tensor
    tensor = backend.randn((3, 3))

    # Save tensor
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pt') as f:
        backend.save_tensor(tensor, f.name)
        
        # Load tensor
        loaded_tensor = backend.load_tensor(f.name)
        
        # Clean up
        os.unlink(f.name)

    print(f"Original shape: {backend.tensor_shape(tensor)}")
    print(f"Loaded shape: {backend.tensor_shape(loaded_tensor)}")

Performance Optimization
-----------------------

Memory Management
^^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend
    import torch

    backend = PyTorchBackend(device="cuda")

    # Clear GPU cache
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Use mixed precision
    tensor = backend.create_tensor([1, 2, 3], dtype="float16")
    print(f"Mixed precision dtype: {backend.tensor_dtype(tensor)}")

Batch Operations
^^^^^^^^^^^^^^^

.. code-block:: python

    from tensorforge.backends import PyTorchBackend

    backend = PyTorchBackend()

    # Stack multiple tensors
    tensors = [backend.randn((3, 3)) for _ in range(5)]
    stacked = backend.stack(tensors, dim=0)
    print(f"Stacked shape: {backend.tensor_shape(stacked)}")

    # Concatenate tensors
    concatenated = backend.cat(tensors, dim=0)
    print(f"Concatenated shape: {backend.tensor_shape(concatenated)}")

Error Handling
-------------

.. code-block:: python

    from tensorforge.backends import PyTorchBackend

    try:
        backend = PyTorchBackend(device="cuda")
        
        # Check if backend is available
        if not backend.is_available():
            raise RuntimeError("PyTorch backend not available")
        
        # Perform operations
        tensor = backend.randn((3, 3))
        result = backend.matmul(tensor, tensor.T)
        
    except ImportError as e:
        print(f"PyTorch not installed: {e}")
    except RuntimeError as e:
        print(f"Runtime error: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")

Custom Backend Implementation
---------------------------

.. code-block:: python

    from tensorforge.backends.base_backend import BaseBackend
    import numpy as np

    class CustomBackend(BaseBackend):
        """Custom backend implementation example."""
        
        def __init__(self, device: str = "cpu"):
            super().__init__(device)
            self.numpy_device = device
        
        def create_tensor(self, data, dtype=None):
            return np.array(data, dtype=dtype)
        
        def tensor_shape(self, tensor):
            return tensor.shape
        
        def tensor_dtype(self, tensor):
            return str(tensor.dtype)
        
        def tensor_device(self, tensor):
            return self.numpy_device
        
        def move_tensor(self, tensor, device):
            # For numpy, just return the tensor (no device movement)
            return tensor
        
        def tensor_to_numpy(self, tensor):
            return tensor
        
        def numpy_to_tensor(self, array, device=None):
            return array
        
        def matmul(self, a, b):
            return np.matmul(a, b)
        
        def einsum(self, equation, *tensors):
            return np.einsum(equation, *tensors)
        
        def svd(self, tensor, full_matrices=False):
            return np.linalg.svd(tensor, full_matrices=full_matrices)
        
        def qr(self, tensor):
            return np.linalg.qr(tensor)
        
        def norm(self, tensor, p=None):
            return np.linalg.norm(tensor, ord=p)
        
        def zeros(self, shape, dtype=None):
            return np.zeros(shape, dtype=dtype)
        
        def ones(self, shape, dtype=None):
            return np.ones(shape, dtype=dtype)
        
        def randn(self, shape, dtype=None):
            return np.random.randn(*shape).astype(dtype or np.float32)
        
        def eye(self, n, dtype=None):
            return np.eye(n, dtype=dtype)
        
        def reshape(self, tensor, shape):
            return tensor.reshape(shape)
        
        def transpose(self, tensor, dims=None):
            if dims is not None:
                return tensor.transpose(dims)
            return tensor.T
        
        def squeeze(self, tensor, dim=None):
            if dim is not None:
                return np.squeeze(tensor, axis=dim)
            return np.squeeze(tensor)
        
        def unsqueeze(self, tensor, dim):
            return np.expand_dims(tensor, axis=dim)
        
        def stack(self, tensors, dim=0):
            return np.stack(tensors, axis=dim)
        
        def cat(self, tensors, dim=0):
            return np.concatenate(tensors, axis=dim)
        
        def is_available(self):
            return True
        
        def get_device_count(self):
            return 1
        
        def get_device_name(self, device):
            return "NumPy CPU"

    # Use custom backend
    custom_backend = CustomBackend()
    tensor = custom_backend.randn((3, 3))
    print(f"Custom backend tensor: {custom_backend.tensor_shape(tensor)}")

API Reference Index
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search` 