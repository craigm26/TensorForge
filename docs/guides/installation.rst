Installation Guide
=================

This guide covers how to install TensorForge and its dependencies on different platforms.

Prerequisites
------------

* **Python**: 3.8 or higher
* **PyTorch**: 2.0 or higher
* **Operating System**: Windows, macOS, or Linux

Basic Installation
-----------------

Install TensorForge using pip:

.. code-block:: bash

    pip install tensorforge

This will install TensorForge with the core dependencies. For additional features, see the :ref:`optional-dependencies` section below.

Installation with Optional Dependencies
--------------------------------------

TensorForge supports several optional dependency groups for enhanced functionality:

.. code-block:: bash

    # Install with GPU support (CUDA)
    pip install tensorforge[gpu]

    # Install with HuggingFace integration
    pip install tensorforge[huggingface]

    # Install with TensorFlow backend
    pip install tensorforge[tensorflow]

    # Install with visualization tools
    pip install tensorforge[visualization]

    # Install with mobile deployment tools
    pip install tensorforge[mobile]

    # Install with all optional dependencies
    pip install tensorforge[all]

Development Installation
-----------------------

To install TensorForge for development:

.. code-block:: bash

    # Clone the repository
    git clone https://github.com/tensorforge/tensorforge.git
    cd tensorforge

    # Create a virtual environment (recommended)
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate

    # Install development dependencies
    pip install -r requirements-dev.txt

    # Install TensorForge in development mode
    pip install -e .

    # Run tests to verify installation
    pytest tests/

Platform-Specific Instructions
-----------------------------

Windows
^^^^^^^

.. code-block:: bash

    # Install PyTorch with CUDA support (if available)
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

    # Install TensorForge
    pip install tensorforge

macOS
^^^^^

.. code-block:: bash

    # Install PyTorch with MPS support (Apple Silicon)
    pip install torch torchvision torchaudio

    # Install TensorForge
    pip install tensorforge

    # For Apple Silicon Macs, MPS acceleration is automatically enabled

Linux
^^^^^

.. code-block:: bash

    # Install system dependencies (Ubuntu/Debian)
    sudo apt-get update
    sudo apt-get install python3-dev python3-pip

    # Install PyTorch with CUDA support
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

    # Install TensorForge
    pip install tensorforge

Docker Installation
------------------

Use the official TensorForge Docker image:

.. code-block:: bash

    # Pull the image
    docker pull tensorforge/tensorforge:latest

    # Run a container
    docker run -it --gpus all tensorforge/tensorforge:latest

    # Or build from Dockerfile
    git clone https://github.com/tensorforge/tensorforge.git
    cd tensorforge
    docker build -t tensorforge .
    docker run -it --gpus all tensorforge

Verification
-----------

After installation, verify that TensorForge is working correctly:

.. code-block:: python

    import tensorforge
    print(f"TensorForge version: {tensorforge.__version__}")

    # Test basic functionality
    from tensorforge import TensorForge
    forge = TensorForge()
    print("TensorForge initialized successfully!")

    # Test PyTorch integration
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

Troubleshooting
--------------

Common Installation Issues
^^^^^^^^^^^^^^^^^^^^^^^^^

**PyTorch Installation Fails**
    If PyTorch installation fails, try installing it separately first:

    .. code-block:: bash

        # For CPU only
        pip install torch torchvision torchaudio

        # For CUDA support
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

**CUDA Version Mismatch**
    Ensure your CUDA version is compatible with PyTorch. Check the `PyTorch installation guide <https://pytorch.org/get-started/locally/>`_ for version compatibility.

**Memory Issues**
    If you encounter memory issues during installation, try:

    .. code-block:: bash

        pip install --no-cache-dir tensorforge

**Permission Errors**
    On Linux/macOS, you might need to use:

    .. code-block:: bash

        pip install --user tensorforge

**Virtual Environment Issues**
    Make sure you're using a virtual environment:

    .. code-block:: bash

        python -m venv tensorforge_env
        source tensorforge_env/bin/activate  # Linux/macOS
        # or
        tensorforge_env\Scripts\activate     # Windows

Performance Optimization
-----------------------

For optimal performance, consider the following:

**GPU Acceleration**
    Install CUDA-enabled PyTorch for GPU acceleration:

    .. code-block:: bash

        pip install tensorforge[gpu]

**MKL Optimization**
    On Intel systems, install Intel MKL for better performance:

    .. code-block:: bash

        conda install mkl mkl-include

**Memory Optimization**
    For large models, consider using mixed precision:

    .. code-block:: python

        from tensorforge import TensorForge
        forge = TensorForge(device="cuda")
        # Enable mixed precision for better memory efficiency

Environment Variables
--------------------

You can configure TensorForge behavior using environment variables:

.. code-block:: bash

    # Set default device
    export TENSORFORGE_DEVICE=cuda

    # Set logging level
    export TENSORFORGE_LOG_LEVEL=INFO

    # Set number of threads for CPU operations
    export OMP_NUM_THREADS=8

    # Set memory fraction for GPU
    export CUDA_VISIBLE_DEVICES=0

Next Steps
----------

After successful installation:

1. Read the :doc:`../guides/quickstart` guide
2. Try the :doc:`../examples/basic_compression` example
3. Explore the :doc:`../api/core` API reference
4. Join the `TensorForge community <https://github.com/tensorforge/tensorforge/discussions>`_

For additional help, see the :doc:`../development/faq` or open an issue on GitHub. 