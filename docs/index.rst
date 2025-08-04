TensorForge Documentation
========================

**Quantum-Inspired Neural Network Compression using Matrix Product Operators**

TensorForge is a cutting-edge neural network compression toolkit that leverages Matrix Product Operators (MPO) to achieve unprecedented model efficiency while maintaining performance. Inspired by quantum computing principles, TensorForge can reduce model parameters by 70-95% with minimal accuracy loss.

.. image:: _static/images/tensorforge-logo.png
   :alt: TensorForge Logo
   :width: 300px
   :align: center

Quick Start
----------

.. code-block:: python

    from tensorforge import TensorForge
    import torch.nn as nn

    # Create a simple model
    model = nn.Sequential(
        nn.Linear(784, 512),
        nn.ReLU(),
        nn.Linear(512, 10)
    )

    # Compress the model
    forge = TensorForge()
    compressed_model = forge.compress(
        model,
        target_compression=0.3,  # 70% parameter reduction
        accuracy_threshold=0.98
    )

    print(f"Original parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Compressed parameters: {sum(p.numel() for p in compressed_model.parameters()):,}")

Key Features
-----------

* **Massive Compression**: 70-95% parameter reduction
* **Performance Boost**: 25% faster inference, 50% faster training
* **Accuracy Preservation**: <2% accuracy loss
* **Easy Integration**: Seamless HuggingFace and PyTorch integration
* **Production Ready**: Mobile and edge deployment support

Installation
-----------

.. code-block:: bash

    # Install TensorForge
    pip install tensorforge

    # Install with optional dependencies
    pip install tensorforge[all]

    # Install for development
    git clone https://github.com/tensorforge/tensorforge.git
    cd tensorforge
    pip install -e .

.. toctree::
   :maxdepth: 2
   :caption: Getting Started

   guides/installation
   guides/quickstart
   guides/compression
   guides/advanced

.. toctree::
   :maxdepth: 2
   :caption: API Reference

   api/core
   api/backends
   api/transformers
   api/models

.. toctree::
   :maxdepth: 2
   :caption: Examples

   examples/basic_compression
   examples/transformer_compression
   examples/llm_integration

.. toctree::
   :maxdepth: 2
   :caption: Development

   development/contributing
   development/architecture
   development/testing

.. toctree::
   :maxdepth: 2
   :caption: Additional Information

   development/changelog
   development/roadmap
   development/faq

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`

.. raw:: html

    <div class="admonition note">
        <p class="admonition-title">Note</p>
        <p>TensorForge is currently in active development. The API may change between versions. Please check the <a href="development/changelog.html">changelog</a> for updates.</p>
    </div>

.. raw:: html

    <div class="admonition tip">
        <p class="admonition-title">Tip</p>
        <p>For the best experience, we recommend using TensorForge with PyTorch 2.0+ and Python 3.8+.</p>
    </div> 