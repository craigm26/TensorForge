# 🤝 Contributing to TensorForge

Thank you for your interest in contributing to TensorForge! This document provides guidelines and information for contributors.

## 🚀 Quick Start

1. **Fork** the repository
2. **Clone** your fork locally
3. **Create** a feature branch
4. **Make** your changes
5. **Test** your changes
6. **Submit** a pull request

## 📋 Development Setup

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- Git

### Local Development Environment

```bash
# Clone your fork
git clone https://github.com/YOUR_USERNAME/TensorForge.git
cd TensorForge

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements-dev.txt

# Install TensorForge in development mode
pip install -e .

# Run tests
pytest tests/
```

## 🏗️ Project Structure

```
tensorforge/
├── core/                   # Core MPO implementation
├── backends/              # Framework integrations
├── transformers/          # Transformer-specific compression
├── models/               # Pre-built compressed models
├── optimization/         # Optimization algorithms
├── examples/             # Usage examples
├── tests/                # Test suite
├── docs/                 # Documentation
└── scripts/              # Utility scripts
```

## 📝 Code Style Guidelines

### Python Style
- Follow [PEP 8](https://www.python.org/dev/peps/pep-0008/) style guide
- Use type hints for all function parameters and return values
- Maximum line length: 88 characters (Black formatter)
- Use f-strings for string formatting

### Example Code Style

```python
from typing import List, Optional, Tuple
import torch
import torch.nn as nn


class MPOLayer(nn.Module):
    """Matrix Product Operator layer for neural network compression.
    
    This layer implements MPO decomposition for efficient tensor operations
    while maintaining model performance.
    """
    
    def __init__(
        self,
        input_dims: List[int],
        output_dims: List[int],
        bond_dim: int = 100,
        mode: str = "auto",
        device: str = "cpu",
    ) -> None:
        """Initialize MPO layer.
        
        Args:
            input_dims: List of input tensor dimensions
            output_dims: List of output tensor dimensions  
            bond_dim: Controls compression ratio (lower = more compression)
            mode: 'compress' (compress existing layer) or 'native' (train from scratch)
            device: Device to place tensors on
        """
        super().__init__()
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.bond_dim = bond_dim
        self.mode = mode
        self.device = device
        
        self._initialize_parameters()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through MPO layer.
        
        Args:
            x: Input tensor
            
        Returns:
            Compressed output tensor
        """
        return self._contract_mpo(x)
```

### Documentation Style
- Use Google-style docstrings
- Include type hints in docstrings
- Provide clear examples for complex functions
- Document all public APIs

## 🧪 Testing Guidelines

### Test Structure
- Unit tests for all core functionality
- Integration tests for end-to-end workflows
- Performance benchmarks for compression algorithms
- Example-based tests for user-facing APIs

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=tensorforge

# Run specific test file
pytest tests/test_mpo_layer.py

# Run performance benchmarks
pytest tests/benchmarks/ -m "benchmark"
```

### Writing Tests

```python
import pytest
import torch
from tensorforge.core.mpo_layer import MPOLayer


class TestMPOLayer:
    """Test suite for MPO layer functionality."""
    
    def test_mpo_layer_initialization(self):
        """Test MPO layer initialization with valid parameters."""
        input_dims = [64, 64]
        output_dims = [128, 128]
        layer = MPOLayer(input_dims, output_dims, bond_dim=50)
        
        assert layer.bond_dim == 50
        assert layer.input_dims == input_dims
        assert layer.output_dims == output_dims
    
    def test_mpo_forward_pass(self):
        """Test forward pass through MPO layer."""
        layer = MPOLayer([32, 32], [64, 64], bond_dim=16)
        x = torch.randn(2, 32, 32)
        
        output = layer(x)
        
        assert output.shape == (2, 64, 64)
        assert not torch.isnan(output).any()
    
    @pytest.mark.benchmark
    def test_mpo_compression_performance(self):
        """Benchmark MPO compression performance."""
        # Performance test implementation
        pass
```

## 🔄 Git Workflow

### Branch Naming
- Feature branches: `feature/description`
- Bug fixes: `fix/description`
- Documentation: `docs/description`
- Performance: `perf/description`

### Commit Messages
Follow [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add MPO attention layer compression
fix: resolve tensor contraction memory leak
docs: update installation instructions
perf: optimize MPO decomposition algorithm
test: add comprehensive test suite for compression
```

### Pull Request Process

1. **Create** a descriptive PR title
2. **Fill out** the PR template completely
3. **Link** related issues
4. **Ensure** all tests pass
5. **Update** documentation if needed
6. **Request** review from maintainers

## 🎯 Contribution Areas

### High Priority
- Core MPO implementation
- PyTorch backend integration
- Transformer compression
- Performance optimizations
- Comprehensive test coverage

### Medium Priority
- TensorFlow backend
- GUI compression studio
- Mobile deployment tools
- Cloud integration
- Documentation improvements

### Low Priority
- Additional model architectures
- Visualization tools
- Advanced optimization algorithms
- Community examples

## 🐛 Bug Reports

When reporting bugs, please include:

1. **Environment details**: OS, Python version, PyTorch version
2. **Reproduction steps**: Clear, minimal example
3. **Expected vs actual behavior**
4. **Error messages and stack traces**
5. **Minimal code example** (if applicable)

## 💡 Feature Requests

For feature requests, please:

1. **Describe** the problem you're solving
2. **Explain** why this feature is needed
3. **Provide** use case examples
4. **Consider** implementation complexity
5. **Check** if similar features exist

## 📚 Documentation Contributions

We welcome documentation improvements:

- **Tutorials**: Step-by-step guides for common tasks
- **API documentation**: Clear explanations of functions and classes
- **Examples**: Practical code examples
- **Performance guides**: Optimization tips and best practices

## 🏆 Recognition

Contributors will be recognized in:

- **README.md** contributors section
- **Release notes** for significant contributions
- **Project documentation** for major features
- **Community acknowledgments**

## 📞 Getting Help

- **GitHub Issues**: For bugs and feature requests
- **Discussions**: For questions and community support
- **Discord**: For real-time chat and collaboration
- **Email**: For private or sensitive matters

## 📄 License

By contributing to TensorForge, you agree that your contributions will be licensed under the MIT License.

---

**Thank you for contributing to TensorForge! Together, we're forging the future of efficient AI. 🚀** 