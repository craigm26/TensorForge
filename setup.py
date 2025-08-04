#!/usr/bin/env python3
"""Setup script for TensorForge package."""

import os
import re
from setuptools import setup, find_packages

# Read the README file
def read_readme():
    """Read README.md file."""
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()


# Read version from __init__.py
def get_version():
    """Extract version from __init__.py."""
    init_file = os.path.join("tensorforge", "__init__.py")
    with open(init_file, "r", encoding="utf-8") as f:
        version_match = re.search(r"^__version__ = ['\"]([^'\"]*)['\"]", f.read(), re.M)
        if version_match:
            return version_match.group(1)
    raise RuntimeError("Unable to find version string.")


# Parse requirements
def parse_requirements(filename):
    """Parse requirements file."""
    with open(filename, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip() and not line.startswith("#")]


# Package metadata
PACKAGE_NAME = "tensorforge"
VERSION = get_version()
DESCRIPTION = "Quantum-Inspired Neural Network Compression using Matrix Product Operators"
LONG_DESCRIPTION = read_readme()
AUTHOR = "TensorForge Contributors"
AUTHOR_EMAIL = "contributors@tensorforge.ai"
URL = "https://github.com/tensorforge/tensorforge"
PROJECT_URLS = {
    "Bug Tracker": "https://github.com/tensorforge/tensorforge/issues",
    "Documentation": "https://tensorforge.readthedocs.io/",
    "Source Code": "https://github.com/tensorforge/tensorforge",
    "Discussions": "https://github.com/tensorforge/tensorforge/discussions",
}

# Classifiers
CLASSIFIERS = [
    "Development Status :: 3 - Alpha",
    "Intended Audience :: Developers",
    "Intended Audience :: Science/Research",
    "License :: OSI Approved :: MIT License",
    "Operating System :: OS Independent",
    "Programming Language :: Python :: 3",
    "Programming Language :: Python :: 3.8",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: 3.12",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
    "Topic :: Scientific/Engineering :: Mathematics",
    "Topic :: Software Development :: Libraries :: Python Modules",
    "Framework :: PyTorch",
    "Typing :: Typed",
]

# Keywords
KEYWORDS = [
    "neural-network-compression",
    "matrix-product-operators",
    "tensor-networks",
    "quantum-inspired",
    "model-optimization",
    "transformer-compression",
    "llm-compression",
    "pytorch",
    "machine-learning",
    "deep-learning",
]

# Dependencies
INSTALL_REQUIRES = parse_requirements("requirements.txt")
DEV_REQUIRES = parse_requirements("requirements-dev.txt")

# Package configuration
setup(
    name=PACKAGE_NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    url=URL,
    project_urls=PROJECT_URLS,
    classifiers=CLASSIFIERS,
    keywords=KEYWORDS,
    packages=find_packages(include=["tensorforge", "tensorforge.*"]),
    python_requires=">=3.8",
    install_requires=INSTALL_REQUIRES,
    extras_require={
        "dev": DEV_REQUIRES,
        "all": INSTALL_REQUIRES + DEV_REQUIRES,
        "gpu": ["torch>=2.0.0+cu118"],  # CUDA support
        "tensorflow": ["tensorflow>=2.10.0"],  # TensorFlow backend
        "huggingface": ["transformers>=4.20.0", "datasets>=2.0.0"],  # HF integration
        "visualization": ["matplotlib>=3.5.0", "plotly>=5.0.0"],  # Visualization tools
        "mobile": ["onnx>=1.12.0", "onnxruntime>=1.12.0"],  # Mobile deployment
    },
    entry_points={
        "console_scripts": [
            "tensorforge=tensorforge.cli:main",
            "tf-compress=tensorforge.cli:compress_model",
            "tf-analyze=tensorforge.cli:analyze_model",
        ],
    },
    include_package_data=True,
    package_data={
        "tensorforge": [
            "py.typed",
            "*.pyi",
            "**/*.pyi",
        ],
    },
    zip_safe=False,
    license="MIT",
    platforms=["any"],
) 