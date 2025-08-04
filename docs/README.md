# 📚 TensorForge Documentation

Welcome to the TensorForge documentation! This directory contains comprehensive documentation for the TensorForge project.

## 📖 Documentation Structure

```
docs/
├── README.md                 # This file
├── conf.py                   # Sphinx configuration
├── index.rst                 # Main documentation index
├── api/                      # API documentation
│   ├── core.rst             # Core module API
│   ├── backends.rst         # Backend integrations
│   ├── transformers.rst     # Transformer compression
│   └── models.rst           # Pre-built models
├── guides/                   # User guides and tutorials
│   ├── installation.rst     # Installation guide
│   ├── quickstart.rst       # Quick start tutorial
│   ├── compression.rst      # Compression guide
│   └── advanced.rst         # Advanced usage
├── examples/                 # Code examples
│   ├── basic_compression.rst
│   ├── transformer_compression.rst
│   └── llm_integration.rst
├── development/              # Development documentation
│   ├── contributing.rst     # Contributing guide
│   ├── architecture.rst     # Architecture overview
│   └── testing.rst          # Testing guide
└── _static/                  # Static assets (CSS, JS, images)
    ├── css/
    ├── js/
    └── images/
```

## 🚀 Building Documentation

### Prerequisites

```bash
# Install documentation dependencies
pip install -r requirements-dev.txt
```

### Build Commands

```bash
# Build HTML documentation
cd docs
make html

# Build PDF documentation (requires LaTeX)
make latexpdf

# Build EPUB documentation
make epub

# Clean build artifacts
make clean

# Serve documentation locally
python -m http.server 8000
```

### Viewing Documentation

After building, you can view the documentation:

- **HTML**: Open `docs/_build/html/index.html` in your browser
- **PDF**: Find the PDF in `docs/_build/latex/`
- **EPUB**: Find the EPUB in `docs/_build/epub/`

## 📝 Writing Documentation

### Documentation Standards

1. **Use reStructuredText (RST)** for all documentation files
2. **Follow Google-style docstrings** in Python code
3. **Include type hints** in all function signatures
4. **Provide working examples** for all major features
5. **Use consistent formatting** and structure

### RST Syntax Examples

```rst
Section Headers
==============

Subsection Headers
-----------------

Code Blocks
~~~~~~~~~~~

.. code-block:: python

    from tensorforge import TensorForge
    
    forge = TensorForge()
    compressed_model = forge.compress(model)

Links
~~~~~

`TensorForge GitHub <https://github.com/tensorforge/tensorforge>`_

Images
~~~~~~

.. image:: _static/images/compression_workflow.png
   :alt: Compression workflow diagram
   :width: 600px

API Documentation
~~~~~~~~~~~~~~~~

.. automodule:: tensorforge.core.mpo_layer
   :members:
   :undoc-members:
   :show-inheritance:
```

### Adding New Documentation

1. **Create the RST file** in the appropriate directory
2. **Add to the index** in `docs/index.rst`
3. **Include examples** and code snippets
4. **Test the build** with `make html`
5. **Update navigation** if needed

## 🎨 Documentation Themes

We use the **Read the Docs** theme for consistent, professional documentation:

```python
# In docs/conf.py
html_theme = 'sphinx_rtd_theme'
html_theme_options = {
    'navigation_depth': 4,
    'collapse_navigation': False,
    'sticky_navigation': True,
    'includehidden': True,
    'titles_only': False
}
```

## 📊 Documentation Metrics

We track documentation quality with:

- **Coverage**: All public APIs documented
- **Examples**: Working code examples for all features
- **Tutorials**: Step-by-step guides for common tasks
- **API Reference**: Complete function and class documentation

## 🔧 Documentation Configuration

### Sphinx Configuration

Key settings in `docs/conf.py`:

```python
# Project information
project = 'TensorForge'
copyright = '2024, TensorForge Contributors'
author = 'TensorForge Contributors'

# Extensions
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx_rtd_theme',
    'myst_parser',
]

# Theme
html_theme = 'sphinx_rtd_theme'

# Intersphinx mapping
intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'torch': ('https://pytorch.org/docs/stable/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
}
```

### AutoDoc Configuration

```python
# AutoDoc settings
autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'special-members': '__init__',
    'undoc-members': True,
    'exclude-members': '__weakref__'
}

# Napoleon settings for Google-style docstrings
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = True
```

## 🌐 Publishing Documentation

### Read the Docs

Documentation is automatically built and published on Read the Docs:

1. **Connect repository** to Read the Docs
2. **Configure build settings** in `.readthedocs.yml`
3. **Enable automatic builds** on commits
4. **Set up version management** for releases

### GitHub Pages

Alternative hosting on GitHub Pages:

```bash
# Build documentation
cd docs && make html

# Copy to docs directory for GitHub Pages
cp -r _build/html/* ../docs/

# Commit and push
git add docs/
git commit -m "Update documentation"
git push
```

## 🤝 Contributing to Documentation

### Guidelines

1. **Write clear, concise explanations**
2. **Include practical examples**
3. **Use consistent terminology**
4. **Test all code examples**
5. **Update related documentation**

### Review Process

1. **Create documentation branch**
2. **Write and test documentation**
3. **Build locally** to check formatting
4. **Submit pull request**
5. **Review and merge**

## 📞 Getting Help

- **Documentation Issues**: Create GitHub issue with `docs:` label
- **Build Problems**: Check Sphinx and theme compatibility
- **Content Questions**: Ask in GitHub Discussions
- **Style Guide**: Follow this README and existing examples

---

**Happy documenting! 📚✨** 