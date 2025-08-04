# Documentation Deployment Guide

This guide covers how to deploy TensorForge documentation to Read the Docs and GitHub Pages.

## Overview

TensorForge documentation is automatically built and deployed using:
- **Read the Docs**: Primary documentation hosting
- **GitHub Pages**: Alternative hosting option
- **GitHub Actions**: Automated build and deployment

## Read the Docs Deployment

### Prerequisites

1. **GitHub Repository**: Ensure your repository is public or you have a Read the Docs Pro account
2. **Read the Docs Account**: Sign up at [readthedocs.org](https://readthedocs.org)
3. **Connected GitHub Account**: Link your GitHub account to Read the Docs

### Setup Steps

1. **Import Project**:
   - Go to [readthedocs.org](https://readthedocs.org)
   - Click "Import a Project"
   - Select your GitHub repository (`tensorforge/tensorforge`)
   - Click "Next"

2. **Configure Project**:
   - **Project Name**: `tensorforge` (or your preferred name)
   - **Repository**: `https://github.com/tensorforge/tensorforge`
   - **Default Branch**: `main`
   - **Documentation Type**: Sphinx HTML
   - **Python Configuration File**: `.readthedocs.yml`

3. **Advanced Settings** (Optional):
   - **Install Project**: Check this to install the package
   - **Use system packages**: Uncheck (we want to use our requirements)
   - **Requirements file**: `requirements-dev.txt`

4. **Build Configuration**:
   The `.readthedocs.yml` file configures the build:
   ```yaml
   version: 2
   
   build:
     os: ubuntu-22.04
     tools:
       python: "3.9"
   
   python:
     install:
       - method: pip
         path: .
         extra_requirements:
           - docs
   
   sphinx:
     configuration: docs/conf.py
     fail_on_warning: true
   
   formats:
     - pdf
     - epub
   ```

### Automatic Deployment

Once configured, Read the Docs will automatically:
- Build documentation on every push to `main` branch
- Build documentation for pull requests
- Build documentation for tags (releases)
- Provide versioned documentation

### Manual Build

To trigger a manual build:
1. Go to your project on Read the Docs
2. Click "Build Version"
3. Select the branch/version to build
4. Click "Build"

### Custom Domain (Optional)

To use a custom domain (e.g., `docs.tensorforge.ai`):
1. Go to project settings
2. Under "Custom Domains", add your domain
3. Configure DNS to point to Read the Docs
4. Add CNAME record: `your-project.readthedocs.io`

## GitHub Pages Deployment

### Automatic Deployment

The GitHub Actions workflow automatically deploys to GitHub Pages:

1. **Enable GitHub Pages**:
   - Go to repository settings
   - Navigate to "Pages"
   - Source: "GitHub Actions"

2. **Workflow Configuration**:
   The `.github/workflows/docs.yml` file handles deployment:
   ```yaml
   deploy-gh-pages:
     needs: build-docs
     runs-on: ubuntu-latest
     if: github.ref == 'refs/heads/main'
     
     steps:
     # ... build steps ...
     - name: Deploy to GitHub Pages
       uses: peaceiris/actions-gh-pages@v3
       with:
         github_token: ${{ secrets.GITHUB_TOKEN }}
         publish_dir: ./docs/_build/html
         force_orphan: true
   ```

### Manual Deployment

To deploy manually:
```bash
# Build documentation
cd docs
make html

# Deploy to GitHub Pages (if using gh-pages branch)
git checkout gh-pages
git rm -rf .
cp -r _build/html/* .
git add .
git commit -m "Update documentation"
git push origin gh-pages
```

## Local Development

### Building Locally

```bash
# Install dependencies
pip install -r requirements-dev.txt
pip install -e .

# Build HTML documentation
cd docs
make html

# Serve locally
make serve
# Or use the build script
python ../build_docs.py html --serve
```

### Using the Build Script

The `build_docs.py` script provides convenient commands:

```bash
# Build HTML documentation
python build_docs.py html

# Build with parallel processing
python build_docs.py html --fast

# Build and serve locally
python build_docs.py html --serve

# Build all formats
python build_docs.py all

# Check links
python build_docs.py check

# Check spelling
python build_docs.py spelling

# Clean build directory
python build_docs.py clean
```

## Troubleshooting

### Common Issues

1. **Import Errors**:
   - Ensure all dependencies are installed
   - Check that the package is installed in editable mode: `pip install -e .`

2. **Build Failures**:
   - Check the build logs on Read the Docs
   - Verify all required packages are in `requirements-dev.txt`
   - Ensure `docs/conf.py` is properly configured

3. **Missing Documentation**:
   - Check that all modules are properly imported in `tensorforge/__init__.py`
   - Verify autodoc directives in RST files
   - Ensure docstrings follow Google style

4. **Styling Issues**:
   - Check that `docs/_static/css/custom.css` is properly linked
   - Verify theme configuration in `docs/conf.py`

### Debugging

1. **Local Build Debugging**:
   ```bash
   cd docs
   sphinx-build -W -b html . _build/html
   ```

2. **Read the Docs Debugging**:
   - Check build logs in the Read the Docs dashboard
   - Use the "Build Version" feature to test changes
   - Check the "Build Output" for detailed error messages

3. **GitHub Actions Debugging**:
   - Check Actions tab in GitHub repository
   - Review workflow logs for specific job failures
   - Test locally with the same Python version

## Best Practices

### Documentation Structure

1. **Organize by Audience**:
   - Installation guides for beginners
   - API reference for developers
   - Advanced guides for power users

2. **Keep Examples Updated**:
   - Test all code examples
   - Update examples when API changes
   - Include complete, runnable examples

3. **Version Documentation**:
   - Tag releases with version numbers
   - Maintain documentation for multiple versions
   - Clearly indicate version compatibility

### Maintenance

1. **Regular Updates**:
   - Update documentation with each release
   - Review and update examples regularly
   - Keep dependencies up to date

2. **Quality Assurance**:
   - Run link checks regularly
   - Test all code examples
   - Validate documentation builds

3. **User Feedback**:
   - Monitor documentation analytics
   - Collect user feedback
   - Address common questions in documentation

## Advanced Configuration

### Custom Themes

To use a custom theme:
1. Create theme files in `docs/_themes/`
2. Update `docs/conf.py`:
   ```python
   html_theme = 'custom_theme'
   html_theme_path = ['_themes']
   ```

### Internationalization

To support multiple languages:
1. Configure language settings in `docs/conf.py`
2. Create translation files
3. Set up language-specific builds

### Search Configuration

To customize search:
1. Configure search settings in `docs/conf.py`
2. Add search index configuration
3. Test search functionality

## Monitoring and Analytics

### Read the Docs Analytics

- Page views and downloads
- Search queries
- Popular pages
- User behavior patterns

### GitHub Pages Analytics

- Page views and traffic sources
- User engagement metrics
- Performance monitoring

## Security Considerations

1. **Dependencies**: Keep documentation dependencies updated
2. **Access Control**: Configure appropriate access for documentation
3. **Content Review**: Review all documentation changes
4. **Backup**: Maintain backups of documentation source

## Support

For documentation issues:
1. Check the troubleshooting section
2. Review build logs
3. Test locally
4. Open an issue on GitHub
5. Contact the maintainers

---

This deployment guide ensures that TensorForge documentation is properly hosted, maintained, and accessible to users worldwide. 