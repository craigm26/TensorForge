#!/usr/bin/env python3
"""
Build script for TensorForge documentation.

This script automates the process of building Sphinx documentation
with various options for development and deployment.
"""

import os
import sys
import subprocess
import argparse
import shutil
from pathlib import Path


def run_command(cmd, cwd=None, check=True):
    """Run a shell command and return the result."""
    print(f"Running: {' '.join(cmd)}")
    if cwd:
        print(f"Working directory: {cwd}")
    
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            check=check,
            capture_output=True,
            text=True
        )
        if result.stdout:
            print(result.stdout)
        return result
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
        if e.stderr:
            print(f"Stderr: {e.stderr}")
        if check:
            sys.exit(1)
        return e


def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = [
        'sphinx',
        'sphinx_rtd_theme',
        'myst_parser',
        'sphinx.ext.napoleon'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package.replace('.', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"Missing required packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements-dev.txt")
        return False
    
    return True


def clean_build():
    """Clean the build directory."""
    docs_dir = Path("docs")
    build_dir = docs_dir / "_build"
    
    if build_dir.exists():
        print(f"Cleaning build directory: {build_dir}")
        shutil.rmtree(build_dir)
    else:
        print("No build directory to clean")


def build_html(clean=False, fast=False, serve=False):
    """Build HTML documentation."""
    if clean:
        clean_build()
    
    docs_dir = Path("docs")
    cmd = ["make", "html"]
    
    if fast:
        cmd = ["make", "html-fast"]
    
    result = run_command(cmd, cwd=docs_dir)
    
    if result.returncode == 0:
        print("✅ HTML documentation built successfully!")
        
        if serve:
            print("Starting local server at http://localhost:8000")
            run_command(["make", "serve"], cwd=docs_dir, check=False)
    else:
        print("❌ Failed to build HTML documentation")
        return False
    
    return True


def build_pdf():
    """Build PDF documentation."""
    docs_dir = Path("docs")
    cmd = ["make", "latexpdf"]
    
    result = run_command(cmd, cwd=docs_dir)
    
    if result.returncode == 0:
        print("✅ PDF documentation built successfully!")
        pdf_path = docs_dir / "_build" / "latex" / "TensorForge.pdf"
        if pdf_path.exists():
            print(f"PDF available at: {pdf_path}")
    else:
        print("❌ Failed to build PDF documentation")
        return False
    
    return True


def build_epub():
    """Build EPUB documentation."""
    docs_dir = Path("docs")
    cmd = ["make", "epub"]
    
    result = run_command(cmd, cwd=docs_dir)
    
    if result.returncode == 0:
        print("✅ EPUB documentation built successfully!")
        epub_path = docs_dir / "_build" / "epub" / "TensorForge.epub"
        if epub_path.exists():
            print(f"EPUB available at: {epub_path}")
    else:
        print("❌ Failed to build EPUB documentation")
        return False
    
    return True


def check_links():
    """Check external links."""
    docs_dir = Path("docs")
    cmd = ["make", "linkcheck"]
    
    result = run_command(cmd, cwd=docs_dir)
    
    if result.returncode == 0:
        print("✅ Link check completed successfully!")
    else:
        print("❌ Link check found issues")
        return False
    
    return True


def check_spelling():
    """Check spelling in documentation."""
    docs_dir = Path("docs")
    cmd = ["make", "spelling"]
    
    result = run_command(cmd, cwd=docs_dir)
    
    if result.returncode == 0:
        print("✅ Spelling check completed successfully!")
    else:
        print("❌ Spelling check found issues")
        return False
    
    return True


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Build TensorForge documentation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python build_docs.py html              # Build HTML documentation
  python build_docs.py html --fast       # Build HTML with parallel processing
  python build_docs.py html --serve      # Build and serve locally
  python build_docs.py pdf               # Build PDF documentation
  python build_docs.py epub              # Build EPUB documentation
  python build_docs.py check             # Check external links
  python build_docs.py spelling          # Check spelling
  python build_docs.py all               # Build all formats
        """
    )
    
    parser.add_argument(
        'format',
        choices=['html', 'pdf', 'epub', 'check', 'spelling', 'all', 'clean'],
        help='Documentation format to build'
    )
    
    parser.add_argument(
        '--clean',
        action='store_true',
        help='Clean build directory before building'
    )
    
    parser.add_argument(
        '--fast',
        action='store_true',
        help='Use parallel processing for faster builds'
    )
    
    parser.add_argument(
        '--serve',
        action='store_true',
        help='Serve documentation locally after building'
    )
    
    parser.add_argument(
        '--no-deps',
        action='store_true',
        help='Skip dependency checking'
    )
    
    args = parser.parse_args()
    
    # Check dependencies
    if not args.no_deps and not check_dependencies():
        sys.exit(1)
    
    # Handle different build formats
    if args.format == 'clean':
        clean_build()
        print("✅ Build directory cleaned")
    
    elif args.format == 'html':
        success = build_html(clean=args.clean, fast=args.fast, serve=args.serve)
        if not success:
            sys.exit(1)
    
    elif args.format == 'pdf':
        success = build_pdf()
        if not success:
            sys.exit(1)
    
    elif args.format == 'epub':
        success = build_epub()
        if not success:
            sys.exit(1)
    
    elif args.format == 'check':
        success = check_links()
        if not success:
            sys.exit(1)
    
    elif args.format == 'spelling':
        success = check_spelling()
        if not success:
            sys.exit(1)
    
    elif args.format == 'all':
        print("Building all documentation formats...")
        
        # Build HTML
        if not build_html(clean=args.clean, fast=args.fast):
            sys.exit(1)
        
        # Build PDF
        if not build_pdf():
            print("Warning: PDF build failed, continuing...")
        
        # Build EPUB
        if not build_epub():
            print("Warning: EPUB build failed, continuing...")
        
        print("✅ All documentation formats built successfully!")
    
    print("\n🎉 Documentation build completed!")


if __name__ == "__main__":
    main() 