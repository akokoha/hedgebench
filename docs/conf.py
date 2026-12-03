"""Sphinx configuration for HedgeBench."""

project = "HedgeBench"
author = "HedgeBench contributors"
extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon", "sphinx.ext.doctest"]
napoleon_numpy_docstring = True
napoleon_google_docstring = False
exclude_patterns = ["_build"]
