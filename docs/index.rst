HedgeBench
==========

A course project on discrete hedging of one short European call. We compare
terminal hedging error and transaction costs across rebalancing strategies.

Getting started
---------------

Use Python 3.11 or later. From the repository root::

   uv sync --locked --extra dev --extra docs
   uv run pytest
   uv run sphinx-build -W -b html docs docs/_build/html

Open ``docs/_build/html/index.html``. Tests use local data and do not download
market prices. The README records the latest local verification results.

Guides
------

.. toctree::
   :maxdepth: 2

   tutorial
   experiments

API
---

.. toctree::
   :maxdepth: 2
   :glob:

   api/*

The README lists the example and experiment commands. CI runs the tests and
both examples, builds the documentation with warnings as errors, and saves the
HTML as the ``hedgebench-docs-html`` artifact for 30 days. Pushes to ``main``
also publish these pages to https://akokoha.github.io/hedgebench/.
