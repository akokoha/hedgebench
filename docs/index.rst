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

API
---

.. toctree::
   :maxdepth: 2
   :glob:

   api/*

Pending integration
-------------------

The metrics and shared types are implemented. Models/data (A), engine/examples
(B) and strategies/experiments (C) are still pending. Their API pages will appear
in the tree above once added. Add ``tutorial.rst`` (B) and ``experiments.rst`` (C)
to this homepage's navigation when available.

The README lists the agreed example and experiment commands. CI checks tests
and documentation, and saves the HTML as the ``hedgebench-docs-html`` artifact
for 30 days. A remote CI run has not yet been performed.
