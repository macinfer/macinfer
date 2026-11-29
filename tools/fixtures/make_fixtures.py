"""Writes golden tensors and tokens from the Python reference models.

The C++ tests read these files and compare the engine output with them.
Design doc: Correctness and testing.

The reference models need the "fixtures" dependency group (torch and transformers):

    uv sync --group fixtures
    uv run tools/fixtures/make_fixtures.py
"""
