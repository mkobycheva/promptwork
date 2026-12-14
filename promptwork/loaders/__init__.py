"""Validated, reproducible dialogue sources; optional data dependencies are lazy."""
from .reader import read_jsonl
from .fixtures import load_fixtures

__all__ = ['read_jsonl', 'load_fixtures']
