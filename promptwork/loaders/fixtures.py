"""Packaged fictional examples; these are not tax advice or evaluation data."""
import json
from importlib.resources import files


def load_fixtures() -> list[dict]:
    """Load seven fresh fixture objects, including optional candidates/correct."""
    return json.loads(files('promptwork.loaders').joinpath('fixtures/scenarios.json').read_text(encoding='utf-8'))
