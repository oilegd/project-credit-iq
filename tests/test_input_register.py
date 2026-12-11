"""Build Record: every non-data input of a registered config section has a rule or a source."""

from __future__ import annotations

from typing import Any

import pytest
import yaml

from creditiq.config import find_project_root, load_config

REGISTER_PATH = find_project_root() / "config" / "input_register.yaml"


def _lookup(raw: dict[str, Any], dotted: str) -> Any:
    node: Any = raw
    for part in dotted.split("."):
        node = node[part]
    return node


def _numeric_leaves(node: Any, prefix: str) -> list[str]:
    """Dotted keys of numbers and lists of numbers below ``node``."""
    if isinstance(node, dict):
        return [
            k for name, child in node.items() for k in _numeric_leaves(child, f"{prefix}.{name}")
        ]
    is_number = isinstance(node, int | float) and not isinstance(node, bool)
    is_number_list = isinstance(node, list) and all(isinstance(v, int | float) for v in node)
    return [prefix] if is_number or is_number_list else []


@pytest.fixture(scope="module")
def register() -> dict[str, Any]:
    return yaml.safe_load(REGISTER_PATH.read_text(encoding="utf-8"))


def test_register_entries_are_complete_and_match_config(register):
    raw = load_config().raw
    keys = [entry["key"] for entry in register["inputs"]]
    assert len(keys) == len(set(keys)), "duplicate keys in the input register"
    for entry in register["inputs"]:
        assert entry["basis"] in {"rule", "source"}, entry["key"]
        assert entry["status"] in {"proposed", "confirmed"}, entry["key"]
        assert str(entry.get("reason", "")).strip(), f"{entry['key']} has no reason"
        assert isinstance(entry["stage"], int)
        assert _lookup(raw, entry["key"]) == entry["value"], (
            f"{entry['key']}: config value differs from the registered value"
        )


def test_no_unregistered_number_in_registered_sections(register):
    raw = load_config().raw
    registered = {entry["key"] for entry in register["inputs"]}
    missing = [
        key
        for section in register["sections"]
        for key in _numeric_leaves(_lookup(raw, section), section)
        if key not in registered
    ]
    assert not missing, f"config values without a register entry: {missing}"
