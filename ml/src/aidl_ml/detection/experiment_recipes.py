"""Named, versioned recipe profiles for repeatable detector experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _merge(parent: dict, child: dict) -> dict:
    result = dict(parent)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_recipe_registry(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    registry = yaml.safe_load(raw)
    if registry.get("schema_version") != 1 or not isinstance(registry.get("profiles"), dict):
        raise ValueError(f"Invalid recipe registry: {path}")
    return registry, hashlib.sha256(raw).hexdigest()


def resolve_profile(registry: dict, profile_id: str, stack: tuple[str, ...] = ()) -> dict:
    if profile_id in stack:
        raise ValueError(f"Recipe inheritance cycle: {' -> '.join((*stack, profile_id))}")
    try:
        profile = registry["profiles"][profile_id]
    except KeyError as exc:
        raise ValueError(f"Unknown recipe profile: {profile_id}") from exc
    parent_id = profile.get("extends")
    values = resolve_profile(registry, parent_id, (*stack, profile_id)) if parent_id else {}
    return _merge(values, profile.get("values", {}))


def resolve_plan(plan: dict, registry_path: Path) -> tuple[dict, str]:
    """Resolve a named profile and plan overrides into the runner's old base_recipe field."""
    updated = dict(plan)
    profile_id = updated.get("recipe_profile")
    if not profile_id:
        if "base_recipe" not in updated:
            raise ValueError("Experiment plan must define recipe_profile or base_recipe")
        registry_hash = hashlib.sha256(registry_path.read_bytes()).hexdigest()
        resolved = dict(updated["base_recipe"])
        updated["recipe_profile"] = "inline-legacy"
    else:
        registry, registry_hash = load_recipe_registry(registry_path)
        resolved = resolve_profile(registry, profile_id)
        resolved = _merge(resolved, updated.get("recipe_overrides", {}))
    updated["base_recipe"] = resolved
    updated["recipe_catalog_sha256"] = registry_hash
    updated["resolved_recipe_sha256"] = canonical_sha256(
        {"profile": updated["recipe_profile"], "values": resolved}
    )
    return updated, registry_hash
