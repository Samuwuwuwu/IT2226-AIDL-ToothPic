"""Explicit finding vocabulary and prompt construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aidl_ml.annotation.schemas import FINDING_CLASSES


def read_yaml(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Install annotation dependencies with pip install -e 'ml[annotation]'.") from exc
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")  # noqa: TRY004
    return value


def phrase_key(phrase: str) -> str:
    return " ".join(phrase.lower().strip().rstrip(".").split())


@dataclass
class Labels:
    names: list[str]
    prompts: dict[str, list[str]]
    aliases: dict[str, str]

    @classmethod
    def load(cls, path: Path) -> Labels:
        entries = read_yaml(path)["findings"]
        names: list[str] = []
        prompts: dict[str, list[str]] = {}
        aliases: dict[str, str] = {}
        for entry in entries:
            name = entry["name"]
            if name not in FINDING_CLASSES or name in names:
                raise ValueError(f"Invalid or duplicate finding class: {name}")
            names.append(name)
            prompts[name] = list(entry["prompts"])
            if not prompts[name] or not all(isinstance(p, str) and p.strip() for p in prompts[name]):
                raise ValueError(f"Empty prompts for {name}")
            for alias in [name, *prompts[name], *entry.get("aliases", [])]:
                key = phrase_key(alias)
                if key in aliases and aliases[key] != name:
                    raise ValueError(f"Ambiguous phrase: {alias}")
                aliases[key] = name
        if set(names) != set(FINDING_CLASSES):
            raise ValueError("Labels must define every supported finding class")
        return cls(names, prompts, aliases)

    def resolve(self, phrase: str) -> str | None:
        return self.aliases.get(phrase_key(phrase))

    def queries(self, mode: str, label: str | None, style: str) -> list[str]:
        if style not in {"combined", "per-class"}:
            raise ValueError(f"Unknown prompt style: {style}")
        if mode == "class-guided":
            if label not in self.prompts:
                return []
            groups = [self.prompts[label]]
        elif mode == "open":
            groups = [self.prompts[name] for name in self.names]
        else:
            raise ValueError(f"Unknown annotation mode: {mode}")
        if style == "combined":
            groups = [[term for group in groups for term in group]]
        return [" . ".join(phrase_key(term) for term in group) + " ." for group in groups]
