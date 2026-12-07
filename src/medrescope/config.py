"""Typed access to configs/base.yaml.

Rules enforced here:
  * no absolute paths anywhere in the code base -- paths are resolved relative
    to the repository root, and only the repository root itself may come from
    the environment (MEDRESCOPE_DATA_ROOT).
  * every tunable is read from the config, never from a literal at the call site.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "base.yaml"

_ENV_PATTERN = "${"


class Config:
    """Read-only, dict-backed configuration with dotted access."""

    def __init__(self, raw: Mapping[str, Any], source: Path):
        self._raw = _expand(dict(raw))
        self.source = Path(source)

    # -- construction -----------------------------------------------------
    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Config":
        path = Path(path) if path is not None else DEFAULT_CONFIG
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        return cls(dict(raw), path)

    # -- access -----------------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._raw
        for part in dotted.split("."):
            if not isinstance(node, Mapping) or part not in node:
                if default is not None:
                    return default
                raise KeyError(f"missing config key: {dotted}")
            node = node[part]
        return node

    def __getitem__(self, dotted: str) -> Any:
        return self.get(dotted)

    def path(self, key: str) -> Path:
        """Resolve a configured path relative to the repo root."""
        p = Path(str(self.get(key)))
        return p if p.is_absolute() else (REPO_ROOT / p)

    def as_dict(self) -> Dict[str, Any]:
        return copy.deepcopy(self._raw)

    def require(self, dotted_keys: list[str]) -> None:
        """Fail loudly when a placeholder (null) is still in use."""
        bad = [k for k in dotted_keys if self.get(k) is None]
        if bad:
            raise ValueError(
                "unset config values (fill before freezing the analysis plan): "
                + ", ".join(bad)
            )


def _expand(node: Any, table: Mapping[str, Any] | None = None) -> Any:
    """Resolve ``${VAR:default}`` and ``${dotted.config.key}`` references.

    A token is looked up in the environment first, then in the config tree, and
    finally falls back to the default. Nested references (``paths.raw`` referring
    to ``paths.data_root``, which itself refers to an environment variable) are
    expanded recursively; cycles raise instead of looping.
    """
    if table is None:
        table = node if isinstance(node, Mapping) else {}
    if isinstance(node, dict):
        return {k: _expand(v, table) for k, v in node.items()}
    if isinstance(node, list):
        return [_expand(v, table) for v in node]
    if isinstance(node, str) and _ENV_PATTERN in node:
        return _substitute(node, table)
    return node


def _lookup(table: Mapping[str, Any], dotted: str, default: str) -> Any:
    node: Any = table
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def _substitute(value: str, table: Mapping[str, Any], depth: int = 0) -> str:
    if depth > 8:
        raise ValueError(f"cyclic or too deeply nested config reference: {value!r}")
    out = value
    for _ in range(8):
        if _ENV_PATTERN not in out:
            return out
        start = out.index(_ENV_PATTERN)
        end = out.index("}", start)
        token = out[start + 2 : end]
        name, _, default = token.partition(":")
        if name in os.environ:
            repl = os.environ[name]
        else:
            repl = _lookup(table, name, default)
        if isinstance(repl, str) and _ENV_PATTERN in repl:
            repl = _substitute(repl, table, depth + 1)
        out = out[:start] + str(repl) + out[end + 1 :]
    raise ValueError(f"unresolved config reference: {value!r}")
