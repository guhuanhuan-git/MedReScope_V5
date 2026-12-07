from __future__ import annotations

from medrescope.config import Config


def make_cfg(base: Config, **overrides) -> Config:
    """Copy of a Config with dotted-key overrides."""
    raw = base.as_dict()
    for dotted, value in overrides.items():
        node = raw
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = value
    return Config(raw, base.source)
