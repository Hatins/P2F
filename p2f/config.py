"""YAML configs with single-parent ``_base_`` inheritance and dotlist overrides."""

from pathlib import Path

from omegaconf import OmegaConf


def load_config(path, overrides=None):
    """Load ``path``; a ``_base_`` key names a parent YAML relative to the file."""

    def read(current, seen):
        current = Path(current).expanduser().resolve()
        if current in seen:
            raise ValueError(f"Cyclic config inheritance: {current}")
        raw = OmegaConf.load(current)
        parent = raw.pop("_base_", None)
        if parent is None:
            return raw
        return OmegaConf.merge(read(current.parent / parent, seen | {current}), raw)

    raw = read(path, frozenset())
    if overrides:
        bad = [item for item in overrides if "=" not in item]
        if bad:
            raise ValueError(f"Overrides must look like section.key=value: {bad}")
        raw = OmegaConf.merge(raw, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_container(raw, resolve=True, throw_on_missing=True)


def save_config(cfg, path):
    """Write the resolved config, so that a result can be traced to its settings."""
    OmegaConf.save(OmegaConf.create(cfg), path)
