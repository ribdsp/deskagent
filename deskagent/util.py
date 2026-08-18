"""Small pure helpers shared across deskagent.

Everything here is side-effect free and returns new objects rather than
mutating its arguments, which keeps configuration layering easy to reason
about and easy to test.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = ["deep_merge", "expand_env", "flatten_keys", "set_in"]

# ${NAME} or ${NAME:-fallback}
_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``override`` onto ``base`` recursively, returning a new dict.

    Nested mappings are merged key by key. Any other value, including lists,
    replaces the value below it -- a profile that sets ``wake.phrases`` should
    replace the defaults, not append to them.
    """
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = value
    return merged


def expand_env(value: Any, env: Mapping[str, str] | None = None) -> Any:
    """Expand ``${VAR}`` / ``${VAR:-default}`` references inside strings.

    Walks dicts and lists. An unset variable with no default expands to an
    empty string, mirroring shell behaviour, so a missing optional override
    does not leave a literal ``${...}`` in a URL.
    """
    environ = os.environ if env is None else env

    if isinstance(value, str):
        return _ENV_REF.sub(lambda m: environ.get(m.group(1), m.group(2) or ""), value)
    if isinstance(value, Mapping):
        return {k: expand_env(v, environ) for k, v in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [expand_env(v, environ) for v in value]
    return value


def flatten_keys(data: Mapping[str, Any], prefix: str = "", sep: str = "__") -> dict[str, Any]:
    """Flatten nested mappings into ``a__b__c`` keys (upper-cased leaves aside)."""
    flat: dict[str, Any] = {}
    for key, value in data.items():
        path = f"{prefix}{sep}{key}" if prefix else key
        if isinstance(value, Mapping):
            flat.update(flatten_keys(value, path, sep))
        else:
            flat[path] = value
    return flat


def set_in(data: Mapping[str, Any], path: Sequence[str], value: Any) -> dict[str, Any]:
    """Return a copy of ``data`` with ``path`` set to ``value``."""
    if not path:
        raise ValueError("path must not be empty")

    head, *rest = path
    result = dict(data)
    if not rest:
        result[head] = value
        return result

    child = result.get(head)
    child_map: Mapping[str, Any] = child if isinstance(child, Mapping) else {}
    result[head] = set_in(child_map, rest, value)
    return result
