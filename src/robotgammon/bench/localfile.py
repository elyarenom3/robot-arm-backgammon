"""Writing a few numbers into configs/local.yaml without touching the rest of it.

PyYAML would read the file and write it back without its comments, and the comments are
half the point of that file. So I change the lines themselves, and then read the result to
make sure it says what I meant and nothing else moved.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml

from ..rig.config import ConfigError


def _edit(text: str, section: str, key: str, value: float) -> str:
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if re.match(rf"{re.escape(section)}\s*:\s*(#.*)?$", ln)), None)
    if start is None:
        if lines and lines[-1].strip():
            lines.append("")
        return "\n".join([*lines, f"{section}:", f"  {key}: {value:g}"]) + "\n"
    end = start + 1
    while end < len(lines) and (not lines[end].strip() or lines[end][0] in " \t#"):
        end += 1
    indent = "  "
    for i in range(start + 1, end):
        m = re.match(r"(\s+)([\w-]+)(\s*:\s*)([^#]*?)(\s*#.*)?$", lines[i])
        if m is None:
            continue
        indent = m.group(1)
        if m.group(2) == key:
            lines[i] = f"{m.group(1)}{key}{m.group(3).rstrip()} {value:g}{m.group(5) or ''}"
            return "\n".join(lines) + "\n"
    lines.insert(start + 1, f"{indent}{key}: {value:g}")
    return "\n".join(lines) + "\n"


def set_numbers(path: str | Path, values: dict[str, float]) -> Path | None:
    """Set {"tool.down": 194.8, ...} in a YAML file, making it if need be. Returns where I
    kept the old one, if there was one."""
    path = Path(path)
    old = path.read_text() if path.exists() else ""
    text = old or "# configs/local.yaml: what I measured on my rig (on top of configs/rig.yaml)\n"
    try:
        want = copy.deepcopy(yaml.safe_load(old)) or {}
        for dotted, v in values.items():
            section, key = dotted.split(".")
            if want.get(section) is not None and not re.search(rf"^{section}\s*:\s*(#.*)?$", text, re.M):
                raise ConfigError(f"{path} has its {section} settings all on one line, and I'd make a mess of it. Put these in "
                                  f"yourself: {_list(values)}")
            text = _edit(text, section, key, v)
            if want.get(section) is None:
                want[section] = {}
            want[section][key] = float(f"{v:g}")
        got = yaml.safe_load(text)
    except (yaml.YAMLError, TypeError, AttributeError) as e:
        raise ConfigError(f"I can't edit {path} safely ({' '.join(str(e).split())}). Put these in yourself: {_list(values)}") from e
    if got != want:
        raise ConfigError(f"I can't edit {path} safely. Put these in yourself: {_list(values)}")
    backup = None
    if old:
        backup = path.with_name(path.name + ".bak")
        backup.write_text(old)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return backup


def _list(values: dict) -> str:
    return ", ".join(f"{k}: {v:g}" for k, v in values.items())
