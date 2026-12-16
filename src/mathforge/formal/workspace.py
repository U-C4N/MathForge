"""The Lean workspace: where Lean sources are compiled, the files that pin Lean and Mathlib, and their installation.

A workspace is a Lake project whose only purpose is to make Mathlib importable. Three files pin it: lean-toolchain
names the Lean release, lakefile.toml requires Mathlib at a tag, and lake-manifest.json fixes every package at a
commit. The template/ directory of this package holds byte-for-byte copies of the workspace in which the compiler
records of the tests were made, so a workspace installed from it resolves to the same Lean and the same Mathlib.

install_workspace writes those three files and downloads nothing; fetching Mathlib and its prebuilt cache
(`lake exe cache get` in the workspace) is a separate, explicit step. pinned_versions reads the pins from the template
itself, so they never drift from the files that are installed.

A checkout may turn the template's LF line ends into CRLF; the template is always read with the LF line ends that
Lake wrote, so the installed files and the comparison with an existing workspace do not depend on the checkout.
"""

from __future__ import annotations

from importlib import resources
import json
import os
from pathlib import Path
from typing import Any
import tomllib

WORKSPACE_ENV = "MATHFORGE_LEAN_WORKSPACE"
TEMPLATE_FILES = ("lakefile.toml", "lean-toolchain", "lake-manifest.json")
_TEMPLATE = resources.files("mathforge.formal") / "template"
_WINDOWS = os.name == "nt"


def _variable_path(name: str) -> Path | None:
    """The path an environment variable names; None when it is unset or empty."""
    value = os.environ.get(name, "")
    return Path(value) if value else None


def default_workspace() -> Path:
    """Where the workspace lives: the directory that MATHFORGE_LEAN_WORKSPACE names, otherwise a per-user cache.

    On Windows the cache is %LOCALAPPDATA%\\mathforge\\lean, with ~\\AppData\\Local when LOCALAPPDATA is unset or
    empty; elsewhere it is $XDG_CACHE_HOME/mathforge/lean, with ~/.cache when XDG_CACHE_HOME is unset, empty or
    relative (the XDG rule: a relative path is ignored).
    """
    chosen = _variable_path(WORKSPACE_ENV)
    if chosen is not None:
        return chosen
    if _WINDOWS:
        base = _variable_path("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = _variable_path("XDG_CACHE_HOME")
        if base is None or not base.is_absolute():
            base = Path.home() / ".cache"
    return base / "mathforge" / "lean"


def _template_bytes(name: str) -> bytes:
    """A template file with the LF line ends that Lake wrote, whatever line ends the checkout gave it."""
    return (_TEMPLATE / name).read_bytes().replace(b"\r\n", b"\n")


def _mathlib(entries: Any, source: str) -> dict[str, Any]:
    found = [entry for entry in entries if isinstance(entry, dict) and entry.get("name") == "mathlib"]
    if len(found) != 1:
        raise ValueError(f"The template's {source} names Mathlib {len(found)} times, not once")
    return found[0]


def pinned_versions() -> dict[str, str]:
    """The Lean toolchain, the Mathlib tag and the commit that the tag resolved to, read from the template.

    A new dictionary on every call: {"lean": ..., "mathlib": ..., "mathlib_rev": ...}.
    """
    lakefile = tomllib.loads(_template_bytes("lakefile.toml").decode("utf-8"))
    manifest = json.loads(_template_bytes("lake-manifest.json").decode("utf-8"))
    return {"lean": _template_bytes("lean-toolchain").decode("utf-8").strip(),
            "mathlib": _mathlib(lakefile.get("require", ()), "lakefile.toml")["rev"],
            "mathlib_rev": _mathlib(manifest.get("packages", ()), "lake-manifest.json")["rev"]}


def install_workspace(target: Path | None = None, *, force: bool = False) -> Path:
    """Write the template's files into a workspace directory, default_workspace() by default, and return it.

    Nothing is downloaded. Every file is checked before any is written: a template file already present with the same
    bytes is left as it is; one with other bytes raises FileExistsError and leaves the directory untouched, unless
    force is true, when it is overwritten. A directory in a template file's place is never removed, whatever force
    says. Other contents of the workspace, such as .lake, are not touched. Missing parent directories are made.
    """
    directory = default_workspace() if target is None else Path(target)
    contents = {name: _template_bytes(name) for name in TEMPLATE_FILES}
    differing = []
    for name, data in contents.items():
        path = directory / name
        if not path.exists():
            continue
        if not path.is_file():
            raise FileExistsError(f"{path} is not a file; remove it to install the Lean workspace there")
        if path.read_bytes() != data:
            differing.append(name)
    if differing and not force:
        raise FileExistsError(f"Files in {directory} differ from the pinned template: {', '.join(differing)}; "
                              "pass force=True to overwrite them")
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        path = directory / name
        if name in differing or not path.exists():
            path.write_bytes(data)
    return directory
