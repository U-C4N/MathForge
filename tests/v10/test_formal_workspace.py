"""The pinned Lean workspace: its packaged template, its location and its installation (v0.10, Lean bridge).

mathforge.formal checks Lean sources in a Lake workspace that pins Lean and Mathlib. The three files that pin them are
byte-for-byte copies of the workspace in which the compiler records were made; installing a workspace copies them and
downloads nothing. No test here reads or writes the real default workspace: every test installs into a temporary
directory and patches the environment. A checkout may turn the template's LF line ends into CRLF, so the tests compare
with the template's LF bytes, which are the bytes that Lake wrote.
"""

from importlib import resources
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mathforge as mf
from mathforge.formal import workspace
from mathforge.formal.workspace import (TEMPLATE_FILES, WORKSPACE_ENV, default_workspace, install_workspace,
                                        pinned_versions)

PINNED = {"lean": "leanprover/lean4:v4.36.0", "mathlib": "v4.36.0",
          "mathlib_rev": "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"}
SIZES = {"lakefile.toml": 120, "lean-toolchain": 25, "lake-manifest.json": 3149}  # As Lake wrote them, LF line ends
PLATFORM_VARIABLES = (WORKSPACE_ENV, "LOCALAPPDATA", "XDG_CACHE_HOME")


def template_bytes(name):
    """A packaged template file with LF line ends, whatever line ends the checkout gave it."""
    return (resources.files("mathforge.formal") / "template" / name).read_bytes().replace(b"\r\n", b"\n")


def write_template(directory, *, crlf=False, edits=()):
    """A copy of the template in a directory, with CRLF line ends or (name, old, new) byte replacements."""
    directory.mkdir()
    for name in TEMPLATE_FILES:
        data = template_bytes(name)
        for edited, old, new in edits:
            if edited == name:
                if old not in data:
                    raise ValueError(f"{name} holds no {old!r}")
                data = data.replace(old, new)
        (directory / name).write_bytes(data.replace(b"\n", b"\r\n") if crlf else data)
    return directory


class TemplateTests(unittest.TestCase):
    def test_template_is_packaged(self):
        template = resources.files("mathforge.formal") / "template"
        self.assertEqual(TEMPLATE_FILES, ("lakefile.toml", "lean-toolchain", "lake-manifest.json"))
        self.assertEqual(sorted(entry.name for entry in template.iterdir()), sorted(TEMPLATE_FILES))  # No __init__.py
        for name in TEMPLATE_FILES:
            with self.subTest(name=name):
                self.assertTrue((template / name).is_file())
                self.assertGreater(len((template / name).read_bytes()), 0)
                self.assertEqual(len(template_bytes(name)), SIZES[name])
        self.assertEqual((template / "lean-toolchain").read_text(encoding="utf-8").splitlines(),
                         ["leanprover/lean4:v4.36.0"])

    def test_pinned_versions(self):
        self.assertEqual(pinned_versions(), PINNED)
        pinned_versions()["lean"] = "changed"  # Each call returns a new dictionary.
        self.assertEqual(pinned_versions(), PINNED)
        # The manifest fixes every package at a commit; Mathlib's is the commit that the lakefile's tag named.
        manifest = json.loads(template_bytes("lake-manifest.json"))
        self.assertEqual(len(manifest["packages"]), 9)
        for package in manifest["packages"]:
            self.assertRegex(package["rev"], r"\A[0-9a-f]{40}\Z", package["name"])
        mathlib = [package for package in manifest["packages"] if package["name"] == "mathlib"]
        self.assertEqual([(package["inputRev"], package["rev"]) for package in mathlib],
                         [(PINNED["mathlib"], PINNED["mathlib_rev"])])

    def test_pinned_versions_are_read_from_the_template(self):
        edits = (("lean-toolchain", b"v4.36.0", b"v4.99.0"), ("lakefile.toml", b'rev = "v4.36.0"', b'rev = "v4.99.0"'),
                 ("lake-manifest.json", PINNED["mathlib_rev"].encode(), b"0" * 40))
        with tempfile.TemporaryDirectory() as temporary:
            for crlf in (False, True):
                with self.subTest(crlf=crlf):
                    other = write_template(Path(temporary) / f"template-{crlf}", crlf=crlf, edits=edits)
                    with patch.object(workspace, "_TEMPLATE", other):
                        self.assertEqual(pinned_versions(), {"lean": "leanprover/lean4:v4.99.0", "mathlib": "v4.99.0",
                                                             "mathlib_rev": "0" * 40})


class InstallTests(unittest.TestCase):
    def assert_installed(self, target):
        self.assertTrue({path.name for path in target.iterdir()} >= set(TEMPLATE_FILES))
        for name in TEMPLATE_FILES:
            self.assertEqual((target / name).read_bytes(), template_bytes(name), name)

    def test_install_copies_exactly_the_template(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "cache" / "lean"  # Missing parents are made.
            self.assertEqual(install_workspace(target), target)
            self.assertEqual(sorted(path.name for path in target.iterdir()), sorted(TEMPLATE_FILES))
            self.assert_installed(target)
            before = {name: (target / name).stat() for name in TEMPLATE_FILES}
            self.assertEqual(install_workspace(target), target)  # Identical files are fine and are not written again.
            self.assertEqual(sorted(path.name for path in target.iterdir()), sorted(TEMPLATE_FILES))
            self.assert_installed(target)
            for name in TEMPLATE_FILES:
                after = (target / name).stat()
                self.assertEqual((after.st_ino, after.st_mtime_ns), (before[name].st_ino, before[name].st_mtime_ns))
            self.assertEqual(install_workspace(str(target)), target)  # A path given as text

    def test_install_refuses_other_toolchain(self):
        other = b"leanprover/lean4:v0.0.0\n"
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            (target / "lean-toolchain").write_bytes(other)
            with self.assertRaises(FileExistsError) as raised:
                install_workspace(target)
            self.assertIn("lean-toolchain", str(raised.exception))
            self.assertIn("force=True", str(raised.exception))
            # Every file is checked before any is written: lakefile.toml, first in order, was not written either.
            self.assertEqual([path.name for path in target.iterdir()], ["lean-toolchain"])
            self.assertEqual((target / "lean-toolchain").read_bytes(), other)
            self.assertEqual(install_workspace(target, force=True), target)
            self.assertEqual(sorted(path.name for path in target.iterdir()), sorted(TEMPLATE_FILES))
            self.assert_installed(target)

    def test_install_names_every_differing_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            install_workspace(target)
            for name in ("lakefile.toml", "lake-manifest.json"):
                (target / name).write_bytes(template_bytes(name) + b"\n")
            changed = {name: (target / name).read_bytes() for name in TEMPLATE_FILES}
            with self.assertRaises(FileExistsError) as raised:
                install_workspace(target)
            self.assertIn("lakefile.toml", str(raised.exception))
            self.assertIn("lake-manifest.json", str(raised.exception))
            self.assertNotIn("lean-toolchain", str(raised.exception))
            self.assertEqual({name: (target / name).read_bytes() for name in TEMPLATE_FILES}, changed)
            install_workspace(target, force=True)
            self.assert_installed(target)

    def test_install_never_removes_a_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            (target / "lake-manifest.json").mkdir()
            for force in (False, True):
                with self.subTest(force=force):
                    with self.assertRaises(FileExistsError) as raised:
                        install_workspace(target, force=force)
                    self.assertIn("lake-manifest.json", str(raised.exception))
                    self.assertEqual([path.name for path in target.iterdir()], ["lake-manifest.json"])
                    self.assertTrue((target / "lake-manifest.json").is_dir())

    def test_install_leaves_other_files_alone(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary)
            (target / ".lake" / "packages").mkdir(parents=True)
            (target / ".lake" / "packages" / "marker").write_bytes(b"kept")
            (target / "Scratch.lean").write_bytes(b"theorem t : True := trivial\n")
            install_workspace(target, force=True)
            self.assert_installed(target)
            self.assertEqual((target / ".lake" / "packages" / "marker").read_bytes(), b"kept")
            self.assertEqual((target / "Scratch.lean").read_bytes(), b"theorem t : True := trivial\n")
            self.assertEqual(sorted(path.name for path in target.iterdir()), sorted({*TEMPLATE_FILES, ".lake",
                                                                                     "Scratch.lean"}))

    def test_a_crlf_checkout_installs_the_lf_bytes(self):
        """A checkout that turned LF into CRLF still installs the bytes that Lake wrote, and finds them identical."""
        with tempfile.TemporaryDirectory() as temporary:
            crlf = write_template(Path(temporary) / "template", crlf=True)
            target = Path(temporary) / "lean"
            with patch.object(workspace, "_TEMPLATE", crlf):
                install_workspace(target)
                self.assert_installed(target)
                install_workspace(target)  # The LF files count as identical to the CRLF template.
                self.assertEqual(pinned_versions(), PINNED)
            for name in TEMPLATE_FILES:
                self.assertNotIn(b"\r", (target / name).read_bytes())


class LocationTests(unittest.TestCase):
    def test_default_workspace_env_override(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ, {WORKSPACE_ENV: temporary}):
            self.assertEqual(default_workspace(), Path(temporary))
            for windows in (False, True):
                with patch.object(workspace, "_WINDOWS", windows):
                    self.assertEqual(default_workspace(), Path(temporary))

    def test_default_workspace_per_platform(self):
        home = Path.home()
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary)
            cases = ((True, {"LOCALAPPDATA": temporary}, cache / "mathforge" / "lean"),
                     (True, {}, home / "AppData" / "Local" / "mathforge" / "lean"),
                     (True, {"LOCALAPPDATA": "", WORKSPACE_ENV: ""}, home / "AppData" / "Local" / "mathforge" / "lean"),
                     (True, {"XDG_CACHE_HOME": temporary}, home / "AppData" / "Local" / "mathforge" / "lean"),
                     (False, {"XDG_CACHE_HOME": temporary}, cache / "mathforge" / "lean"),
                     (False, {}, home / ".cache" / "mathforge" / "lean"),
                     (False, {"XDG_CACHE_HOME": "", WORKSPACE_ENV: ""}, home / ".cache" / "mathforge" / "lean"),
                     (False, {"XDG_CACHE_HOME": "relative"}, home / ".cache" / "mathforge" / "lean"),
                     (False, {"LOCALAPPDATA": temporary}, home / ".cache" / "mathforge" / "lean"))
            for windows, variables, expected in cases:
                with self.subTest(windows=windows, variables=variables), patch.dict(os.environ), \
                        patch.object(workspace, "_WINDOWS", windows):
                    for name in PLATFORM_VARIABLES:
                        os.environ.pop(name, None)
                    os.environ.update(variables)
                    self.assertEqual(default_workspace(), expected)

    def test_the_platform_default(self):
        self.assertEqual(workspace._WINDOWS, os.name == "nt")


class ImportTests(unittest.TestCase):
    def test_import_mathforge_does_not_import_formal(self):
        """The core stays free of the Lean bridge: only an explicit import of mathforge.formal loads it."""
        source = Path(mf.__file__).resolve().parent.parent
        program = ("import mathforge, sys; assert 'mathforge.formal' not in sys.modules, "
                   "sorted(name for name in sys.modules if name.startswith('mathforge.formal')); "
                   "print(mathforge.__file__)")
        completed = subprocess.run([sys.executable, "-c", program], env=dict(os.environ, PYTHONPATH=str(source)),
                                   capture_output=True, text=True, timeout=300)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(Path(completed.stdout.strip()).resolve(), Path(mf.__file__).resolve())


if __name__ == "__main__":
    unittest.main()
