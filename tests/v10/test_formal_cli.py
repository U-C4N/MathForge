"""The command line of the Lean bridge: python -m mathforge.formal setup | doctor | check FILE (v0.10).

Nothing here runs the real lake, elan or Lean: setup and doctor see fake executables (Python scripts behind a .cmd
file on Windows, a shell script elsewhere) in temporary directories, with PATH, ELAN_HOME and the home directory
pointed at them, and check compiles with tests/v10/fake_lean.py. Most tests call main(argv) in this process; two run
`python -m mathforge.formal` to see the module's entry point.
"""

import contextlib
import functools
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mathforge.formal
import mathforge.formal.__main__ as cli
from mathforge.formal import runner
from mathforge.formal.runner import LeanMessage, LeanReport, TheoremAudit, check_lean
from mathforge.formal.workspace import TEMPLATE_FILES, install_workspace, pinned_versions

from . import fake_lean

FAKE = Path(fake_lean.__file__).resolve()
COMMAND = (sys.executable, str(FAKE))
SOURCES = Path(mathforge.formal.__file__).resolve().parents[2]
PINNED = pinned_versions()
LEAN_RELEASE = PINNED["lean"].rpartition(":")[2].removeprefix("v")
TOOLCHAIN_DIRECTORY = PINNED["lean"].replace("/", "--").replace(":", "---")
REPORT_KEYS = ["status", "proved", "reason", "messages", "theorems", "seconds", "toolchain"]
PROVED = LeanReport(status="ok", proved=True, reason="", messages=(),
                    theorems=(TheoremAudit(name="mf_doctor_trial", axioms=("propext",), proved=True),),
                    seconds=1.234, toolchain="Lean 4.36.0, Mathlib v4.36.0")
VERSION_SCRIPT = """import os, sys
from pathlib import Path
here = Path(__file__).parent
with open(here / "calls.log", "a", encoding="utf-8") as log:
    log.write(" ".join(sys.argv[1:]) + "\\n")
version = (here / "version").read_text().strip() if (here / "version").exists() else "4.36.0"
print("Lean (version " + version + ", x86_64-w64-windows-gnu, commit 611c117, Release)")
"""
LAKE_SCRIPT = """import json, os, sys
from pathlib import Path
here = Path(__file__).parent
with open(here / "lake.log", "a", encoding="utf-8") as log:
    log.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "path": os.environ.get("PATH", "")}) + "\\n")
mode = (here / "mode").read_text().strip() if (here / "mode").exists() else "ok"
print("fake lake: " + " ".join(sys.argv[1:]), flush=True)
if mode == "fail":
    sys.exit(3)
if mode == "ok" and sys.argv[1:] == ["exe", "cache", "get"]:
    olean = Path.cwd() / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib.olean"
    olean.parent.mkdir(parents=True, exist_ok=True)
    olean.write_bytes(b"")
    print("Unpacked 9117 files", flush=True)
"""
LOG_SCRIPT = """import sys
from pathlib import Path
with open(Path(__file__).parent / "calls.log", "a", encoding="utf-8") as log:
    log.write(Path(sys.argv[0]).name + " " + " ".join(sys.argv[1:]) + "\\n")
"""


def run(*argv):
    """main(argv) in this process: (exit status, standard output, standard error)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def executable(directory, name, code):
    """An executable `name` in directory that runs the Python code: name.cmd on Windows, a shell script elsewhere."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / f"{name}_script.py"
    script.write_text(code, encoding="utf-8")
    if os.name == "nt":
        wrapper = directory / f"{name}.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    else:
        wrapper = directory / name
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
    return wrapper


def plain(text):
    """Text with every run of whitespace made one space (argparse wraps help to the terminal's width)."""
    return " ".join(text.split())


class CliCase(unittest.TestCase):
    """A temporary root, an environment in which no real lake, elan, git or workspace can be found, and the fake
    compiler's log."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.empty = self.root / "empty"
        self.empty.mkdir()
        self.elan = self.root / "elan"
        self.workspace = self.root / "workspace"
        self.cache = self.root / "cache"
        self.log = self.root / "fake.log"
        environment = {"PATH": str(self.empty), "ELAN_HOME": str(self.elan), "USERPROFILE": str(self.empty),
                       "HOME": str(self.empty), "MATHFORGE_LEAN_WORKSPACE": str(self.workspace),
                       "MATHLIB_CACHE_DIR": str(self.cache), "FAKE_LEAN_LOG": str(self.log)}
        patcher = patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = patch.object(cli, "_git_directories", lambda: [])
        patcher.start()
        self.addCleanup(patcher.stop)
        runner._TOOLCHAINS.clear()
        self.addCleanup(runner._TOOLCHAINS.clear)

    def calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text("utf-8").splitlines()]


class ParserTests(CliCase):
    def test_a_command_is_required(self):
        code, out, err = run()
        self.assertEqual((code, out), (2, ""))
        self.assertIn("usage: python -m mathforge.formal", err)

    def test_help(self):
        code, out, err = run("--help")
        self.assertEqual((code, err), (0, ""))
        for command in ("setup", "doctor", "check"):
            self.assertIn(command, out)

    def test_the_help_of_check_says_that_compiling_can_run_code(self):
        code, out, err = run("check", "--help")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("Compiling a Lean source can run code from that source", plain(out))
        self.assertIn("--workspace", out)
        self.assertIn("--timeout", out)

    def test_bad_arguments_are_usage_errors(self):
        for argv in (["check"], ["check", "a.lean", "b.lean"], ["check", "a.lean", "--timeout", "0"],
                     ["check", "a.lean", "--timeout", "-1"], ["check", "a.lean", "--timeout", "nan"],
                     ["check", "a.lean", "--timeout", "inf"], ["check", "a.lean", "--timeout", "soon"],
                     ["doctor", "--timeout", "0"], ["doctor", "extra"], ["setup", "--timeout", "5"], ["frobnicate"]):
            with self.subTest(argv=argv):
                code, out, err = run(*argv)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("usage:", err)


class CheckTests(CliCase):
    def setUp(self):
        super().setUp()
        self.workspace.mkdir()
        patcher = patch.object(cli, "check_lean", functools.partial(check_lean, command=COMMAND))
        patcher.start()
        self.addCleanup(patcher.stop)

    def source(self, text, name="proof.lean"):
        path = self.root / name
        path.write_bytes(text.encode("utf-8") if isinstance(text, str) else text)
        return path

    def test_a_proved_file_exits_0(self):
        code, out, err = run("check", str(self.source("-- fake: ok\nimport Mathlib\n\ntheorem t : True := trivial\n")))
        self.assertEqual((code, err), (0, ""))
        self.assertTrue(out.endswith("}\n"))
        report = json.loads(out)
        self.assertEqual(list(report), REPORT_KEYS)
        self.assertIsInstance(report.pop("seconds"), float)
        self.assertEqual(report, {"status": "ok", "proved": True, "reason": "", "messages": [],
                                  "theorems": [{"name": "t", "axioms": ["propext"], "proved": True}],
                                  "toolchain": "custom command"})
        self.assertEqual(len(self.calls()), 1)
        self.assertEqual(Path(self.calls()[0]["cwd"]).resolve(), self.workspace.resolve())  # The default workspace

    def test_a_file_that_is_not_proved_exits_1(self):
        for case, status, reason in (("sorry", "ok", "sorry"), ("error", "error", "compile_error"),
                                     ("mixed", "error", "compile_error")):
            with self.subTest(case=case):
                body = "theorem a : True := trivial\n\ntheorem b : True := trivial\n\ntheorem c : True := trivial\n"
                code, out, err = run("check", str(self.source(f"-- fake: {case}\nimport Mathlib\n\n{body}")))
                self.assertEqual((code, err), (1, ""))
                report = json.loads(out)
                self.assertEqual((report["status"], report["proved"], report["reason"]), (status, False, reason))
                self.assertEqual(list(report["messages"][0]), ["severity", "line", "column", "end_line", "end_column",
                                                               "text"])
                self.assertEqual(report["messages"][0]["line"], 4 if case != "mixed" else 6)
        report = json.loads(out)
        self.assertEqual([(theorem["name"], theorem["proved"]) for theorem in report["theorems"]],
                         [("a", True), ("b", False), ("c", True)])

    def test_a_rejected_file_exits_1_without_compiling(self):
        code, out, err = run("check", str(self.source("import Mathlib\n\n#eval 1\n")))
        self.assertEqual((code, err), (1, ""))
        report = json.loads(out)
        self.assertEqual((report["status"], report["reason"], report["seconds"]), ("rejected", "unsafe_source:#eval",
                                                                                   None))
        self.assertEqual(self.calls(), [])

    def test_without_lean_the_report_is_unavailable(self):
        with patch.object(cli, "check_lean", check_lean):  # The real one: an empty workspace has no toolchain.
            code, out, err = run("check", str(self.source("theorem t : True := trivial\n")), "--workspace",
                                 str(self.workspace))
        self.assertEqual((code, err), (1, ""))
        report = json.loads(out)
        self.assertEqual((report["status"], report["proved"], report["reason"]), ("unavailable", False, "no_toolchain"))

    def test_a_file_that_cannot_be_read_is_a_usage_error(self):
        for path, words in ((self.root / "missing.lean", "cannot read"), (self.root, "cannot read"),
                            (self.source(b"theorem t : True := trivial -- \xff\n", "latin.lean"), "not UTF-8")):
            with self.subTest(path=path):
                code, out, err = run("check", str(path))
                self.assertEqual((code, out), (2, ""))
                self.assertIn(words, err)
                self.assertIn(str(path), err)
        self.assertEqual(self.calls(), [])

    def test_the_options_reach_check_lean(self):
        seen = []

        def recorder(source, **options):
            seen.append((source, options))
            return PROVED

        path = self.source("﻿theorem t : True := trivial\r\n")
        with patch.object(cli, "check_lean", recorder):
            self.assertEqual(run("check", str(path))[0], 0)
            self.assertEqual(run("check", str(path), "--workspace", str(self.root / "w"), "--timeout", "7.5")[0], 0)
        self.assertEqual(seen, [("﻿theorem t : True := trivial\r\n", {"workspace": None, "timeout": 120.0}),
                                ("﻿theorem t : True := trivial\r\n", {"workspace": self.root / "w",
                                                                           "timeout": 7.5})])

    def test_the_report_is_written_as_ascii_json(self):
        message = LeanMessage(severity="error", line=3, column=2, end_line=None, end_column=None,
                              text="type mismatch: ℕ and ℚ […]")
        report = LeanReport(status="error", proved=False, reason="compile_error", messages=(message,), theorems=(),
                            seconds=0.5, toolchain="custom command")
        with patch.object(cli, "check_lean", lambda source, **options: report):
            code, out, err = run("check", str(self.source("theorem t : True := trivial\n")))
        self.assertEqual((code, err), (1, ""))
        self.assertTrue(out.isascii())
        self.assertEqual(json.loads(out)["messages"], [{"severity": "error", "line": 3, "column": 2, "end_line": None,
                                                       "end_column": None, "text": "type mismatch: ℕ and ℚ […]"}])


class DoctorTests(CliCase):
    """A fake installation that passes every check: lake and the pinned toolchain under ELAN_HOME, a workspace from
    the template, Mathlib checked out at the pinned commit with its prebuilt files, and a stand-in for check_lean."""

    def setUp(self):
        super().setUp()
        self.lake = executable(self.elan / "bin", "lake", LOG_SCRIPT)
        self.toolchain = self.elan / "toolchains" / TOOLCHAIN_DIRECTORY / "bin"
        executable(self.toolchain, "lean", VERSION_SCRIPT)
        self.mathlib, self.olean = self.complete(self.workspace)
        self.trials = []
        self.trial_report = PROVED

        def trial(source, **options):
            self.trials.append((source, options))
            return self.trial_report

        patcher = patch.object(cli, "check_lean", trial)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def complete(directory):
        """A workspace from the template in directory, with Mathlib checked out at the pinned commit and its prebuilt
        files: (Mathlib's package directory, Mathlib.olean)."""
        install_workspace(directory)
        mathlib = directory / ".lake" / "packages" / "mathlib"
        (mathlib / ".git").mkdir(parents=True)
        (mathlib / ".git" / "HEAD").write_text(PINNED["mathlib_rev"] + "\n", encoding="ascii")
        olean = mathlib / ".lake" / "build" / "lib" / "lean" / "Mathlib.olean"
        olean.parent.mkdir(parents=True)
        olean.write_bytes(b"")
        return mathlib, olean

    def doctor(self, *argv, code=1):
        status, out, err = run("doctor", *argv)
        self.assertEqual(status, code, out + err)
        lines = out.splitlines()
        self.assertEqual(len(lines), 5, out)
        for line in lines:
            self.assertTrue(line.endswith((" ... ok", " ... missing")), line)
        if code == 0:
            self.assertEqual(err, "")
        else:
            self.assertEqual(err, "Run `python -m mathforge.formal setup` to install what is missing.\n")
        return dict(zip(("lake", "lean", "workspace", "mathlib", "trial"), lines))

    def test_everything_ok_exits_0(self):
        lines = self.doctor(code=0)
        lake = runner._find_lake()
        self.assertEqual(lake.parent, self.elan / "bin")
        self.assertEqual(list(lines.values()), [
            f"lake: {lake} ... ok",
            f"lean: Lean {LEAN_RELEASE}, pinned {LEAN_RELEASE} ... ok",
            f"workspace: {self.workspace} ... ok",
            f"mathlib: {PINNED['mathlib']} ({PINNED['mathlib_rev']}) with prebuilt files ... ok",
            "trial compile: proved in 1.2 s ... ok"])
        self.assertEqual(self.trials, [(cli.TRIAL_SOURCE, {"workspace": self.workspace, "timeout": 300.0})])
        self.assertEqual(cli.TRIAL_SOURCE.count("theorem"), 1)
        self.assertFalse((self.elan / "bin" / "calls.log").exists())  # lake itself is not run.
        self.assertEqual((self.toolchain / "calls.log").read_text("utf-8"), "--version\n")

    def test_the_workspace_and_timeout_options(self):
        other = self.root / "other"
        lines = self.doctor("--workspace", str(other), "--timeout", "42")
        self.assertEqual(lines["workspace"], f"workspace: {other} does not exist ... missing")
        self.assertEqual(lines["mathlib"],
                         f"mathlib: {other / '.lake' / 'packages' / 'mathlib'} does not exist ... missing")
        self.assertEqual(lines["trial"], "trial compile: skipped until workspace and mathlib are ok ... missing")
        self.assertEqual(self.trials, [])
        self.complete(other)
        lines = self.doctor("--workspace", str(other), "--timeout", "42", code=0)
        self.assertEqual(lines["workspace"], f"workspace: {other} ... ok")
        self.assertEqual(self.trials, [(cli.TRIAL_SOURCE, {"workspace": other, "timeout": 42.0})])

    def test_a_workspace_that_is_a_file(self):
        path = self.root / "workspace.txt"
        path.write_text("not a directory", encoding="utf-8")
        lines = self.doctor("--workspace", str(path))
        self.assertEqual(lines["workspace"], f"workspace: {path} is not a directory ... missing")
        self.assertEqual(lines["trial"], "trial compile: skipped until workspace and mathlib are ok ... missing")

    def test_a_missing_lake(self):
        self.lake.unlink()
        lines = self.doctor()
        self.assertEqual(lines["lake"], "lake: not found on PATH, in $ELAN_HOME/bin or in ~/.elan/bin ... missing")
        self.assertTrue(lines["lean"].endswith(" ok"))  # The toolchain is found in elan's directory all the same.
        self.assertEqual(lines["trial"], "trial compile: skipped until lake is ok ... missing")

    def test_the_trial_compile_runs_only_when_the_other_checks_are_ok(self):
        """The trial compile runs lake, which may download what the other checks found missing."""
        (self.toolchain / "version").write_text("4.35.0")
        self.assertEqual(self.doctor()["trial"], "trial compile: skipped until lean is ok ... missing")
        (self.toolchain / "version").unlink()
        (self.workspace / "lean-toolchain").write_text("leanprover/lean4:v4.35.0\n", encoding="utf-8")
        self.assertEqual(self.doctor()["trial"], "trial compile: skipped until workspace is ok ... missing")
        install_workspace(self.workspace, force=True)
        (self.mathlib / ".git" / "HEAD").write_text("1" * 40 + "\n", encoding="ascii")
        self.assertEqual(self.doctor()["trial"], "trial compile: skipped until mathlib is ok ... missing")
        self.lake.unlink()
        (self.toolchain / "version").write_text("4.35.0")
        lines = self.doctor("--workspace", str(self.root / "nowhere"))
        self.assertEqual(lines["trial"],
                         "trial compile: skipped until lake, lean, workspace and mathlib are ok ... missing")
        self.assertEqual(self.trials, [])

    def test_another_lean_release(self):
        (self.toolchain / "version").write_text("4.35.0")
        lines = self.doctor()
        self.assertEqual(lines["lean"], f"lean: Lean 4.35.0, pinned {LEAN_RELEASE} ... missing")

    def test_a_lean_without_a_version(self):
        executable(self.toolchain, "lean", "print('nothing to see')\n")
        lines = self.doctor()
        lean = Path(shutil.which("lean", path=str(self.toolchain)))
        self.assertEqual(lines["lean"], f"lean: {lean} --version gave no version ... missing")

    def test_a_missing_toolchain_runs_no_elan_proxy(self):
        """elan's proxies would download a missing toolchain: the doctor runs neither elan's lean nor, through the
        trial compile, elan's lake. The real check_lean, which runs `lake env` through the proxy, is used here."""
        for name in ("lean", "elan"):
            executable(self.elan / "bin", name, LOG_SCRIPT)
        shutil.rmtree(self.elan / "toolchains")
        with patch.object(cli, "check_lean", check_lean):
            lines = self.doctor()
        self.assertFalse((self.elan / "bin" / "calls.log").exists())
        self.assertEqual(lines["lean"], f"lean: {PINNED['lean']} is not installed ... missing")
        self.assertEqual(lines["trial"], "trial compile: skipped until lean is ok ... missing")

    def test_elan_proxies_count_only_the_toolchains_of_elan_home(self):
        """A proxy finds, or else installs, the toolchain in $ELAN_HOME or else ~/.elan, not beside itself."""
        other = self.root / "other-elan"
        for name in ("lake", "lean", "elan"):
            executable(other / "bin", name, LOG_SCRIPT)
        executable(other / "toolchains" / TOOLCHAIN_DIRECTORY / "bin", "lean", VERSION_SCRIPT)
        shutil.rmtree(self.elan / "toolchains")  # ELAN_HOME holds no toolchain.
        os.environ["PATH"] = str(other / "bin")
        with patch.object(cli, "check_lean", check_lean):
            lines = self.doctor()
        self.assertFalse((other / "bin" / "calls.log").exists())
        self.assertFalse((other / "toolchains" / TOOLCHAIN_DIRECTORY / "bin" / "calls.log").exists())
        self.assertEqual(lines["lake"], f"lake: {Path(shutil.which('lake', path=str(other / 'bin')))} ... ok")
        self.assertEqual(lines["lean"], f"lean: {PINNED['lean']} is not installed ... missing")
        self.assertEqual(lines["trial"], "trial compile: skipped until lean is ok ... missing")
        del os.environ["ELAN_HOME"]  # elan's own directory is then ~/.elan.
        home = self.empty / ".elan" / "toolchains" / TOOLCHAIN_DIRECTORY / "bin"
        executable(home, "lean", VERSION_SCRIPT)
        lines = self.doctor(code=0)
        self.assertEqual(lines["lean"], f"lean: Lean {LEAN_RELEASE}, pinned {LEAN_RELEASE} ... ok")
        self.assertEqual((home / "calls.log").read_text("utf-8"), "--version\n")
        self.assertFalse((other / "bin" / "calls.log").exists())

    def test_a_lean_installed_without_elan(self):
        shutil.rmtree(self.elan / "toolchains")
        system = self.root / "system"
        executable(system, "lake", LOG_SCRIPT)
        executable(system, "lean", VERSION_SCRIPT)
        with patch.dict(os.environ, {"PATH": str(system)}):
            lines = self.doctor(code=0)
        self.assertEqual(lines["lake"], f"lake: {Path(shutil.which('lake', path=str(system)))} ... ok")
        self.assertEqual(lines["lean"], f"lean: Lean {LEAN_RELEASE}, pinned {LEAN_RELEASE} ... ok")

    def test_a_workspace_with_other_pins(self):
        (self.workspace / "lean-toolchain").write_text("leanprover/lean4:v0.0.0\n", encoding="utf-8")
        self.assertEqual(self.doctor()["workspace"], f"workspace: {self.workspace} pins leanprover/lean4:v0.0.0, "
                                                     f"not {PINNED['lean']} ... missing")
        install_workspace(self.workspace, force=True)
        manifest = json.loads((self.workspace / "lake-manifest.json").read_text("utf-8"))
        for package in manifest["packages"]:
            if package["name"] == "mathlib":
                package["rev"] = "0" * 40
        (self.workspace / "lake-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(self.doctor()["workspace"], f"workspace: {self.workspace} pins Mathlib at {'0' * 40}, "
                                                     f"not {PINNED['mathlib_rev']} ... missing")
        (self.workspace / "lake-manifest.json").write_text("{", encoding="utf-8")
        self.assertEqual(self.doctor()["workspace"],
                         f"workspace: {self.workspace} has an unreadable lake-manifest.json ... missing")
        for name in TEMPLATE_FILES[:2]:
            (self.workspace / name).unlink()
        self.assertEqual(self.doctor()["workspace"],
                         f"workspace: {self.workspace} has no lakefile.toml, lean-toolchain ... missing")

    def test_mathlib_problems(self):
        self.olean.unlink()
        self.assertEqual(self.doctor()["mathlib"],
                         f"mathlib: no prebuilt files: {self.olean} does not exist ... missing")
        self.olean.write_bytes(b"")
        (self.mathlib / ".git" / "HEAD").write_text("1" * 40 + "\n", encoding="ascii")
        self.assertEqual(self.doctor()["mathlib"],
                         f"mathlib: checked out at {'1' * 40}, pinned {PINNED['mathlib_rev']} ... missing")
        (self.mathlib / ".git" / "HEAD").write_text("ref: refs/heads/master\n", encoding="ascii")
        self.assertEqual(self.doctor(code=0)["mathlib"], f"mathlib: {PINNED['mathlib']} with prebuilt files ... ok")

    def test_a_trial_compile_that_fails(self):
        message = LeanMessage(severity="error", line=1, column=0, end_line=None, end_column=None,
                              text="unknown module prefix 'Mathlib'\n\nNo directory 'Mathlib' in <workspace>")
        self.trial_report = LeanReport(status="error", proved=False, reason="compile_error", messages=(message,),
                                       theorems=(), seconds=4.0, toolchain="Lean 4.36.0, Mathlib v4.36.0")
        self.assertEqual(self.doctor()["trial"], "trial compile: not proved: error (compile_error): unknown module "
                                                 "prefix 'Mathlib' ... missing")
        self.trial_report = LeanReport(status="unavailable", proved=False, reason="no_toolchain", messages=(),
                                       theorems=(), seconds=None, toolchain="")
        self.assertEqual(self.doctor()["trial"], "trial compile: not proved: unavailable (no_toolchain) ... missing")


class SetupTests(CliCase):
    """setup with a fake lake on PATH, which records each call and, for `exe cache get`, writes Mathlib.olean."""

    def setUp(self):
        super().setUp()
        self.bin = self.root / "bin"
        executable(self.bin, "lake", LAKE_SCRIPT)
        os.environ["PATH"] = str(self.bin)

    def lake_calls(self):
        log = self.bin / "lake.log"
        return [json.loads(line) for line in log.read_text("utf-8").splitlines()] if log.exists() else []

    def plan(self):
        return [f"Lean setup for MathForge: Lean {LEAN_RELEASE} and Mathlib {PINNED['mathlib']}, "
                "about 10.5 GB in all",
                f"  Lean toolchain {PINNED['lean']}, with elan: about 3.21 GB in {self.elan}",
                f"  Workspace, Mathlib and its prebuilt files: about 6.83 GB in {self.workspace}",
                f"  Mathlib's download cache: about 0.43 GB in {self.cache}",
                "This command does not install elan and changes neither PATH nor any other setting."]

    def test_setup_installs_the_template_and_fetches_the_cache(self):
        executable(self.bin, "git", LOG_SCRIPT)
        code, out, err = run("setup")
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual(sorted(path.name for path in self.workspace.iterdir() if path.is_file()),
                         sorted(TEMPLATE_FILES))
        self.assertEqual((self.workspace / "lean-toolchain").read_text("utf-8").strip(), PINNED["lean"])
        calls = self.lake_calls()
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["argv"], ["exe", "cache", "get"])
        self.assertEqual(Path(calls[0]["cwd"]).resolve(), self.workspace.resolve())
        self.assertEqual(calls[0]["path"].split(os.pathsep), [str(self.bin), str(self.bin)])  # lake's own directory
        self.assertEqual(os.environ["PATH"], str(self.bin))
        self.assertEqual(out.splitlines(), self.plan() + [
            f"The workspace files are in {self.workspace}.",
            f"Running lake exe cache get in {self.workspace}: Lake downloads Mathlib and its prebuilt files.",
            "fake lake: exe cache get",
            "Unpacked 9117 files",
            f"Done: Mathlib {PINNED['mathlib']} and its prebuilt files are in {self.workspace}.",
            "Run `python -m mathforge.formal doctor` to check the installation."])

    def test_the_workspace_option(self):
        executable(self.bin, "git", LOG_SCRIPT)
        other = self.root / "other"
        code, out, err = run("setup", "--workspace", str(other))
        self.assertEqual((code, err), (0, ""), out)
        self.assertTrue((other / "lakefile.toml").is_file())
        self.assertFalse(self.workspace.exists())
        self.assertEqual(Path(self.lake_calls()[0]["cwd"]).resolve(), other.resolve())

    def test_git_is_added_to_the_path_of_lake_only(self):
        git = self.root / "Git" / "cmd"
        executable(git, "git", LOG_SCRIPT)
        with patch.object(cli, "_git_directories", lambda: [self.root / "nowhere", git]):
            code, out, err = run("setup")
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual(self.lake_calls()[0]["path"].split(os.pathsep), [str(self.bin), str(git), str(self.bin)])
        self.assertEqual(os.environ["PATH"], str(self.bin))
        self.assertIn(f"git is not on PATH; lake runs with {git} added to its PATH.", out.splitlines())

    def test_setup_needs_git(self):
        code, out, err = run("setup")
        self.assertEqual(code, 1)
        self.assertEqual(out.splitlines(), self.plan())
        self.assertIn("git was not found", err)
        self.assertEqual(self.lake_calls(), [])
        self.assertFalse(self.workspace.exists())

    def test_without_lake_setup_prints_the_installer_of_elan(self):
        (self.bin / ("lake.cmd" if os.name == "nt" else "lake")).unlink()
        for windows, installer in ((True, "https://elan.lean-lang.org/elan-init.ps1"),
                                   (False, "curl https://elan.lean-lang.org/elan-init.sh -sSf | sh")):
            with self.subTest(windows=windows), patch.object(cli, "_WINDOWS", windows):
                code, out, err = run("setup")
                self.assertEqual(code, 1)
                self.assertEqual(out.splitlines(), self.plan())
                self.assertTrue(err.startswith("lake was not found on PATH, in $ELAN_HOME/bin or in ~/.elan/bin.\n"),
                                err)
                self.assertIn(installer, err)
                self.assertIn("python -m mathforge.formal setup", err)
        self.assertFalse(self.workspace.exists())
        self.assertEqual(os.environ["PATH"], str(self.bin))

    def test_a_failing_lake(self):
        executable(self.bin, "git", LOG_SCRIPT)
        (self.bin / "mode").write_text("fail")
        code, out, err = run("setup")
        self.assertEqual(code, 1)
        self.assertIn("fake lake: exe cache get", out.splitlines())
        self.assertEqual(err, "lake exe cache get failed with exit status 3.\n")

    def test_the_result_is_checked(self):
        executable(self.bin, "git", LOG_SCRIPT)
        (self.bin / "mode").write_text("nofiles")
        code, out, err = run("setup")
        self.assertEqual(code, 1)
        olean = self.workspace / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib.olean"
        self.assertEqual(err, f"lake exe cache get finished, but {olean} does not exist.\n")

    def test_a_different_workspace_is_kept_unless_forced(self):
        executable(self.bin, "git", LOG_SCRIPT)
        self.workspace.mkdir()
        (self.workspace / "lean-toolchain").write_text("leanprover/lean4:v0.0.0\n", encoding="utf-8")
        code, out, err = run("setup")
        self.assertEqual(code, 1)
        self.assertEqual(err.splitlines(), [
            f"Files in {self.workspace} differ from the pinned template: lean-toolchain; nothing was changed.",
            "`python -m mathforge.formal setup --force` overwrites them."])
        self.assertEqual(self.lake_calls(), [])
        self.assertEqual((self.workspace / "lean-toolchain").read_text("utf-8"), "leanprover/lean4:v0.0.0\n")
        self.assertEqual([path.name for path in self.workspace.iterdir()], ["lean-toolchain"])
        code, out, err = run("setup", "--force")
        self.assertEqual((code, err), (0, ""), out)
        self.assertEqual((self.workspace / "lean-toolchain").read_text("utf-8").strip(), PINNED["lean"])

    def test_what_force_cannot_change_is_reported_without_the_hint(self):
        executable(self.bin, "git", LOG_SCRIPT)
        holder = self.root / "holder"
        (holder / "lean-toolchain").mkdir(parents=True)
        (holder / "lakefile.toml").write_text("name = \"other\"\n", encoding="utf-8")  # differs, but cannot help
        blocker = self.root / "workspace.txt"
        blocker.write_text("not a directory", encoding="utf-8")
        cases = ((holder, f"{holder / 'lean-toolchain'} is not a file; remove it to install the Lean workspace "
                          "there."),
                 (blocker, f"{blocker} is not a directory; remove it or name another workspace with --workspace."),
                 (blocker / "lean", f"{blocker} is not a directory, so no workspace can be made in "
                                    f"{blocker / 'lean'}; name another workspace with --workspace."))
        for directory, message in cases:
            for force in ((), ("--force",)):
                with self.subTest(directory=directory, force=force):
                    code, out, err = run("setup", "--workspace", str(directory), *force)
                    self.assertEqual((code, err), (1, message + "\n"), out)
        self.assertEqual(self.lake_calls(), [])
        self.assertEqual(blocker.read_text("utf-8"), "not a directory")
        self.assertEqual((holder / "lakefile.toml").read_text("utf-8"), "name = \"other\"\n")
        self.assertEqual(sorted(path.name for path in holder.iterdir()), ["lakefile.toml", "lean-toolchain"])


class ModuleTests(unittest.TestCase):
    """python -m mathforge.formal, in a process of its own."""

    def module(self, *argv, environment=()):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        (root / "empty").mkdir()
        variables = dict(os.environ, PATH=str(root / "empty"), ELAN_HOME=str(root / "empty"),
                         USERPROFILE=str(root / "empty"), HOME=str(root / "empty"),
                         MATHFORGE_LEAN_WORKSPACE=str(root / "workspace"), PYTHONIOENCODING="utf-8",
                         PYTHONPATH=os.pathsep.join(filter(None, [str(SOURCES), os.environ.get("PYTHONPATH")])))
        variables.update(environment)
        completed = subprocess.run([sys.executable, "-m", "mathforge.formal", *argv], cwd=SOURCES.parent,
                                   env=variables, stdin=subprocess.DEVNULL, capture_output=True, timeout=300)
        return completed.returncode, completed.stdout.decode("utf-8"), completed.stderr.decode("utf-8"), root

    def test_doctor_without_lean_exits_1_and_says_missing(self):
        code, out, err, root = self.module("doctor")
        self.assertEqual(code, 1, out + err)
        workspace = root / "workspace"
        self.assertEqual(out.splitlines(), [
            "lake: not found on PATH, in $ELAN_HOME/bin or in ~/.elan/bin ... missing",
            f"lean: {PINNED['lean']} is not installed ... missing",
            f"workspace: {workspace} does not exist ... missing",
            f"mathlib: {workspace / '.lake' / 'packages' / 'mathlib'} does not exist ... missing",
            "trial compile: skipped until lake, lean, workspace and mathlib are ok ... missing"])
        self.assertEqual(err.splitlines(), ["Run `python -m mathforge.formal setup` to install what is missing."])

    def test_check_runs_as_a_module(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "proof.lean"
        path.write_text("import Mathlib\n\nrun_cmd pure ()\n", encoding="utf-8")
        code, out, err, _ = self.module("check", str(path))
        self.assertEqual((code, err), (1, ""))
        self.assertEqual(json.loads(out), {"status": "rejected", "proved": False, "reason": "unsafe_source:run_cmd",
                                           "messages": [], "theorems": [], "seconds": None, "toolchain": ""})


if __name__ == "__main__":
    unittest.main()
