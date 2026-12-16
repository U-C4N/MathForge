"""The command line of the Lean bridge: python -m mathforge.formal setup | doctor | check FILE (new in v0.10).

setup installs the pinned workspace (workspace.install_workspace) and runs `lake exe cache get` in it: with the
template's lake-manifest.json in place, that command clones Mathlib and its dependencies at the pinned commits and
unpacks Mathlib's prebuilt files (lake update would resolve the manifest again; docs/v0.10/lean-notes.md). Before it
starts it prints where everything goes and how large it is. It never installs elan and never changes PATH or any
other setting: when lake is missing it prints the official installer's command and exits with status 1, and when git
is not on PATH it looks in the directories where git is usually installed and adds the one it finds to the PATH of
lake's process only. The --force hint is given only for template files that the workspace holds with other contents,
the one refusal that --force overrides; a workspace path that is not a directory, or a directory in a template file's
place, is reported as such.

doctor prints one line per check, each ending in "ok" or "missing": lake, the Lean toolchain against the pinned
release, the workspace's pins, Mathlib's checkout and prebuilt files, and one trial compile of a one-line theorem with
check_lean. It exits with status 0 only when every line is ok. It runs a toolchain's own lean, never one of elan's
proxies, which would download a toolchain that is not installed; when lake is one of elan's proxies the toolchain is
looked for where elan looks for it, $ELAN_HOME or else ~/.elan. The trial compile runs lake, so it runs only when the
four lines before it are ok and is reported as skipped otherwise: elan's lake would download a toolchain that is not
installed, or the other release that a workspace pins, and Lake would fetch a Mathlib checked out at another commit.

check FILE compiles a Lean source with check_lean and writes the report as JSON (ASCII, the report's fields in their
order) on standard output; it exits with status 0 when the report is proved, 1 when it is not (also when Lean is
unavailable) and 2 for a usage error or a file that cannot be read. Unlike the MCP tool lean_check it is not gated:
running it on a file is the developer's own, deliberate act. Compiling a Lean source can run code from that source;
the scan rejects every construct known to do so, but it is not a sandbox.

main(argv) returns the exit status instead of exiting (2 for a usage error, as argparse has it). lake is found the
way check_lean finds it (runner._find_lake), so that doctor and setup see the lake that a compile uses, and setup
compares a workspace's files with the bytes that install_workspace writes (workspace._template_bytes).
"""

from __future__ import annotations

import argparse
import codecs
from collections.abc import Sequence
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, TextIO

from . import runner
from .runner import LeanReport, check_lean
from .workspace import TEMPLATE_FILES, _template_bytes, default_workspace, install_workspace, pinned_versions

PROGRAM = "python -m mathforge.formal"
CHECK_TIMEOUT = 120.0     # check_lean's own default
DOCTOR_TIMEOUT = 300.0    # import Mathlib alone takes 18 to 50 seconds, depending on the machine's load
TRIAL_SOURCE = "import Mathlib\n\ntheorem mf_doctor_trial : (2 : ℕ) + 2 = 4 := by norm_num\n"
CACHE_COMMAND = ("exe", "cache", "get")
# The installation's sizes on the first machine, in GB (docs/v0.10/lean-notes.md)
TOOLCHAIN_GB = "3.21"     # elan with the pinned toolchain
WORKSPACE_GB = "6.83"     # the workspace: Mathlib, its dependencies and its prebuilt files
DOWNLOADS_GB = "0.43"     # Mathlib's download cache
TOTAL_GB = "10.5"
LAKE_PLACES = "on PATH, in $ELAN_HOME/bin or in ~/.elan/bin"
_WINDOWS = os.name == "nt"
_VERSION = re.compile(r"version (\d+\.\d+\.\d+[^\s,)]*)")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_DETAIL_CHARS = 120


# --- Output -----------------------------------------------------------------------------------------------------


def _write(stream: TextIO, text: str) -> None:
    """Write and flush text; what the stream's encoding cannot show (a console in a legacy code page) is replaced."""
    try:
        stream.write(text)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        stream.write(text.encode(encoding, "replace").decode(encoding))
    stream.flush()


def _say(text: str) -> None:
    _write(sys.stdout, text + "\n")


def _complain(text: str) -> None:
    _write(sys.stderr, text + "\n")


def _short(text: str) -> str:
    """The first line of a text, at most _DETAIL_CHARS characters."""
    line = text.strip().split("\n", 1)[0]
    return line if len(line) <= _DETAIL_CHARS else line[:_DETAIL_CHARS - 1] + "…"


# --- Where things are -------------------------------------------------------------------------------------------


def _release(pinned: dict[str, str]) -> str:
    """The pinned Lean release: "4.36.0" for leanprover/lean4:v4.36.0."""
    return pinned["lean"].rpartition(":")[2].removeprefix("v")


def _workspace(arguments: argparse.Namespace) -> Path | None:
    """The workspace that --workspace names, otherwise default_workspace(); None when no home directory exists."""
    if arguments.workspace is not None:
        return Path(arguments.workspace)
    try:
        return default_workspace()
    except RuntimeError:
        return None


def _is_proxy(lake: Path) -> bool:
    """Whether lake is one of elan's proxies, which elan installs beside itself."""
    return shutil.which("elan", path=str(lake.parent)) is not None


def _elan_homes(lake: Path | None) -> list[Path]:
    """Where elan may keep its toolchains. For one of elan's proxies only where elan itself looks, $ELAN_HOME or else
    ~/.elan: there the proxy finds a toolchain, or installs it. Otherwise above the bin directory of lake, $ELAN_HOME
    and ~/.elan."""
    variable = [Path(os.environ["ELAN_HOME"])] if os.environ.get("ELAN_HOME") else []
    try:
        user = [Path.home() / ".elan"]
    except RuntimeError:  # No home directory can be determined.
        user = []
    if lake is not None and _is_proxy(lake):
        return variable or user
    above = [lake.parent.parent] if lake is not None and lake.parent.name == "bin" else []
    return list(dict.fromkeys(above + variable + user))


def _elan_home(lake: Path | None) -> str:
    """Where elan keeps the toolchain: the elan directory that lake belongs to, otherwise $ELAN_HOME or ~/.elan."""
    if lake is not None and lake.parent.name == "bin" and (lake.parent.parent / "toolchains").is_dir():
        return str(lake.parent.parent)
    if os.environ.get("ELAN_HOME"):
        return os.environ["ELAN_HOME"]
    try:
        return str(Path.home() / ".elan")
    except RuntimeError:
        return "~/.elan"


def _download_cache() -> str:
    """Mathlib's download cache, found the way its cache tool finds it (Cache/IO.lean): MATHLIB_CACHE_DIR, otherwise
    $XDG_CACHE_HOME/mathlib, otherwise .cache/mathlib in the home directory (HOMEDRIVE and HOMEPATH on Windows)."""
    if os.environ.get("MATHLIB_CACHE_DIR"):
        return os.environ["MATHLIB_CACHE_DIR"]
    if os.environ.get("XDG_CACHE_HOME"):
        return str(Path(os.environ["XDG_CACHE_HOME"]) / "mathlib")
    if _WINDOWS:
        home = os.environ.get("HOMEDRIVE", "") + os.environ.get("HOMEPATH", "")
    else:
        home = os.environ.get("HOME", "")
    if not home:
        try:
            home = str(Path.home())
        except RuntimeError:
            return str(Path(".cache") / "mathlib")
    return str(Path(home) / ".cache" / "mathlib")


def _prebuilt(directory: Path) -> Path:
    """The file that Mathlib's prebuilt files include last: Mathlib.olean, the module that imports all others."""
    return directory / ".lake" / "packages" / "mathlib" / ".lake" / "build" / "lib" / "lean" / "Mathlib.olean"


def _git_directories() -> list[Path]:
    """The directories where git is usually installed; setup looks there when git is not on PATH."""
    if _WINDOWS:
        roots = [os.environ.get(name, "") for name in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)")]
        found = [Path(root) / "Git" / "cmd" for root in roots if root]
        if os.environ.get("LOCALAPPDATA"):
            found.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Git" / "cmd")
        found.append(Path("C:\\Program Files\\Git\\cmd"))
        return list(dict.fromkeys(found))
    return [Path(directory) for directory in ("/usr/bin", "/usr/local/bin", "/opt/homebrew/bin", "/opt/local/bin")]


def _find_git() -> tuple[Path, bool] | None:
    """The directory of git and whether it is on PATH already; None when git is nowhere to be found."""
    found = shutil.which("git")
    if found:
        return Path(found).parent, True
    for directory in _git_directories():
        found = shutil.which("git", path=str(directory))
        if found:
            return Path(found).parent, False
    return None


def _installer(toolchain: str) -> tuple[str, list[str]]:
    """Where to run the official installer of elan on this platform, and its command."""
    if _WINDOWS:
        return "in PowerShell", [
            "Invoke-WebRequest https://elan.lean-lang.org/elan-init.ps1 -OutFile elan-init.ps1 -UseBasicParsing",
            'powershell -NoProfile -ExecutionPolicy Bypass -Command "& .\\elan-init.ps1 -NoPrompt 1 '
            f'-DefaultToolchain {toolchain}"']
    return "in a shell", ["curl https://elan.lean-lang.org/elan-init.sh -sSf | sh"]


# --- setup ------------------------------------------------------------------------------------------------------


def _stream(argv: list[str], cwd: Path, environment: dict[str, str]) -> int:
    """Run a command to its end and copy its standard output and error to standard output as they come; its exit
    status. Whatever stops the caller, also an interrupt, stops the command's process tree first."""
    process = subprocess.Popen(argv, cwd=cwd, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT)
    stream: Any = process.stdout
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""  # A carriage return that may start a CRLF line end in the next piece
    try:
        while True:
            data = stream.read1(65536)
            text = pending + decoder.decode(data, final=not data)
            pending = "\r" if data and text.endswith("\r") else ""
            text = text[:len(text) - len(pending)].replace("\r\n", "\n")
            if text:
                _write(sys.stdout, text)
            if not data:
                break
        return process.wait()
    except BaseException:
        runner._kill_tree(process)
        raise
    finally:
        stream.close()


def _obstacle(directory: Path) -> str | None:
    """Why no workspace can be installed in directory, whatever --force says: the directory or one of its parents
    exists but is not a directory, or a template file's place holds something other than a file. None otherwise, also
    when the file system cannot tell (install_workspace then reports what goes wrong)."""
    try:
        for path in (directory, *directory.parents):
            if path.is_dir():
                break
            if path.exists():
                if path == directory:
                    return f"{directory} is not a directory; remove it or name another workspace with --workspace."
                return (f"{path} is not a directory, so no workspace can be made in {directory}; name another "
                        "workspace with --workspace.")
        for name in TEMPLATE_FILES:
            path = directory / name
            if path.exists() and not path.is_file():
                return f"{path} is not a file; remove it to install the Lean workspace there."
    except OSError:
        return None
    return None


def _differing(directory: Path) -> list[str]:
    """The template files that the workspace holds with other contents: the one refusal of install_workspace that
    --force overrides."""
    found = []
    for name in TEMPLATE_FILES:
        try:
            if (directory / name).read_bytes() != _template_bytes(name):
                found.append(name)
        except OSError:  # Missing, or not a file
            pass
    return found


def _setup(arguments: argparse.Namespace) -> int:
    pinned = pinned_versions()
    directory = _workspace(arguments)
    if directory is None:
        _complain("No home directory can be determined for the workspace; name one with --workspace.")
        return 1
    lake = runner._find_lake()
    command = "lake " + " ".join(CACHE_COMMAND)
    _say(f"Lean setup for MathForge: Lean {_release(pinned)} and Mathlib {pinned['mathlib']}, "
         f"about {TOTAL_GB} GB in all")
    _say(f"  Lean toolchain {pinned['lean']}, with elan: about {TOOLCHAIN_GB} GB in {_elan_home(lake)}")
    _say(f"  Workspace, Mathlib and its prebuilt files: about {WORKSPACE_GB} GB in {directory}")
    _say(f"  Mathlib's download cache: about {DOWNLOADS_GB} GB in {_download_cache()}")
    _say("This command does not install elan and changes neither PATH nor any other setting.")
    if lake is None:
        where, lines = _installer(pinned["lean"])
        _complain(f"lake was not found {LAKE_PLACES}.")
        _complain(f"Install elan, Lean's toolchain manager, with its official installer ({where}):")
        for line in lines:
            _complain("  " + line)
        _complain(f"Then run `{PROGRAM} setup` again.")
        return 1
    git = _find_git()
    if git is None:
        _complain("git was not found on PATH or where it is usually installed; Lake needs it to download Mathlib.")
        _complain(f"Install git, then run `{PROGRAM} setup` again.")
        return 1
    obstacle = _obstacle(directory)
    if obstacle is not None:
        _complain(obstacle)
        return 1
    try:
        install_workspace(directory, force=arguments.force)
    except OSError as error:
        differing = _differing(directory) if isinstance(error, FileExistsError) and not arguments.force else []
        if differing:
            _complain(f"Files in {directory} differ from the pinned template: {', '.join(differing)}; nothing was "
                      "changed.")
            _complain(f"`{PROGRAM} setup --force` overwrites them.")
        else:
            _complain(f"The workspace could not be written in {directory}: {error.strerror or error}")
        return 1
    _say(f"The workspace files are in {directory}.")
    added = [str(lake.parent)]
    if not git[1]:
        added.append(str(git[0]))
        _say(f"git is not on PATH; lake runs with {git[0]} added to its PATH.")
    environment = dict(os.environ)
    if environment.get("PATH"):
        added.append(environment["PATH"])
    environment["PATH"] = os.pathsep.join(added)
    _say(f"Running {command} in {directory}: Lake downloads Mathlib and its prebuilt files.")
    try:
        status = _stream([str(lake), *CACHE_COMMAND], directory, environment)
    except OSError as error:
        _complain(f"lake could not be started: {error.strerror or error}")
        return 1
    if status != 0:
        _complain(f"{command} failed with exit status {status}.")
        return 1
    if not _prebuilt(directory).is_file():
        _complain(f"{command} finished, but {_prebuilt(directory)} does not exist.")
        return 1
    _say(f"Done: Mathlib {pinned['mathlib']} and its prebuilt files are in {directory}.")
    _say(f"Run `{PROGRAM} doctor` to check the installation.")
    return 0


# --- doctor -----------------------------------------------------------------------------------------------------


def _find_lean(lake: Path | None, toolchain: str) -> Path | None:
    """The lean of the pinned toolchain in elan's directory; otherwise, when lake is not one of elan's proxies, the
    lean beside lake. elan's proxies are never run: for a toolchain that is not installed they would download it."""
    name = toolchain.replace("/", "--").replace(":", "---")  # elan's directory name for the toolchain
    for home in _elan_homes(lake):
        found = shutil.which("lean", path=str(home / "toolchains" / name / "bin"))
        if found:
            return Path(found)
    if lake is not None and not _is_proxy(lake):
        found = shutil.which("lean", path=str(lake.parent))
        if found:
            return Path(found)
    return None


def _lean_version(lean: Path) -> str | None:
    """The release that `lean --version` names ("4.36.0"), or None."""
    try:
        completed = subprocess.run([str(lean), "--version"], stdin=subprocess.DEVNULL, capture_output=True,
                                   timeout=60, creationflags=subprocess.CREATE_NO_WINDOW if _WINDOWS else 0)
    except (OSError, subprocess.SubprocessError):
        return None
    found = _VERSION.search(completed.stdout.decode("utf-8", "replace"))
    return found.group(1) if found else None


def _check_lean(lake: Path | None, pinned: dict[str, str]) -> tuple[str, bool]:
    lean = _find_lean(lake, pinned["lean"])
    if lean is None:
        return f"{pinned['lean']} is not installed", False
    version = _lean_version(lean)
    if version is None:
        return f"{lean} --version gave no version", False
    return f"Lean {version}, pinned {_release(pinned)}", version == _release(pinned)


def _manifest_mathlib(path: Path) -> str | None:
    """The commit at which a lake-manifest.json pins Mathlib, "" when it names no Mathlib, None when unreadable."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        packages = manifest.get("packages", ())
    except (OSError, UnicodeDecodeError, ValueError, AttributeError):
        return None
    for package in packages if isinstance(packages, list) else ():
        if isinstance(package, dict) and package.get("name") == "mathlib":
            return str(package.get("rev", ""))
    return ""


def _check_workspace(directory: Path | None, pinned: dict[str, str]) -> tuple[str, bool]:
    if directory is None:
        return "no home directory can be determined; name one with --workspace", False
    if not directory.is_dir():
        return f"{directory} {'is not a directory' if directory.exists() else 'does not exist'}", False
    missing = [name for name in TEMPLATE_FILES if not (directory / name).is_file()]
    if missing:
        return f"{directory} has no {', '.join(missing)}", False
    try:
        toolchain = (directory / "lean-toolchain").read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return f"{directory} has an unreadable lean-toolchain", False
    if toolchain != pinned["lean"]:
        return f"{directory} pins {_short(toolchain)}, not {pinned['lean']}", False
    revision = _manifest_mathlib(directory / "lake-manifest.json")
    if revision is None:
        return f"{directory} has an unreadable lake-manifest.json", False
    if not revision:
        return f"{directory} has a lake-manifest.json without Mathlib", False
    if revision != pinned["mathlib_rev"]:
        return f"{directory} pins Mathlib at {_short(revision)}, not {pinned['mathlib_rev']}", False
    return str(directory), True


def _checked_out(package: Path) -> str | None:
    """The commit that a package's git checkout is at, when its HEAD names one (Lake checks a commit out)."""
    try:
        head = (package / ".git" / "HEAD").read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    return head if _COMMIT.fullmatch(head) else None


def _check_mathlib(directory: Path | None, pinned: dict[str, str]) -> tuple[str, bool]:
    if directory is None:
        return "no workspace", False
    package = directory / ".lake" / "packages" / "mathlib"
    if not package.is_dir():
        return f"{package} does not exist", False
    head = _checked_out(package)
    if head is not None and head != pinned["mathlib_rev"]:
        return f"checked out at {head}, pinned {pinned['mathlib_rev']}", False
    if not _prebuilt(directory).is_file():
        return f"no prebuilt files: {_prebuilt(directory)} does not exist", False
    commit = "" if head is None else f" ({head})"
    return f"{pinned['mathlib']}{commit} with prebuilt files", True


def _check_trial(directory: Path | None, timeout: float) -> tuple[str, bool]:
    report: LeanReport = check_lean(TRIAL_SOURCE, workspace=directory, timeout=timeout)
    if report.proved:
        return ("proved" if report.seconds is None else f"proved in {report.seconds:.1f} s"), True
    detail = f"not proved: {report.status} ({report.reason})"
    if report.messages:
        detail += ": " + _short(report.messages[0].text)
    return detail, False


def _skipped(names: list[str]) -> str:
    """The trial compile's line when the checks with these names are not ok: "skipped until lean and mathlib are ok"."""
    listed = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return f"skipped until {listed} {'is' if len(names) == 1 else 'are'} ok"


def _doctor(arguments: argparse.Namespace) -> int:
    pinned = pinned_versions()
    directory = _workspace(arguments)
    lake = runner._find_lake()
    failed: list[str] = []

    def line(name: str, detail: str, ok: bool) -> None:
        if not ok:
            failed.append(name)
        _say(f"{name}: {detail} ... {'ok' if ok else 'missing'}")

    line("lake", str(lake) if lake is not None else f"not found {LAKE_PLACES}", lake is not None)
    line("lean", *_check_lean(lake, pinned))
    line("workspace", *_check_workspace(directory, pinned))
    line("mathlib", *_check_mathlib(directory, pinned))
    if failed:  # The trial compile runs lake, which may download what the lines above found missing.
        line("trial compile", _skipped(failed), False)
    else:
        line("trial compile", *_check_trial(directory, arguments.timeout))
    if failed:
        _complain(f"Run `{PROGRAM} setup` to install what is missing.")
    return 1 if failed else 0


# --- check ------------------------------------------------------------------------------------------------------


def _check(arguments: argparse.Namespace) -> int:
    path = Path(arguments.file)
    try:
        with path.open("rb") as stream:  # A larger file is rejected by check_lean whatever follows.
            data = stream.read(runner.MAX_SOURCE_BYTES + 1)
    except OSError as error:
        _complain(f"{PROGRAM} check: cannot read {path}: {error.strerror or error}")
        return 2
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError as error:
        if len(data) <= runner.MAX_SOURCE_BYTES:
            _complain(f"{PROGRAM} check: {path} is not UTF-8 text (byte {error.start})")
            return 2
        source = data.decode("utf-8", "replace")  # Cut inside a character: still too large, and reported so
    report = check_lean(source, workspace=arguments.workspace, timeout=arguments.timeout)
    _write(sys.stdout, json.dumps(asdict(report), indent=2) + "\n")
    return 0 if report.proved else 1


# --- The parser -------------------------------------------------------------------------------------------------


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"not a positive number of seconds: {text!r}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM, description="Install and check the Lean toolchain that proves MathForge's results, and check "
                                  "Lean files with it.")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)
    workspace_help = "the Lean workspace (default: MATHFORGE_LEAN_WORKSPACE, otherwise a per-user cache directory)"

    setup = commands.add_parser(
        "setup", help="install the pinned Lean workspace, Mathlib and its prebuilt files",
        description=f"Install the pinned Lean workspace and run `lake exe cache get` in it, which downloads Mathlib "
                    f"and its prebuilt files (about {TOTAL_GB} GB with Lean). Needs lake (from elan) and git; "
                    "installs neither and changes no setting.")
    setup.add_argument("--workspace", type=Path, metavar="PATH", help=workspace_help)
    setup.add_argument("--force", action="store_true",
                       help="overwrite workspace files that differ from the pinned template")

    doctor = commands.add_parser(
        "doctor", help="check the Lean installation, one line per part",
        description="Check lake, the Lean toolchain, the workspace, Mathlib and, when those four are ok, one trial "
                    "compile; every line ends in ok or missing. Exit status 0 only when every line is ok.")
    doctor.add_argument("--workspace", type=Path, metavar="PATH", help=workspace_help)
    doctor.add_argument("--timeout", type=_seconds, default=DOCTOR_TIMEOUT, metavar="SECONDS",
                        help="the trial compile's time limit (default: 300)")

    check = commands.add_parser(
        "check", help="compile a Lean file and write the report as JSON",
        description="Compile a Lean file with check_lean and write its report as JSON on standard output. Compiling "
                    "a Lean source can run code from that source: the security scan rejects every construct known "
                    "to do so, but it is not a sandbox. Check only files you trust.",
        epilog="Exit status: 0 when Lean proved the file, 1 when not (also when Lean is unavailable), 2 for a usage "
               "error or a file that cannot be read.")
    check.add_argument("file", type=Path, metavar="FILE", help="the Lean source, UTF-8")
    check.add_argument("--workspace", type=Path, metavar="PATH", help=workspace_help)
    check.add_argument("--timeout", type=_seconds, default=CHECK_TIMEOUT, metavar="SECONDS",
                       help="the compile's time limit (default: 120)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line with argv (sys.argv[1:] by default) and return its exit status."""
    parser = _parser()
    try:
        arguments = parser.parse_args(argv)
    except SystemExit as stop:  # --help, or a usage error that argparse has reported
        return stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 2)
    commands = {"setup": _setup, "doctor": _doctor, "check": _check}
    try:
        return commands[arguments.command](arguments)
    except KeyboardInterrupt:
        _complain("Interrupted.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
