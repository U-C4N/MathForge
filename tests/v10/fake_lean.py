"""A deterministic stand-in for `lean --json <file>`, built from the real compiler records (v0.10, Lean bridge).

Run as `python fake_lean.py [flags...] <file>`: the last argument is the source file that mathforge.formal.runner
wrote. The first line of the file that starts with "-- fake: <case>" chooses the behaviour; a file without one behaves
as "ok". The messages are the real ones of tests/v10/data/lean_messages.jsonl, moved to the line of the file's first
theorem, and the audit message is written the way the runner's footer makes Lean write it: with the footer's nonce,
on the footer's first line, one "theorem" line per theorem, one "axiom" line per axiom that the file declares and a
final "end" line. Theorem and axiom names are read from the file's "theorem", "lemma" and "axiom" lines, which only a
fake may do.

Every call first appends one JSON line to the file that FAKE_LEAN_LOG names, if it is set: the process id, the
arguments, the working directory, the case, the file's path and its bytes (base64), and LEAN_PATH, so that tests see
what was compiled and how. The module also serves the tests as a library (process_running).
"""

import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

RECORDS = Path(__file__).resolve().parent / "data" / "lean_messages.jsonl"
CASE = re.compile(r"^-- fake: (\S+)", re.MULTILINE)
NONCE = re.compile(r'mfNonce := "([0-9a-f]{16})"')
THEOREM = re.compile(r"^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([^\s:(\[{]+)",
                     re.MULTILINE)
AXIOM = re.compile(r"^\s*(private\s+)?axiom\s+([^\s:(\[{]+)", re.MULTILINE)
FOOTER_START = "run_cmd"
STANDARD = ["propext"]


def process_running(pid):
    """Whether a process with this id is still running (Windows: GetExitCodeProcess; POSIX: signal 0)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # A child that has exited but was not reaped is not running.
        finished, _ = os.waitpid(pid, os.WNOHANG)
        return finished == 0
    except ChildProcessError:
        return True


def recorded(case, index, path, workspace):
    """Message `index` of a recorded case, with the local paths of this call in place of the placeholders."""
    for line in RECORDS.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["case"] == case:
            message = json.loads(record["stdout"][index])
            for key, value in message.items():
                if isinstance(value, str):
                    message[key] = (value.replace("{file}", path).replace("{workspace}", workspace)
                                    .replace("{toolchain}", workspace + "\\toolchain"))
            return message
    raise KeyError(case)


def at_line(message, line):
    message["pos"] = dict(message["pos"], line=line)
    if isinstance(message.get("endPos"), dict):
        message["endPos"] = dict(message["endPos"], line=line)
    return message


def information(text, line, path):
    return {"caption": "", "data": text, "endPos": {"column": 7, "line": line}, "fileName": path, "isSilent": False,
            "keepFullRange": False, "kind": "[anonymous]", "pos": {"column": 0, "line": line},
            "severity": "information"}


def audit(nonce, entries, *, axioms=(), end=True, count=None):
    """The text of the footer's message: one line per (name, internal, axioms) entry, one per declared axiom, then
    the end line, which counts the others."""
    lines = [f"MFAUDIT {nonce} theorem " + json.dumps([name, internal, used], ensure_ascii=False,
                                                      separators=(",", ":"))
             for name, internal, used in entries]
    lines += [f"MFAUDIT {nonce} axiom " + json.dumps(name, ensure_ascii=False) for name in axioms]
    if end:
        lines.append(f"MFAUDIT {nonce} end {len(lines) if count is None else count}")
    return "\n".join(lines)


def emit(messages):
    for message in messages:
        sys.stdout.buffer.write(json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")
    sys.stdout.buffer.flush()


def log(entry):
    """Append one line to the log. Appending is not atomic on Windows (the C runtime seeks to the end, then writes),
    so two fake compilers that log at once take turns through a lock file."""
    target = os.environ.get("FAKE_LEAN_LOG")
    if not target:
        return
    lock = target + ".lock"
    deadline = time.monotonic() + 30.0
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.01)
    try:
        with open(target, "ab") as handle:
            handle.write(json.dumps(entry).encode("utf-8") + b"\n")
    finally:
        os.remove(lock)


def main(argv):
    path = argv[-1]
    data = Path(path).read_bytes()
    text = data.decode("utf-8")
    lines = text.split("\n")
    chosen = CASE.search(text)
    case = chosen.group(1) if chosen else "ok"
    log({"pid": os.getpid(), "argv": argv, "cwd": os.getcwd(), "case": case, "path": path,
         "data": base64.b64encode(data).decode("ascii"), "lean_path": os.environ.get("LEAN_PATH")})
    footer = max((number for number, line in enumerate(lines, 1) if line == FOOTER_START), default=None)
    nonce = NONCE.search(text)
    nonce = nonce.group(1) if nonce else None
    before = "\n".join(lines[:footer - 1]) if footer else text
    names = THEOREM.findall(before)
    module = "«" + Path(path).parent.name + "»." + Path(path).stem  # Lean names private constants after the module.
    declared = [f"_private.{module}.0.{name}" if private else name for private, name in AXIOM.findall(before)]
    first = [number for number, line in enumerate(lines, 1) if THEOREM.match(line)]
    first = first[0] if first else 1
    workspace = os.getcwd()

    def report(entries, axioms=(), **options):
        if footer is None or nonce is None:
            return []
        return [information(audit(nonce, entries, axioms=[*declared, *axioms], **options), footer, path)]

    clean = [(name, False, list(STANDARD)) for name in names]
    if case == "hang":
        time.sleep(60)
        return 0
    if case == "tree":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        log({"grandchild": child.pid})
        time.sleep(60)
        return 0
    if case == "overflow":
        chunk = b"x" * 1023 + b"\n"
        for _ in range(9 * 1024):
            sys.stdout.buffer.write(chunk)
        sys.stdout.buffer.flush()
        time.sleep(60)
        return 0
    if case == "slow":
        time.sleep(1.5)
        case = "ok"
    if case == "ok":
        emit(report(clean))
        return 0
    if case == "noaxioms":
        emit(report([(name, False, []) for name in names]))
        return 0
    if case == "sorry":
        emit([at_line(recorded("sorry", 0, path, workspace), first)]
             + report([(name, False, ["sorryAx"]) for name in names]))
        return 0
    if case == "sorry_elsewhere":  # A sorry outside the theorems (an example): only the warning tells.
        emit([at_line(recorded("sorry", 0, path, workspace), first)] + report(clean))
        return 0
    if case == "native":  # native_decide declares an axiom of its own for each use.
        native = [f"{name}._native.native_decide.ax_1_1" for name in names]
        emit(report([(name, False, [axiom]) for name, axiom in zip(names, native)], native))
        return 0
    if case == "error":
        emit([at_line(recorded("error", 0, path, workspace), first)]
             + report([(name, False, ["propext", "sorryAx"]) for name in names]))
        return 1
    if case == "kernel":
        emit([at_line(recorded("kernel", 0, path, workspace), first)] + report(clean[1:], names[:1]))
        return 1  # Lean adds the rejected theorem as an axiom.
    if case == "mixed":
        theorem_lines = [number for number, line in enumerate(lines, 1) if THEOREM.match(line)]
        entries = [(name, False, ["propext", "sorryAx"] if index == 1 else ["propext"])
                   for index, name in enumerate(names)]
        emit([at_line(recorded("two", 0, path, workspace), theorem_lines[1])] + report(entries))
        return 1
    if case == "silent":
        return 0
    if case == "truncated":
        emit(report(clean, end=False))
        return 0
    if case == "forged":
        other = "f" * 16 if nonce != "f" * 16 else "e" * 16
        emit([information(audit(other, clean), first, path)])
        return 0
    if case == "wrong_nonce":  # On the footer's line, but with another nonce
        other = "f" * 16 if nonce != "f" * 16 else "e" * 16
        emit([information(audit(other, clean), footer or 1, path)])
        return 0
    if case == "early":
        emit([information(audit(nonce, clean), first, path)])
        return 0
    if case == "duplicate":
        emit(report(clean) + report(clean))
        return 0
    if case == "miscount":
        emit(report(clean, count=len(clean) + 1))
        return 0
    if case == "malformed":
        entries = report(clean)
        if entries:
            entries[0]["data"] = entries[0]["data"].replace("theorem [", "theorem [[", 1)
        emit(entries)
        return 0
    if case == "axiom_twice":
        emit(report(clean, ["cheat", "cheat"]))
        return 0
    if case == "file_axiom":  # An axiom that no theorem uses, as when only a def or an example rests on it
        emit(report(clean, ["cheat"]))
        return 0
    if case == "unprefixed":
        entries = report(clean)
        if entries:
            entries[0]["data"] = "note: audit follows\n" + entries[0]["data"]
        emit(entries)
        return 0
    if case == "hidden":
        emit(report(clean + [(names[0] + "._proof_1", True, ["cheat", "propext"])], ["cheat"]))
        return 0
    if case == "internal":
        emit(report(clean + [(names[0] + "._simp_1_1", True, ["propext"])]))
        return 0
    if case == "private_axiom":  # Lean names a private axiom after the module, which the file's path gives.
        emit(report([(name, False, ["_private." + module + ".0.cheat"]) for name in names],
                    ["_private." + module + ".0.cheat"]))
        return 0
    if case == "flood":
        severities = ("information", "warning", "error")
        messages = [dict(information(f"message {index}", first, path), severity=severities[index % 3])
                    for index in range(300)]
        messages[2]["data"] = f"{workspace} and {path} " + "x" * 10_000  # The first error
        emit(messages + report(clean))
        return 1
    if case == "endpos":
        missing = at_line(recorded("warning", 0, path, workspace), first)
        del missing["endPos"]
        emit([at_line(recorded("unclosed_comment", 0, path, workspace), first), missing] + report(clean))
        return 1
    if case == "garbage":
        sys.stdout.buffer.write(b"this is not JSON\n{\"truncated\": \n")
        sys.stdout.buffer.flush()
        sys.stderr.buffer.write(b"INTERNAL PANIC: out of memory\n")
        sys.stderr.buffer.flush()
        return 1
    if case == "exit":
        emit(report(clean))
        return 3
    raise SystemExit(f"fake_lean: unknown case {case!r}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
