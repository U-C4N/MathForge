"""Checking Lean sources: the toolchain, the security scan, the compile and the axiom audit.

This module decides whether MathForge may say "Lean proved it", and every doubt resolves to "not proved". A report
is proved only when all of these hold: the compiler exited with status 0 and reported no error; the trusted audit
arrived complete; the file defines at least one theorem; no "declaration uses sorry" warning was reported; every
theorem of the file, including the internal ones that the report does not list, depends on no axiom outside
STANDARD_AXIOMS; and the file declares no axiom (a def or an example may rest on one that no theorem uses). Anything
else is not proved, with the first reason of REASONS that applies.

The scan. scan_source runs before anything is written or executed. Comments and string literals are not skipped:
skipping them safely would need a full Lean lexer, and a wrong skip would hide working code. Instead every keyword is
read on its own wherever it stands, so a keyword inside a comment or a string can only add tokens, never hide a later
one. The text is first normalized where Lean's lexer separates tokens that the name pattern would join: number
literals ("0b1run_cmd", "1e5run_cmd") and character literals ('a'run_cmd) follow Lean's grammar, and the guillemets
that quote Lean names stay as separators ("run_cmd«Lean»" is two words), except where they touch a dot inside a
dotted name. A guillemet-quoted name that holds a comment mark is rejected, since it would hide text from the rules.
The rules reject compile-time code execution (# commands other than ALLOWED_HASH_COMMANDS; the words of
FORBIDDEN_WORDS, words ending with CODE_WORDS or MACRO_WORDS, FORBIDDEN_TOKENS, CLAUSE_WORDS, FORBIDDEN_PREFIXES and
FORBIDDEN_SUBSTRING), Lean's effect monads and the Mathlib structures and options that carry meta code (META_MONADS,
META_CODE_NAMES, a "config :=" next to linarith), Lean's own namespaces (META_ROOTS, also after SCOPE_KEYWORDS),
imports outside ALLOWED_IMPORT_ROOTS, options outside ALLOWED_OPTIONS (debug.skipKernelTC turns the kernel check off)
and attributes outside ALLOWED_ATTRIBUTES; the token is the first match in the text. Words are matched as Lean reads
identifiers: a component starts with an ASCII letter, "_" or one of Lean's letter-like characters and continues with
those, digits, "'", "!", "?" and subscripts; a dot joins two components into one dotted name. A word scan cannot
prove that no code runs, given everything Mathlib offers; it rejects every route that is known, and the audit below
does not trust the scan.

The audit. Theorem names are never read from the source. check_lean appends a footer that makes Lean itself list
every theorem of the file with its axioms, and every axiom that the file declares, in one information message: each
line starts with "MFAUDIT <nonce>", the nonce is fresh for every call, and the last line gives the number of the
other lines. Only a message at or after the footer's first line that carries the nonce is read, and only if it is
the one message anywhere that carries it. The footer names everything it uses with _root_ so that an open namespace
or a definition of the source cannot capture a name, builds its text from plain functions rather than notation or
instances, and lists private theorems under the name their author gave them. Theorems whose names are internal
details (A.b._simp_1_1, A.proof_1) are audited but not listed. A theorem that the kernel rejected is not listed (Lean
adds it as an axiom, after an error): a caller treats a missing name as not proved. The footer's message never
appears among the report's messages.

The footer needs Lean.Elab.Command. A source whose header does not import Mathlib gets the line
"import Lean.Elab.Command" before its first line (so a source that starts with "module" or "prelude" and does not
import Mathlib fails to compile); every reported position is still relative to the submitted source: lines are
1-based, columns 0-based (in characters), and a position inside the footer is moved to the end of the source.

The compile. find_toolchain needs lake (on PATH, in $ELAN_HOME/bin or in ~/.elan/bin) and a workspace with
lakefile.toml and .lake/packages/mathlib; one `lake env` there gives the lean executable and its search paths, and the
result is kept for the rest of the process. A compile then calls lean directly, which saves the three seconds that
lake costs per call: <LEAN> --json -DautoImplicit=false -DmaxSynthPendingDepth=3 -DmaxErrors=0 --memory=<memory_mb>
<file>, in the workspace directory. maxErrors=0 lifts Lean's limit of 100 errors: at the 101st Lean exits before the
audit footer runs, and every theorem of the source, the proved ones too, would go unaudited (Lean's reporting reads
the option from the command line, and ALLOWED_OPTIONS does not let a source set it). The source is written as UTF-8
without a byte order mark and with LF line ends to a file of its own, mf_*.lean, under <workspace>/.mathforge-check/
(a leading byte order mark is dropped), which is removed afterwards, also after a time-out, an error or an
interrupt. A process that is killed during a compile cannot remove its file, so every compile first removes the
regular files of that folder named like its own whose modification time is more than STALE_SECONDS (a day) ago; it
ignores every error there and touches nothing else. The output is read without deadlock and capped at
MAX_OUTPUT_BYTES; a time-out, a larger output or an exception in the caller (KeyboardInterrupt) stops the whole
process tree, and so does a lake env that exceeds its time limit.
Message texts name the workspace, the source file and the toolchain as <workspace>, <source> and <toolchain>.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import locale
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any

from .workspace import default_workspace, pinned_versions

STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
MAX_SOURCE_BYTES = 262_144
MAX_MESSAGES = 100             # messages in a report: errors first, then warnings, then information
MAX_MESSAGE_CHARS = 4_000      # characters of one message's text; a longer text is cut and ends with " […]"
MAX_OUTPUT_BYTES = 8 * 1024 * 1024  # stdout and stderr together; the compiler is stopped beyond this
STATUSES = ("ok", "error", "rejected", "unavailable", "timeout")
REASONS = ("source_too_large", "unsafe_source:", "no_toolchain", "timeout", "compile_error", "axiom_audit_failed",
           "no_theorem", "sorry", "nonstandard_axiom:")  # In order: the first that applies is the report's reason.

# The scan's rule tables, in rule order.
ALLOWED_HASH_COMMANDS = ("#check", "#print", "#synth", "#reduce")                       # rule 1
FORBIDDEN_WORDS = ("run_cmd", "run_elab", "run_meta", "run_tac", "by_elab", "initialize", "builtin_initialize",
                   "elab", "elab_rules", "macro", "macro_rules", "syntax", "declare_syntax_cat", "notation",
                   "infix", "infixl", "infixr", "prefix", "postfix", "simproc", "dsimproc", "simproc_decl",
                   "dsimproc_decl", "extern", "implemented_by", "include_str", "unsafe",
                   "notation3", "binder_predicate", "test_extern", "idbg", "polyrith", "add_aesop_rules",
                   "cbv_simproc", "cbv_simproc_decl", "cbv_simproc_pattern", "grind_propagator",
                   "def_eval_config_item", "elab_stx_quot", "set_library_suggestions", "leading_parser",
                   "trailing_parser", "by_elabq", "run_tacq")                             # rule 2, whole words
CODE_WORDS = ("run_cmd", "run_elab", "run_meta", "run_tac", "by_elab", "initialize", "elab", "elab_rules", "simproc",
              "dsimproc", "simproc_decl", "dsimproc_decl", "include_str", "test_extern", "idbg", "add_aesop_rules",
              "cbv_simproc", "cbv_simproc_decl", "grind_propagator", "set_library_suggestions", "by_elabq",
              "run_tacq")                                                                 # rule 2, word ends
MACRO_WORDS = ("macro", "macro_rules")              # rule 2: word ends, but not the word itself after a dot (Foo.macro)
FORBIDDEN_TOKENS = ("eval%",)                                                             # rule 2, anywhere
CLAUSE_WORDS = ("add",)                         # rule 2, after "(": an aesop clause that adds rules, which may be code
FORBIDDEN_PREFIXES = ("register_", "declare_", "builtin_")                                # rule 2, any component
FORBIDDEN_SUBSTRING = "unsafe"                                                            # rule 2, any case
META_MONADS = ("IO", "BaseIO", "EIO", "MetaM", "TacticM", "TermElabM", "CommandElabM", "CoreM", "SimpM",
               "MacroM")                                                                  # rule 3
META_CODE_NAMES = ("LinarithConfig", "Preprocessor", "GlobalPreprocessor", "GlobalBranchingPreprocessor",
                   "CertificateOracle", "discharger", "preprocessors", "oracle", "ForwardExt", "NormNumExt",
                   "PositivityExt", "BareissExt", "PolynomialExt", "RuleTac", "SingleRuleTac", "TacGen", "AtomM",
                   "Delab", "Delaborator", "Unexpander", "Simproc", "DSimproc")           # rule 3
CONFIG_TACTIC = "linarith"  # rule 3: its "config :=" is run as code; also nlinarith, linarith! and linarith?
META_ROOTS = ("Lean", "Elab", "Meta", "Qq", "ProofWidgets", "Lake", "System")             # rule 4
SCOPE_KEYWORDS = ("open", "export", "namespace", "with_weak_namespace", "scoped")        # rule 4 (b), word ends
ALLOWED_IMPORT_ROOTS = ("Mathlib", "Batteries", "Aesop", "Std", "Init")                   # rule 5
ALLOWED_OPTIONS = ("maxHeartbeats", "maxRecDepth", "maxSynthPendingDepth", "autoImplicit", "relaxedAutoImplicit",
                   "exponentiation.threshold", "synthInstance.", "pp.", "linter.", "trace.")  # rule 6; "x." = prefix
ALLOWED_ATTRIBUTES = ("simp", "norm_cast", "push_cast", "ext", "reducible", "irreducible", "semireducible",
                      "instance", "default_instance", "inline", "noinline", "specialize", "match_pattern", "coe",
                      "nolint", "deprecated", "inherit_doc", "symm", "refl", "trans", "congr", "gcongr", "mono",
                      "field_simps", "zify_simps", "qify_simps", "rify_simps", "nontriviality",
                      "induction_eliminator", "cases_eliminator", "elab_as_elim", "mk_iff", "grind",
                      "expose")                                                           # rule 7

CHECK_DIRECTORY = ".mathforge-check"
COMPILER_FLAGS = ("--json", "-DautoImplicit=false", "-DmaxSynthPendingDepth=3", "-DmaxErrors=0")
STALE_SECONDS = 86_400  # a source file in CHECK_DIRECTORY older than this was left by a process that was killed
_SOURCE_PREFIX = "mf_"
_SOURCE_SUFFIX = ".lean"
FOOTER_IMPORT = "import Lean.Elab.Command"
_TRUNCATED = " […]"
_WINDOWS = os.name == "nt"
_SEVERITIES = ("error", "warning", "information")
_LAKE_TIMEOUT = 120.0
_WAIT_SLICE = 3600.0  # the longest single wait; Windows counts a wait in 32-bit milliseconds

# Lean's identifier characters (Init/Meta/Defs.lean: isLetterLike, isSubScriptAlnum, isIdFirst, isIdRest).
_LETTER_LIKE = ("\u03b1-\u03ba\u03bc-\u03c9\u0391-\u039f\u03a1\u03a2\u03a4-\u03a9\u03ca-\u03fb\u1f00-\u1ffe"
                "\u2100-\u214f\U0001d49c-\U0001d59f\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u00ff\u0100-\u017f")
_SUBSCRIPTS = "\u2080-\u2089\u2090-\u209c\u1d62-\u1d6a\u2c7c"
_FIRST = "A-Za-z_" + _LETTER_LIKE
_REST = _FIRST + "0-9'!?" + _SUBSCRIPTS
_COMPONENT = f"[{_FIRST}][{_REST}]*"
_NAME = re.compile(f"{_COMPONENT}(?:\\.{_COMPONENT})*")
_HASH_COMMAND = re.compile(f"#[{_FIRST}][{_REST}]*")
_FIRST_CHARACTER = re.compile(f"[{_FIRST}]")
_REST_CHARACTER = re.compile(f"[{_REST}]")
_SEPARATORS = " \t\r\n«»"  # what the scan skips after a keyword; guillemets stay in the text as separators
_SEQUENCE_PUNCTUATION = ("(", ")", ",", "[", "]", "→", "->")
_COMMENT_MARK = re.compile(r"/-|-/")
_ANY_COMMENT_MARK = re.compile(r"--|/-|-/")
_CHARACTER_QUOTE = "\x01"  # what the quotes of a character literal become in the scanned text
_SPECIAL = re.compile(r"[«»'0-9]")
_ATTRIBUTE_KINDS = ("local", "scoped")
_ATTRIBUTE_PUNCTUATION = re.compile(r"[\[(){},]")


@dataclass(frozen=True)
class Toolchain:
    workspace: Path
    command: tuple[str, ...]                    # the command that compiles a source once its path is appended
    environment: tuple[tuple[str, str], ...]    # variables added to the environment of the compiler
    description: str                            # "Lean 4.36.0, Mathlib v4.36.0"


@dataclass(frozen=True)
class LeanMessage:
    severity: str                 # "error" | "warning" | "information"
    line: int                     # 1-based, in the submitted source
    column: int                   # 0-based
    end_line: int | None
    end_column: int | None
    text: str


@dataclass(frozen=True)
class TheoremAudit:
    name: str                     # the name the author gave, with its namespace; private theorems too
    axioms: tuple[str, ...]       # sorted
    proved: bool                  # set(axioms) <= STANDARD_AXIOMS


@dataclass(frozen=True)
class LeanReport:
    status: str                   # one of STATUSES
    proved: bool                  # see the module's documentation
    reason: str                   # "" when proved; otherwise the first reason of REASONS that applies
    messages: tuple[LeanMessage, ...]
    theorems: tuple[TheoremAudit, ...]   # the theorems that the file defines, sorted by name
    seconds: float | None         # the compile's wall time; None when nothing was compiled
    toolchain: str                # Toolchain.description, "custom command", or "" when no toolchain was used

    def theorem(self, name: str) -> TheoremAudit | None:
        for audit in self.theorems:
            if audit.name == name:
                return audit
        return None


# --- The scan ---------------------------------------------------------------------------------------------------


def _components(match: re.Match[str]) -> list[tuple[int, str]]:
    """(start, text) of each component of a dotted name."""
    found = []
    start = match.start()
    for part in match.group().split("."):
        found.append((start, part))
        start += len(part) + 1
    return found


def _is_digit(character: str) -> bool:
    return "0" <= character <= "9"


def _is_hex(character: str) -> bool:
    return _is_digit(character) or "a" <= character <= "f" or "A" <= character <= "F"


def _digits(text: str, index: int, accept: Callable[[str], bool], need: bool) -> int:
    """Lean's takeDigitsFn: digits with "_" between them; the index where the literal stops or Lean reports an
    error, which is where Lean starts its next token either way."""
    while index < len(text):
        if text[index] == "_":
            need = True
        elif accept(text[index]):
            need = False
        else:
            break
        index += 1
    return index


def _number_end(text: str, start: int) -> int:
    """Where Lean's next token starts after the number literal at start (Lean/Parser/Basic.lean, numberFnAux): the end
    of the literal, or the position at which Lean reports an error and resumes reading."""
    if text.startswith(("0b", "0B"), start):
        return _digits(text, start + 2, lambda character: character in "01", True)
    if text.startswith(("0o", "0O"), start):
        return _digits(text, start + 2, lambda character: "0" <= character <= "7", True)
    if text.startswith(("0x", "0X"), start):
        return _digits(text, start + 2, _is_hex, True)
    index = _digits(text, start + 1, _is_digit, False)
    if text.startswith("..", index) or not text.startswith((".", "e", "E"), index):
        return index
    bare = False
    if text.startswith(".", index):
        index += 1
        if index < len(text) and _is_digit(text[index]):
            index = _digits(text, index, _is_digit, False)
        else:
            bare = True
    if text.startswith(("e", "E"), index):
        exponent = index + 1 + text.startswith(("+", "-"), index + 1)
        if exponent < len(text) and _is_digit(text[exponent]):
            return _digits(text, exponent, _is_digit, False)
        return index  # "missing exponent digits": Lean resumes at the "e"
    if bare and index < len(text) and (_FIRST_CHARACTER.match(text[index]) or text[index] == "«"):
        return start + 1  # An error at the literal's start: Lean resumes one character later
    return index


def _character_end(text: str, start: int) -> tuple[int, bool]:
    """(where Lean's next token starts, whether the literal closed) after the character literal at start
    (charLitFnAux and quotedCharCoreFn); a malformed literal ends where Lean reports the error and resumes."""
    index = start + 1
    if index >= len(text):
        return len(text), False
    if text[index] == "\\":
        index += 1
        if index >= len(text):
            return index, False
        if text[index] in "\\\"'rnt":
            index += 1
        elif text[index] in "xu":
            for _ in range(2 if text[index] == "x" else 4):
                index += 1
                if index >= len(text) or not _is_hex(text[index]):
                    return index, False
            index += 1
        else:
            return index, False  # an invalid escape
    else:
        index += 1
    if index < len(text) and text[index] == "'":
        return index + 1, True
    return min(index + 1, len(text)), False  # "missing end of character literal", reported after that character


def _short(text: str) -> str:
    text = text.split("\n", 1)[0]
    return text if len(text) <= 40 else text[:39] + "…"


def _identifier_after(segment: str, inside: bool) -> bool:
    """Whether Lean is inside an identifier after reading segment (text without digits, quotes or guillemets), given
    whether it was before: an identifier starts at a letter or "_" and continues through _REST; "!", "?" and
    subscripts outside an identifier are symbols."""
    start = len(segment)
    while start > 0 and _REST_CHARACTER.match(segment[start - 1]):
        start -= 1
    if start == len(segment):
        return inside and not segment
    if start == 0 and inside:
        return True
    return _FIRST_CHARACTER.search(segment, start) is not None


def _normalize(source: str) -> tuple[str, tuple[int, str] | None]:
    """The text the rules read, and the first guillemet-quoted name that hides a comment mark (position, token).

    Where Lean's lexer separates tokens that the scan's name pattern would join, the text separates them too: a
    number literal, which Lean ends where its grammar ends ("0b1" before "set_option", "1e5" before "run_cmd"), is
    followed by a space; the quotes of a character literal ('a') become _CHARACTER_QUOTE; and a guillemet stays as a
    separator, except that one touching a dot that joins two name components is dropped ("«Lean».Elab" is the dotted
    name Lean.Elab, and "Lean.«1»" becomes Lean._1). Nothing else changes, also inside comments and strings, so that
    every keyword and comment mark of the source is still in the text.
    """
    closers = [match.start() for match in re.finditer("»", source)]
    marks = [match.start() for match in _ANY_COMMENT_MARK.finditer(source)]
    pieces: list[str] = []
    size = 0
    last = ""  # the text's last character
    inside = False  # whether Lean is inside an identifier
    hidden: tuple[int, str] | None = None
    index = 0
    while index < len(source):
        special = _SPECIAL.search(source, index)
        stop = len(source) if special is None else special.start()
        if stop > index:
            segment = source[index:stop]
            pieces.append(segment)
            size += len(segment)
            last = segment[-1]
            inside = _identifier_after(segment, inside)
        if special is None:
            break
        index = stop
        character = source[index]
        if character in "'0123456789" and inside:
            piece, index = character, index + 1
        elif character == "«":
            closer = bisect.bisect_left(closers, index)
            if hidden is None and closer < len(closers):
                mark = bisect.bisect_right(marks, index)
                if mark < len(marks) and marks[mark] + 2 <= closers[closer]:
                    hidden = (size, _short(source[index:closers[closer] + 1]))
            if last == ".":
                following = source[index + 1:index + 2]
                piece = "" if following and _FIRST_CHARACTER.match(following) else "_"
                inside = True
            else:
                piece, inside = "«", False
            index += 1
        elif character == "»":
            joined = (source.startswith(".", index + 1) and index + 2 < len(source)
                      and (_FIRST_CHARACTER.match(source[index + 2]) is not None or source[index + 2] == "«"))
            piece, index, inside = ("" if joined else "»"), index + 1, False
        elif character == "'":
            if source.startswith("''", index):
                piece, index = "'", index + 1
            else:
                end, closed = _character_end(source, index)
                piece = _CHARACTER_QUOTE + source[index + 1:end - 1 if closed else end]
                piece += _CHARACTER_QUOTE if closed else ""
                index = end
            inside = False
        else:
            end = _number_end(source, index)
            piece, index, inside = source[index:end] + " ", end, False
        if piece:
            pieces.append(piece)
            size += len(piece)
            last = piece[-1]
    return "".join(pieces), hidden


class _Scan:
    """The normalized text of one scan, with the indexes that let every rule read it in linear time."""

    def __init__(self, text: str):
        self.text = text
        self.names = list(_NAME.finditer(text))
        self.newlines = [match.start() for match in re.finditer("\n", text)]
        self.block_ends: dict[int, int] = {}
        self.skips: dict[tuple[int, bool], int] = {}
        self.walks: dict[int, tuple[int, str] | None] = {}
        self.closing: dict[int, int] = {}
        stack: list[int] = []
        for match in re.finditer(r"[\[\]]", text):
            if match.group() == "[":
                stack.append(match.start())
            elif stack:
                self.closing[stack.pop()] = match.start()
        self.bad_marks = [match.start() for match in re.finditer(f"[\"«»{_CHARACTER_QUOTE}]|--|/-|-/", text)]

    def line_end(self, index: int) -> int:
        following = bisect.bisect_left(self.newlines, index)
        return self.newlines[following] + 1 if following < len(self.newlines) else len(self.text)

    def block_end(self, start: int) -> int:
        """The index after the block comment that opens at start ("/-"), read as Lean's finishCommentBlock reads it:
        from left to right, two characters at a time when they form "/-" or "-/"; comments nest; the end if
        unclosed. Every comment's end is computed once, so that the scan stays linear."""
        known = self.block_ends.get(start)
        if known is not None:
            return known
        pending = [start]
        index = start + 2
        while pending:
            mark = _COMMENT_MARK.search(self.text, index)
            if mark is None:
                for opener in pending:
                    self.block_ends[opener] = len(self.text)
                break
            if mark.group() == "-/":
                self.block_ends[pending.pop()] = mark.end()
                index = mark.end()
            elif mark.start() in self.block_ends:
                index = self.block_ends[mark.start()]
            else:
                pending.append(mark.start())
                index = mark.end()
        return self.block_ends[start]

    def skip(self, index: int, sequence: bool = False) -> int:
        """The index of the next token after index: separators, line and block comments and, in a sequence of names,
        _SEQUENCE_PUNCTUATION are skipped."""
        key = (index, sequence)
        known = self.skips.get(key)
        if known is not None:
            return known
        text = self.text
        while index < len(text):
            character = text[index]
            if character in _SEPARATORS:
                index += 1
            elif text.startswith("--", index):
                index = self.line_end(index)
            elif text.startswith("/-", index):
                index = self.block_end(index)
            elif sequence and text.startswith(_SEQUENCE_PUNCTUATION, index):
                index += 2 if text.startswith("->", index) else 1
            else:
                break
        self.skips[key] = index
        return index

    def keywords(self, words: tuple[str, ...], word_end: bool = False) -> list[re.Match[str]]:
        """The names that are one of words; with word_end also those whose last component ends with one (what Lean
        reads after a malformed literal or escape before it, where it resumes reading in the middle of a word)."""
        return [match for match in self.names
                if match.group() in words or (word_end and match.group().rpartition(".")[2].endswith(words))]

    def walk(self, index: int) -> tuple[int, str] | None:
        """The first component of META_ROOTS in the sequence of names from index: names, whitespace, comments and
        _SEQUENCE_PUNCTUATION continue it. Each position's answer is kept, so every sequence is read once."""
        chain = []
        result = None
        while True:
            if index in self.walks:
                result = self.walks[index]
                break
            chain.append(index)
            following = _NAME.match(self.text, self.skip(index, sequence=True))
            if following is None:
                break
            result = next(((start, part) for start, part in _components(following) if part in META_ROOTS), None)
            if result is not None:
                break
            index = following.end()
        for position in chain:
            self.walks[position] = result
        return result

    def name_at(self, index: int) -> str:
        following = _NAME.match(self.text, index)
        return following.group() if following else ""

    def bad_mark(self, start: int, end: int) -> tuple[int, str] | None:
        """The first string quote, guillemet, character literal quote or comment mark between start and end."""
        found = bisect.bisect_left(self.bad_marks, start)
        if found < len(self.bad_marks) and self.bad_marks[found] < end:
            position = self.bad_marks[found]
            mark = self.text[position]
            if mark in "-/":
                mark = self.text[position:position + 2]
            return position, "'" if mark == _CHARACTER_QUOTE else mark
        return None

    def attribute_names(self, start: int, end: int) -> list[tuple[int, str]]:
        """(position, name) of each attribute between the brackets start and end: top-level commas separate the
        attributes, nested brackets are skipped, and an attribute's name follows an optional "-" and the kinds local
        and scoped. An attribute that does not start with a name cannot be parsed by Lean and is left out."""
        text = self.text
        pieces = []
        piece = start
        depth = 0
        index = start
        while True:
            found = _ATTRIBUTE_PUNCTUATION.search(text, index, end)
            if found is None:
                break
            character = found.group()
            index = found.end()
            if character == "[":
                index = self.closing.get(found.start(), len(text)) + 1
                if index > end:
                    break
            elif character in "({":
                depth += 1
            elif character in ")}":
                depth = max(depth - 1, 0)
            elif depth == 0:
                pieces.append((piece, found.start()))
                piece = index
        pieces.append((piece, end))
        names = []
        for piece_start, piece_end in pieces:
            index = piece_start
            while True:
                index = self.skip(index)
                if text.startswith("-", index):
                    index = self.skip(index + 1)
                name = _NAME.match(text, index, piece_end)
                if name is None:
                    break
                if name.group() not in _ATTRIBUTE_KINDS:
                    names.append((name.start(), name.group()))
                    break
                index = name.end()
        return names


def _rule_hash_commands(scan: _Scan) -> tuple[int, str] | None:
    for match in _HASH_COMMAND.finditer(scan.text):
        if match.group() not in ALLOWED_HASH_COMMANDS:
            return match.start(), match.group()
    return None


def _rule_words(scan: _Scan) -> tuple[int, str] | None:
    found = [(index, token) for token in FORBIDDEN_TOKENS for index in [scan.text.find(token)] if index >= 0]
    for parenthesis in re.finditer(r"\(", scan.text):
        clause = scan.name_at(scan.skip(parenthesis.end()))
        if clause in CLAUSE_WORDS:
            found.append((parenthesis.start(), "(" + clause))
            break
    for match in scan.names:
        parts = _components(match)
        hits = [parts[0]] if len(parts) == 1 and parts[0][1] in FORBIDDEN_WORDS else []
        hits += [(start, part) for start, part in parts
                 if part.startswith(FORBIDDEN_PREFIXES) or FORBIDDEN_SUBSTRING in part.lower()]
        last = parts[-1][1]
        if last.endswith(CODE_WORDS) or (last.endswith(MACRO_WORDS) and last not in MACRO_WORDS):
            hits.append(parts[-1])
        if hits:
            found.append(min(hits))
            break
    return min(found) if found else None


_META_NAMES = frozenset(META_MONADS) | frozenset(META_CODE_NAMES)


def _rule_meta_names(scan: _Scan) -> tuple[int, str] | None:
    found = []
    for match in scan.names:
        hit = next(((start, part) for start, part in _components(match) if part in _META_NAMES), None)
        if hit is not None:
            found.append(hit)
            break
    if any(match.group().rpartition(".")[2].rstrip("!?").endswith(CONFIG_TACTIC) for match in scan.names):
        for match in scan.keywords(("config",)):  # linarith evaluates its whole config, discharger included
            if scan.text.startswith(":=", scan.skip(match.end())):
                found.append((match.start(), f"{CONFIG_TACTIC} config"))
                break
    return min(found) if found else None


def _rule_meta_roots(scan: _Scan) -> tuple[int, str] | None:
    found: list[tuple[int, str]] = []
    for match in scan.names:  # (a) a root that ".name" follows
        found.extend((start, part) for start, part in _components(match)[:-1] if part in META_ROOTS)
    for match in scan.keywords(SCOPE_KEYWORDS, word_end=True):  # (b) the names that a scope keyword takes
        hit = scan.walk(match.end())
        if hit is not None:
            found.append(hit)
    return min(found) if found else None


def _rule_imports(scan: _Scan) -> tuple[int, str] | None:
    for match in scan.keywords(("import",)):
        module = scan.name_at(scan.skip(match.end()))
        if module.split(".")[0] not in ALLOWED_IMPORT_ROOTS:
            return match.start(), f"import {module}".rstrip()
    return None


def _option_allowed(name: str) -> bool:
    return any(name.startswith(entry) if entry.endswith(".") else name == entry for entry in ALLOWED_OPTIONS)


def _rule_options(scan: _Scan) -> tuple[int, str] | None:
    for match in scan.keywords(("set_option",)):
        option = scan.name_at(scan.skip(match.end()))
        if not _option_allowed(option):
            return match.start(), f"set_option {option}".rstrip()
    return None


def _rule_attributes(scan: _Scan) -> tuple[int, str] | None:
    openings = [match.start() + 1 for match in re.finditer(r"@\[", scan.text)]
    for match in scan.keywords(("attribute",), word_end=True):
        index = scan.skip(match.end())
        if scan.text.startswith("[", index):
            openings.append(index)
    found = []
    for opening in openings:
        closing = scan.closing.get(opening, len(scan.text))
        mark = scan.bad_mark(opening + 1, closing)
        if mark is not None:
            found.append((mark[0], f"attribute {mark[1]}"))
        found.extend((start, f"attribute {name}") for start, name in scan.attribute_names(opening + 1, closing)
                     if name not in ALLOWED_ATTRIBUTES)
    return min(found) if found else None


_RULES: tuple[Callable[[_Scan], tuple[int, str] | None], ...] = (
    _rule_hash_commands, _rule_words, _rule_meta_names, _rule_meta_roots, _rule_imports, _rule_options,
    _rule_attributes)


def scan_source(source: str) -> str | None:
    """The first forbidden token of a Lean source, or None when the source may be compiled.

    The rules read the normalized text (_normalize), which keeps comments and strings. The token is the first match
    in the text of any of these rules; at one position the rule with the lower number wins, and an import or
    set_option match starts at its keyword.
    0. A guillemet-quoted name that contains a comment mark ("«/-»"), which would hide text from the other rules.
    1. A # command other than ALLOWED_HASH_COMMANDS ("#eval").
    2. A word of FORBIDDEN_WORDS that is not part of a dotted name ("run_cmd"); a word whose last component ends with
       one of CODE_WORDS ("xrun_cmd": Lean resumes reading there after a malformed literal) or, other than the word
       itself, with one of MACRO_WORDS ("xmacro"); one of FORBIDDEN_TOKENS ("eval%"); "(" before one of CLAUSE_WORDS
       (an aesop "(add" clause); any name component that starts with one of FORBIDDEN_PREFIXES or contains "unsafe"
       in any case ("unsafeCast").
    3. A name component of META_MONADS or META_CODE_NAMES ("IO", "GlobalBranchingPreprocessor"); "config" before
       ":=" in a source that uses linarith, which evaluates its whole config as code ("linarith config").
    4. A component of META_ROOTS that a dot and a name follow, or that appears among the names after a word that is
       or ends with one of SCOPE_KEYWORDS, across whitespace, comments, parentheses, brackets, commas, arrows and other
       names ("Lean").
    5. An import whose root is not in ALLOWED_IMPORT_ROOTS ("import Foo").
    6. A set_option whose name ALLOWED_OPTIONS does not allow ("set_option debug.skipKernelTC").
    7. Inside @[...] or attribute [...]: an attribute whose name is not in ALLOWED_ATTRIBUTES ("attribute
       app_unexpander"), or a string, guillemet, character literal or comment, which could move the brackets' end
       ("attribute \"").
    Every keyword is read on its own, wherever it stands, so a keyword inside a string or a comment can only add
    tokens, never hide a later keyword.
    """
    if not isinstance(source, str):
        raise TypeError(f"source must be a str, not {type(source).__name__}")
    text, hidden = _normalize(source)
    scan = _Scan(text)
    found = [(hidden[0], 0, hidden[1])] if hidden is not None else []
    found += [(match[0], number, match[1]) for number, rule in enumerate(_RULES, 1)
              for match in [rule(scan)] if match is not None]
    return min(found)[2] if found else None


def _unencodable(source: str) -> str | None:
    """The first lone surrogate of a source, as "U+D800"; such a text has no UTF-8 form to compile."""
    for character in source:
        if "\ud800" <= character <= "\udfff":
            return f"U+{ord(character):04X}"
    return None


# --- The toolchain ----------------------------------------------------------------------------------------------

_TOOLCHAINS: dict[tuple[str, str], Toolchain] = {}
_TOOLCHAIN_LOCK = threading.Lock()


def _hidden_window() -> dict[str, Any]:
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if _WINDOWS else {}


def _find_lake() -> Path | None:
    found = shutil.which("lake")
    if found:
        return Path(found)
    homes = []
    if os.environ.get("ELAN_HOME"):
        homes.append(Path(os.environ["ELAN_HOME"]))
    try:
        homes.append(Path.home() / ".elan")
    except RuntimeError:  # No home directory can be determined.
        pass
    for home in homes:
        found = shutil.which("lake", path=str(home / "bin"))
        if found:
            return Path(found)
    return None


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode(locale.getpreferredencoding(False), "replace")


def _workspace_versions(workspace: Path, variables: dict[str, str]) -> tuple[str, str]:
    """The Lean release and the Mathlib tag of a workspace: lake's ELAN_TOOLCHAIN or lean-toolchain, and the
    manifest's Mathlib entry; "unknown" when they cannot be read."""
    toolchain = variables.get("ELAN_TOOLCHAIN", "")
    if not toolchain:
        try:
            toolchain = (workspace / "lean-toolchain").read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            toolchain = ""
    lean = toolchain.rpartition(":")[2].removeprefix("v") or "unknown"
    mathlib = "unknown"
    try:
        manifest = json.loads((workspace / "lake-manifest.json").read_text(encoding="utf-8"))
        for package in manifest.get("packages", ()):
            if isinstance(package, dict) and package.get("name") == "mathlib":
                mathlib = str(package.get("inputRev") or package.get("rev", ""))[:40] or "unknown"
    except (OSError, UnicodeDecodeError, ValueError, AttributeError):
        pass
    return lean, mathlib


def _describe(workspace: Path, variables: dict[str, str]) -> str:
    lean, mathlib = _workspace_versions(workspace, variables)
    description = f"Lean {lean}, Mathlib {mathlib}"
    try:
        pinned = pinned_versions()
        expected = (pinned["lean"].rpartition(":")[2].removeprefix("v"), pinned["mathlib"])
    except (OSError, ValueError, KeyError):
        return description
    if (lean, mathlib) != expected:
        description += f" (pinned: Lean {expected[0]}, Mathlib {expected[1]})"
    return description


def _lake_environment(workspace: Path, lake: Path) -> Toolchain | None:
    environment = dict(os.environ)
    environment["PATH"] = str(lake.parent) + os.pathsep + environment.get("PATH", "")
    try:  # Through _run, so that a lake that hangs (or a lake.cmd whose child does) is stopped with its whole tree.
        completed = _run([str(lake), "env"], workspace, environment, _LAKE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.timed_out or completed.overflow or completed.exit != 0:
        return None
    variables = {}
    for line in _decode(completed.stdout).splitlines():
        name, separator, value = line.partition("=")
        if separator and name.strip():
            variables[name.strip()] = value.strip()
    lean = variables.get("LEAN", "")
    if not lean or not Path(lean).is_file() or not variables.get("LEAN_PATH") or not variables.get("LEAN_SYSROOT"):
        return None
    return Toolchain(workspace=workspace, command=(lean, *COMPILER_FLAGS),
                     environment=(("LEAN_PATH", variables["LEAN_PATH"]), ("LEAN_SYSROOT", variables["LEAN_SYSROOT"])),
                     description=_describe(workspace, variables))


def _check_workspace(workspace: Any) -> None:
    if workspace is not None and not isinstance(workspace, (str, os.PathLike)):
        raise TypeError(f"workspace must be a path or None, not {type(workspace).__name__}")


def find_toolchain(workspace: Path | None = None) -> Toolchain | None:
    """The Lean toolchain of a workspace (default_workspace() by default), or None when it cannot compile.

    It needs lake on PATH, in $ELAN_HOME/bin or in ~/.elan/bin, and lakefile.toml and .lake/packages/mathlib in the
    workspace. Then one `lake env` in the workspace gives LEAN, LEAN_PATH and LEAN_SYSROOT; the result is kept for
    the rest of the process (per workspace and lake), and a failure is not kept, so a later call tries again. Never
    raises for a missing or broken installation.
    """
    _check_workspace(workspace)
    try:
        directory = default_workspace() if workspace is None else Path(workspace)
    except RuntimeError:  # No home directory can be determined.
        return None
    try:
        if not (directory / "lakefile.toml").is_file() or not (directory / ".lake" / "packages" / "mathlib").is_dir():
            return None
        directory = directory.resolve()
    except OSError:
        return None
    lake = _find_lake()
    if lake is None:
        return None
    key = (str(directory), str(lake))
    with _TOOLCHAIN_LOCK:  # One lake env at a time: concurrent first calls wait for the first instead of repeating it.
        known = _TOOLCHAINS.get(key)
        if known is not None and Path(known.command[0]).is_file():
            return known
        toolchain = _lake_environment(directory, lake)
        if toolchain is None:
            _TOOLCHAINS.pop(key, None)
        else:
            _TOOLCHAINS[key] = toolchain
        return toolchain


# --- The audit footer -------------------------------------------------------------------------------------------

_FOOTER = """run_cmd
  let mfNonce := "NONCE"
  let mfStart := _root_.String.append "MFAUDIT " mfNonce
  let mfEnv ← _root_.Lean.MonadEnv.getEnv
  let mfNames := _root_.Lean.SMap.foldStage2
    (fun mfFound mfName mfInfo =>
      _root_.cond (_root_.Lean.ConstantInfo.isTheorem mfInfo) (_root_.Array.push mfFound mfName) mfFound)
    _root_.Array.empty (_root_.Lean.Environment.constants mfEnv)
  let mfAxiomNames := _root_.Lean.SMap.foldStage2
    (fun mfFound mfName mfInfo =>
      _root_.cond (_root_.Lean.ConstantInfo.isAxiom mfInfo) (_root_.Array.push mfFound mfName) mfFound)
    _root_.Array.empty (_root_.Lean.Environment.constants mfEnv)
  let mfTheoremLines ← _root_.Array.mapM
    (fun mfName => do
      let mfAxioms ← _root_.Lean.collectAxioms mfName
      let mfUser := _root_.Lean.privateToUserName mfName
      let mfEntry := _root_.Lean.Json.compress (_root_.Lean.Json.arr (_root_.List.toArray [
        _root_.Lean.Json.str (_root_.Lean.Name.toString mfUser),
        _root_.Lean.Json.bool (_root_.Lean.Name.isInternalDetail mfUser),
        _root_.Lean.Json.arr (_root_.Array.map
          (fun mfAxiom => _root_.Lean.Json.str (_root_.Lean.Name.toString mfAxiom)) mfAxioms)]))
      _root_.Pure.pure (_root_.String.append mfStart (_root_.String.append " theorem " mfEntry)))
    mfNames
  let mfAxiomLines := _root_.Array.map
    (fun mfName => _root_.String.append mfStart (_root_.String.append " axiom "
      (_root_.Lean.Json.compress (_root_.Lean.Json.str (_root_.Lean.Name.toString mfName)))))
    mfAxiomNames
  let mfLines := _root_.Array.append mfTheoremLines mfAxiomLines
  let mfEnd := _root_.String.append mfStart
    (_root_.String.append " end " (_root_.Nat.repr (_root_.Array.size mfLines)))
  _root_.Lean.logInfo (_root_.Lean.MessageData.ofFormat (_root_.Std.Format.text
    (_root_.String.intercalate "\\n" (_root_.Array.toList (_root_.Array.push mfLines mfEnd)))))
"""


def _footer(nonce: str) -> str:
    """The footer for one call. Its text holds "MFAUDIT " and the nonce apart, so that no message that quotes the
    footer can contain an audit line."""
    return _FOOTER.replace("NONCE", nonce)


def _imports_mathlib(text: str) -> bool:
    """Whether the header of a source imports Mathlib itself, which brings everything the footer needs."""
    scan = _Scan(text)
    index = 0
    while True:
        word = _NAME.match(text, scan.skip(index))
        if word is None:
            return False
        if word.group() in ("prelude", "module", "public", "meta", "private"):
            index = word.end()
            continue
        if word.group() != "import":
            return False
        module = _NAME.match(text, scan.skip(word.end()))
        if module is None:
            return False
        if module.group() == "Mathlib":
            return True
        index = module.end()


@dataclass(frozen=True)
class _Layout:
    """How positions in the compiled file map to the submitted source."""
    offset: int               # lines added before the source
    footer_line: int          # the footer's first line in the compiled file
    end: tuple[int, int]      # the position at the end of the submitted source

    def place(self, line: int, column: int) -> tuple[int, int]:
        if line >= self.footer_line:
            return self.end
        line -= self.offset
        if line < 1:
            return (1, 0)
        return min((line, column), self.end)


def _prepare(source: str, nonce: str) -> tuple[str, _Layout]:
    text = source.replace("\r\n", "\n").removeprefix("\ufeff")  # Lean does not take a byte order mark
    header = "" if _imports_mathlib(text) else FOOTER_IMPORT + "\n"
    body = header + text + ("" if text.endswith("\n") else "\n") + "\n"
    lines = text.split("\n")
    layout = _Layout(offset=header.count("\n"), footer_line=body.count("\n") + 1, end=(len(lines), len(lines[-1])))
    return body + _footer(nonce), layout


# --- Running the compiler ---------------------------------------------------------------------------------------


@dataclass
class _Run:
    exit: int | None
    stdout: bytes
    stderr: bytes
    timed_out: bool
    overflow: bool
    seconds: float


def _start(argv: list[str], cwd: Path, environment: dict[str, str]) -> subprocess.Popen[bytes]:
    """Start the compiler in a process group of its own; the tests replace this to see the process ids."""
    options: dict[str, Any] = {}
    if _WINDOWS:
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        options["start_new_session"] = True
    return subprocess.Popen(argv, cwd=cwd, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, **options)


def _kill_tree(process: subprocess.Popen[bytes]) -> None:
    """Stop a process and every process it started (taskkill /T on Windows, the process group elsewhere)."""
    if _WINDOWS:
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
        try:
            subprocess.run([str(taskkill), "/F", "/T", "/PID", str(process.pid)], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30, **_hidden_window())
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass
    try:
        process.kill()
    except OSError:
        pass


class _Output:
    """The two output streams of one compile, read on two threads, together at most MAX_OUTPUT_BYTES."""

    def __init__(self, process: subprocess.Popen[bytes]):
        self.process = process
        self.lock = threading.Lock()
        self.size = 0
        self.overflow = False
        self.chunks: dict[str, list[bytes]] = {"stdout": [], "stderr": []}

    def drain(self, name: str, stream: Any) -> None:
        stop = False
        while True:
            try:
                data = stream.read1(65536)
            except (OSError, ValueError):
                break
            if not data:
                break
            with self.lock:
                room = MAX_OUTPUT_BYTES - self.size
                if len(data) > room:
                    if not self.overflow:
                        self.overflow = stop = True
                    data = data[:max(room, 0)]
                self.chunks[name].append(data)
                self.size += len(data)
            if stop:
                _kill_tree(self.process)  # The rest is read and dropped until the stream closes.
                stop = False

    def text(self, name: str) -> bytes:
        with self.lock:
            return b"".join(self.chunks[name])


def _wait(process: subprocess.Popen[bytes], deadline: float) -> bool:
    """Whether the process ends before the deadline (time.monotonic()); one wait is at most _WAIT_SLICE seconds, since
    Windows counts it in 32-bit milliseconds and a longer one would wrap around to a short one."""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return process.poll() is not None
        try:
            process.wait(timeout=min(remaining, _WAIT_SLICE))
            return True
        except subprocess.TimeoutExpired:
            pass


def _run(argv: list[str], cwd: Path, environment: dict[str, str], timeout: float) -> _Run:
    """Run the compiler to its end, the deadline or the output cap. Whatever stops the caller, also an interrupt,
    stops the compiler's process tree first."""
    started = time.monotonic()
    process = _start(argv, cwd, environment)
    output = _Output(process)
    readers = [threading.Thread(target=output.drain, args=(name, stream), daemon=True)
               for name, stream in (("stdout", process.stdout), ("stderr", process.stderr))]
    try:
        for reader in readers:
            reader.start()
        timed_out = not _wait(process, started + timeout)
        if timed_out:
            _kill_tree(process)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
    except BaseException:
        _kill_tree(process)
        raise
    finally:
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=10)  # A stream that a surviving descendant keeps open is not waited for longer.
        if not any(reader.is_alive() for reader in readers):
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
    return _Run(exit=process.returncode, stdout=output.text("stdout"), stderr=output.text("stderr"),
                timed_out=timed_out, overflow=output.overflow, seconds=time.monotonic() - started)


def _remove_stale_sources(folder: Path) -> None:
    """Delete the source files that killed processes left in folder: regular files named like the ones check_lean
    writes (mf_*.lean) whose modification time is more than STALE_SECONDS ago. A younger file may belong to a compile
    that is running; directories, links and other names are never touched, and every OSError is ignored."""
    limit = time.time() - STALE_SECONDS
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return
    for entry in entries:
        try:
            if entry.name.startswith(_SOURCE_PREFIX) and entry.name.endswith(_SOURCE_SUFFIX) \
                    and entry.is_file(follow_symlinks=False) and entry.stat(follow_symlinks=False).st_mtime < limit:
                os.unlink(entry.path)
        except OSError:
            pass


def _remove(path: Path) -> None:
    """Delete a file, waiting briefly while Windows still holds it for a process that was just stopped."""
    for attempt in range(50):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == 49:
                return
            time.sleep(0.1)
        except OSError:
            return


# --- Reading the output -----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Raw:
    severity: str
    line: int
    column: int
    end: tuple[int, int] | None
    text: str
    kind: str


def _position(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, dict):
        return None
    line, column = value.get("line"), value.get("column")
    if type(line) is not int or type(column) is not int or line < 1 or column < 0:
        return None
    return line, column


def _parse_message(line: str) -> _Raw | None:
    """One message line of `lean --json`, or None when the line is not one."""
    try:
        value = json.loads(line)
    except ValueError:
        return None
    if not isinstance(value, dict) or not isinstance(value.get("data"), str):
        return None
    start = _position(value.get("pos"))
    severity = value.get("severity")
    if start is None or not isinstance(severity, str):
        return None
    kind = value.get("kind")
    return _Raw(severity=severity if severity in _SEVERITIES else "error", line=start[0], column=start[1],
                end=_position(value.get("endPos")), text=value["data"], kind=kind if isinstance(kind, str) else "")


_Audit = tuple[list[tuple[str, bool, tuple[str, ...]]], tuple[str, ...]]


def _parse_audit(text: str, nonce: str) -> _Audit | None:
    """The footer's message: the (name, internal, axioms) entry of each theorem of the file and the names of the
    axioms that the file declares; None unless it is complete and consistent."""
    prefix = f"MFAUDIT {nonce} "
    lines = text.split("\n")
    if any(not line.startswith(prefix) for line in lines):
        return None
    *entries, last = (line[len(prefix):] for line in lines)
    count = re.fullmatch(r"end (0|[1-9][0-9]{0,8})", last)
    if count is None or int(count.group(1)) != len(entries):
        return None
    audited = []
    declared: list[str] = []
    seen = set()
    for entry in entries:
        if entry.startswith("axiom "):
            try:
                axiom = json.loads(entry[len("axiom "):])
            except ValueError:
                return None
            if not isinstance(axiom, str) or not axiom or axiom in declared:
                return None
            declared.append(axiom)
            continue
        if not entry.startswith("theorem "):
            return None
        try:
            value = json.loads(entry[len("theorem "):])
        except ValueError:
            return None
        if not isinstance(value, list) or len(value) != 3:
            return None
        name, internal, axioms = value
        if not isinstance(name, str) or not name or type(internal) is not bool or not isinstance(axioms, list) \
                or not all(isinstance(axiom, str) and axiom for axiom in axioms) or name in seen:
            return None
        seen.add(name)
        audited.append((name, internal, tuple(sorted(set(axioms)))))
    return audited, tuple(sorted(declared))


def _path_pattern(path: str) -> str:
    return "".join("[\\\\/]" if character in "\\/" else re.escape(character) for character in path.rstrip("\\/"))


def _redactor(paths: Sequence[tuple[str, str]], nonce: str) -> Callable[[str], str]:
    """Replace each (path, label) in a text, on Windows in any case and with either separator, and the nonce."""
    alternatives = sorted({(_path_pattern(path), label) for path, label in paths if path.strip("\\/")},
                          key=lambda item: -len(item[0]))
    alternatives.append((re.escape(nonce), "<nonce>"))
    labels = {f"g{index}": label for index, (_, label) in enumerate(alternatives)}
    pattern = re.compile("|".join(f"(?P<g{index}>{regex})" for index, (regex, _) in enumerate(alternatives)),
                         re.IGNORECASE if _WINDOWS else 0)
    return lambda text: pattern.sub(lambda match: labels[match.lastgroup or ""], text)


def _cut(text: str) -> str:
    return text if len(text) <= MAX_MESSAGE_CHARS else text[:MAX_MESSAGE_CHARS] + _TRUNCATED


def _message(raw: _Raw, layout: _Layout, redact: Callable[[str], str]) -> LeanMessage:
    line, column = layout.place(raw.line, raw.column)
    end_line, end_column = layout.place(*raw.end) if raw.end is not None else (None, None)
    return LeanMessage(severity=raw.severity, line=line, column=column, end_line=end_line, end_column=end_column,
                       text=_cut(redact(raw.text)))


def _note(text: str) -> LeanMessage:
    """A message of the runner itself; it has no position in the source and stands at its start."""
    return LeanMessage(severity="error", line=1, column=0, end_line=None, end_column=None, text=_cut(text))


def _not_compiled(status: str, reason: str, toolchain: str = "",
                  messages: tuple[LeanMessage, ...] = ()) -> LeanReport:
    return LeanReport(status=status, proved=False, reason=reason, messages=messages, theorems=(), seconds=None,
                      toolchain=toolchain)


def _verdict(audit: _Audit | None, has_sorry: bool) -> str:
    if audit is None:
        return "axiom_audit_failed"
    audited, declared = audit
    if not any(not internal for _, internal, _ in audited):
        return "no_theorem"
    ordered = sorted(audited, key=lambda entry: (entry[1], entry[0]))  # listed theorems first, then internal ones
    if has_sorry or any("sorryAx" in axioms for _, _, axioms in ordered):
        return "sorry"
    for _, _, axioms in ordered:
        extra = sorted(set(axioms) - STANDARD_AXIOMS)
        if extra:
            return "nonstandard_axiom:" + extra[0]
    if declared:  # An axiom of the file that no theorem uses: a def or an example may still rest on it.
        return "nonstandard_axiom:" + declared[0]
    return ""


def _report(run: _Run, layout: _Layout, nonce: str, redact: Callable[[str], str], timeout: float,
            description: str) -> LeanReport:
    raw: list[_Raw] = []
    unreadable: list[str] = []
    for line in _decode(run.stdout).split("\n"):
        line = line.rstrip("\r")
        if line.strip():
            parsed = _parse_message(line)
            if parsed is None:
                unreadable.append(line)
            else:
                raw.append(parsed)
    stderr = _decode(run.stderr).strip()
    carriers = [message for message in raw if nonce in message.text]
    candidates = [message for message in carriers
                  if message.severity == "information" and message.line >= layout.footer_line]
    audit = _parse_audit(candidates[0].text, nonce) if len(candidates) == 1 == len(carriers) else None
    if audit is not None:  # A private axiom is named after the module, which is the source file's name.
        audited = [(redact(name), internal, tuple(sorted({redact(axiom) for axiom in axioms})))
                   for name, internal, axioms in audit[0]]
        declared = tuple(sorted({redact(axiom) for axiom in audit[1]}))
        consistent = len({name for name, _, _ in audited}) == len(audited) and len(declared) == len(audit[1])
        audit = (audited, declared) if consistent else None
    reported = [message for message in raw if all(message is not candidate for candidate in candidates)]

    notes = []
    if run.timed_out:
        notes.append(_note(f"The compiler did not finish within {timeout:g} seconds and was stopped."))
    if run.overflow:
        notes.append(_note(f"The compiler wrote more than {MAX_OUTPUT_BYTES // (1024 * 1024)} MiB of output "
                           "and was stopped."))
    if unreadable or stderr:
        parts = ["Compiler output that is not a Lean message:", *unreadable]
        if stderr:
            parts += ["Standard error:", stderr]
        notes.append(_note(redact("\n".join(parts))))
    has_error = bool(unreadable or stderr) or any(message.severity == "error" for message in reported)
    if not run.timed_out and run.exit != 0 and not has_error and not run.overflow:
        notes.append(_note(f"The compiler exited with status {run.exit}."))
    placed = [_message(message, layout, redact) for message in reported]
    placed.sort(key=lambda message: _SEVERITIES.index(message.severity))
    messages = tuple((notes + placed)[:MAX_MESSAGES])
    seconds = round(run.seconds, 3)
    if run.timed_out:
        return LeanReport(status="timeout", proved=False, reason="timeout", messages=messages, theorems=(),
                          seconds=seconds, toolchain=description)
    status = "error" if run.overflow or run.exit != 0 or has_error else "ok"
    theorems = tuple(TheoremAudit(name=name, axioms=axioms, proved=set(axioms) <= STANDARD_AXIOMS)
                     for name, internal, axioms in sorted(audit[0] if audit else ()) if not internal)
    if status == "error":
        reason = "compile_error"
    else:
        reason = _verdict(audit, any(message.kind == "hasSorry" for message in raw))
    return LeanReport(status=status, proved=reason == "", reason=reason, messages=messages, theorems=theorems,
                      seconds=seconds, toolchain=description)


# --- check_lean -------------------------------------------------------------------------------------------------


def _check_arguments(source: Any, workspace: Any, timeout: Any, memory_mb: Any, command: Any) -> None:
    if not isinstance(source, str):
        raise TypeError(f"source must be a str, not {type(source).__name__}")
    _check_workspace(workspace)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise TypeError(f"timeout must be a number of seconds, not {type(timeout).__name__}")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"timeout must be a positive number of seconds, not {timeout!r}")
    if type(memory_mb) is not int:
        raise TypeError(f"memory_mb must be an int, not {type(memory_mb).__name__}")
    if memory_mb < 1:
        raise ValueError(f"memory_mb must be at least 1, not {memory_mb}")
    if command is not None:
        if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) \
                or not all(isinstance(part, str) for part in command):
            raise TypeError("command must be a sequence of str")
        if not command:
            raise ValueError("command must not be empty")


def check_lean(source: str, *, workspace: Path | None = None, timeout: float = 120.0, memory_mb: int = 8192,
               command: Sequence[str] | None = None) -> LeanReport:
    """Compile a Lean source and audit its theorems; see the module's documentation for what "proved" means.

    command replaces the toolchain lookup: the source file's path is appended to it and it runs in the workspace
    (default_workspace() by default); the tests run the fake compiler this way. Without it, find_toolchain(workspace)
    provides the compiler, and memory_mb becomes lean's --memory. Never raises for a bad source, a missing toolchain,
    a time-out or unreadable output; raises TypeError for arguments of the wrong type and ValueError for a timeout
    that is not positive, a memory_mb below 1 or an empty command.
    """
    _check_arguments(source, workspace, timeout, memory_mb, command)
    if len(source.encode("utf-8", "surrogatepass")) > MAX_SOURCE_BYTES:
        return _not_compiled("rejected", "source_too_large")
    token = scan_source(source)
    if token is None:
        token = _unencodable(source)
    if token is not None:
        return _not_compiled("rejected", "unsafe_source:" + token)
    if command is None:
        toolchain = find_toolchain(workspace)
        if toolchain is None:
            return _not_compiled("unavailable", "no_toolchain")
        directory = toolchain.workspace
        argv = [*toolchain.command, f"--memory={memory_mb}"]
        added = dict(toolchain.environment)
        description = toolchain.description
    else:  # Absolute, so that the file's path stays right in the compiler's working directory.
        description = "custom command"
        try:
            directory = (default_workspace() if workspace is None else Path(workspace)).absolute()
        except RuntimeError as error:  # No home directory can be determined.
            return _not_compiled("unavailable", "no_toolchain", description,
                                 (_note(f"No workspace directory can be determined: {error}"),))
        argv = list(command)
        added = {}

    nonce = secrets.token_hex(8)
    text, layout = _prepare(source, nonce)
    try:
        folder = directory / CHECK_DIRECTORY
        folder.mkdir(parents=True, exist_ok=True)
        _remove_stale_sources(folder)
        handle, name = tempfile.mkstemp(prefix=_SOURCE_PREFIX, suffix=_SOURCE_SUFFIX, dir=folder)
    except OSError as error:
        return _not_compiled("unavailable", "no_toolchain", description,
                             (_note(f"The source could not be written to the workspace: {error.strerror or error}"),))
    path = Path(name)
    try:
        try:
            with os.fdopen(handle, "wb") as stream:
                stream.write(text.encode("utf-8"))
        except OSError as error:  # A full disk, for example
            note = _note(f"The source could not be written to the workspace: {error.strerror or error}")
            return _not_compiled("unavailable", "no_toolchain", description, (note,))
        environment = dict(os.environ)
        environment.update(added)
        try:
            run = _run([*argv, str(path)], directory, environment, timeout)
        except OSError as error:
            return _not_compiled("unavailable", "no_toolchain", description,
                                 (_note(f"The compiler could not be started: {error.strerror or error}"),))
    finally:
        _remove(path)
    paths = [(str(path), "<source>"), (str(directory), "<workspace>")]
    try:
        paths.append((str(directory.resolve()), "<workspace>"))
    except OSError:
        pass
    sysroot = added.get("LEAN_SYSROOT")
    if sysroot:
        paths.append((sysroot, "<toolchain>"))
    module = f"«{CHECK_DIRECTORY}».{path.stem}"
    redact = _redactor(paths, nonce)
    return _report(run, layout, nonce, lambda message: redact(message.replace(module, "<source>")), timeout,
                   description)
