"""Lean theorems and the documents that hold them: what an exporter returns and what check_lean compiles.

A LeanTheorem is one statement with its proof and two English texts: proves, the one sentence that the theorem says,
and not_proved, what the MathForge result claims beyond it. A LeanDocument holds the theorems of one operation and
writes them as a Lean source:

    import Mathlib

    /-- MathForge integer_gcd. Proves: gcd(12, 18) = 6. -/
    theorem mf_integer_gcd_<digits> : Int.gcd 12 18 = 6 := by
      norm_num

    #print axioms mf_integer_gcd_<digits>

One import line per module, then for each theorem a doc comment ("Not proved: <item>; <item>." is added when
not_proved is not empty) and the theorem, then one "#print axioms" line per theorem; lines end with LF and the text
ends with one newline. combined_source merges documents into one source for a batch compile, without the "#print"
lines: the runner's audit lists every theorem's axioms anyway.

The fields are checked when an object is made, so that no text can change the structure of the source around it: a
name is an ASCII identifier; a statement starts with a space, is one line and holds no comment mark; a proof starts
with "by" and indents every further line by two spaces; neither a statement nor a proof holds a block comment mark
("/-", "-/"), a string quote (") or a name quote ("«", "»"), since each opens or closes text that Lean reads across
lines and could swallow every later theorem of a combined source; proves and the items of not_proved are single lines
without "/-" or "-/" (either would end or reopen the doc comment) and without a final period, which the document
adds. Tabs, carriage returns and text that has no UTF-8 form are refused everywhere. Whether the source passes the
runner's security scan is checked by export_value, which makes every document that to_lean returns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any

from .syntax import KEYWORDS

_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_MODULE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
_COMMENT_MARKS = ("--", "/-", "-/")
# Text that Lean reads across lines: a block comment, a string literal, a quoted name. In a statement or a proof, an
# unpaired one would carry everything after it, later theorems and the runner's footer included, into that text.
_SPANNING_MARKS = ("/-", "-/", '"', "«", "»")


def _text(value: Any, what: str) -> str:
    """A str with a UTF-8 form and without tabs or carriage returns (Lean refuses tabs)."""
    if type(value) is not str:
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if "\t" in value or "\r" in value:
        raise ValueError(f"{what} must not contain a tab or a carriage return: {value!r}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{what} has no UTF-8 form: {value!r}") from None
    return value


def _identifier(value: Any, what: str) -> str:
    _text(value, what)
    if not _IDENTIFIER.fullmatch(value) or value in KEYWORDS:
        raise ValueError(f"{what} must be an ASCII Lean identifier that is not a keyword: {value!r}")
    return value


def _sentence(value: Any, what: str) -> str:
    """One line of English for the doc comment."""
    _text(value, what)
    if not value.strip() or value != value.strip() or "\n" in value:
        raise ValueError(f"{what} must be one non-empty line without surrounding spaces: {value!r}")
    if "/-" in value or "-/" in value:
        raise ValueError(f"{what} must not contain '/-' or '-/', which would end or reopen the doc comment: {value!r}")
    if value.endswith("."):
        raise ValueError(f"{what} must not end with a period; the document adds it: {value!r}")
    return value


@dataclass(frozen=True)
class LeanTheorem:
    name: str                       # lean_name(operation, statement)
    statement: str                  # after the name, before ":=": " : Int.gcd 12 18 = 6" or " (x : ℚ) : … = …"
    proof: str                      # "by" and the tactic script; every further line indented by two spaces
    proves: str                     # one English sentence without its final period: what the theorem says
    not_proved: tuple[str, ...] = ()  # what the MathForge result claims and the theorem does not say (English)

    def __post_init__(self) -> None:
        _identifier(self.name, "A theorem's name")
        statement = _text(self.statement, "A statement")
        if not statement.startswith(" ") or not statement.strip() or statement != statement.rstrip() \
                or "\n" in statement:
            raise ValueError(f"A statement is one line that starts with a space and ends without one: {statement!r}")
        if any(mark in statement for mark in (*_COMMENT_MARKS, *_SPANNING_MARKS)):
            raise ValueError(f"A statement must not contain a comment mark, a string quote or a name quote: "
                             f"{statement!r}")
        proof = _text(self.proof, "A proof")
        lines = proof.split("\n")
        if lines[0] != "by" and not lines[0].startswith("by "):
            raise ValueError(f"A proof starts with 'by': {proof!r}")
        if any(not line.startswith("  ") or not line.strip() for line in lines[1:]):
            raise ValueError(f"Every further line of a proof is indented by two spaces and not blank: {proof!r}")
        if any(mark in proof for mark in _SPANNING_MARKS):
            raise ValueError(f"A proof must not contain '/-', '-/', a string quote or a name quote, which could carry "
                             f"the rest of a combined source into a comment, a string or a name: {proof!r}")
        _sentence(self.proves, "proves")
        if type(self.not_proved) is not tuple:
            raise TypeError(f"not_proved must be a tuple of str, not {type(self.not_proved).__name__}")
        for item in self.not_proved:
            _sentence(item, "An item of not_proved")

    def comment(self, operation: str) -> str:
        """The doc comment that precedes the theorem in a document of the operation."""
        text = f"/-- MathForge {operation}. Proves: {self.proves}."
        if self.not_proved:
            text += " Not proved: " + "; ".join(self.not_proved) + "."
        return text + " -/"

    def text(self, operation: str) -> str:
        """The doc comment and the theorem, without a final newline."""
        return f"{self.comment(operation)}\ntheorem {self.name}{self.statement} := {self.proof}"


@dataclass(frozen=True)
class LeanDocument:
    operation: str
    imports: tuple[str, ...] = ("Mathlib",)
    theorems: tuple[LeanTheorem, ...] = ()   # at least one; the names are distinct

    def __post_init__(self) -> None:
        _identifier(self.operation, "A document's operation")
        if type(self.imports) is not tuple:
            raise TypeError(f"imports must be a tuple of module names, not {type(self.imports).__name__}")
        for module in self.imports:
            _text(module, "An imported module")
            if not _MODULE.fullmatch(module):
                raise ValueError(f"An imported module is a dotted ASCII name: {module!r}")
        if len(set(self.imports)) != len(self.imports):
            raise ValueError(f"A module is imported twice: {self.imports!r}")
        if type(self.theorems) is not tuple:
            raise TypeError(f"theorems must be a tuple of LeanTheorem, not {type(self.theorems).__name__}")
        if not self.theorems:
            raise ValueError("A document holds at least one theorem")
        names = set()
        for item in self.theorems:
            if type(item) is not LeanTheorem:
                raise TypeError(f"Expected a LeanTheorem, not {type(item).__name__}")
            if item.name in names:
                raise ValueError(f"Two theorems of one document are named {item.name}")
            names.add(item.name)

    def source(self) -> str:
        """The Lean source: imports, each theorem with its doc comment, one "#print axioms" line per theorem."""
        parts = [_imports(self.imports)] if self.imports else []
        parts += [item.text(self.operation) for item in self.theorems]
        parts.append("\n".join(f"#print axioms {item.name}" for item in self.theorems))
        return "\n\n".join(parts) + "\n"


def _imports(modules: Sequence[str]) -> str:
    return "\n".join(f"import {module}" for module in modules)


def combined_source(documents: Sequence[LeanDocument]) -> str:
    """One source for a batch compile: the imports of all documents in the order first seen, then every theorem
    once, in order, with its doc comment; no "#print axioms" lines.

    A name that two documents give to the same statement is written once, with the first proof; a name given to two
    different statements raises ValueError.
    """
    if isinstance(documents, (str, bytes)) or not isinstance(documents, Sequence):
        raise TypeError("combined_source takes a sequence of LeanDocument")
    if not documents:
        raise ValueError("combined_source needs at least one document")
    imports: list[str] = []
    written: dict[str, str] = {}
    parts = []
    for document in documents:
        if type(document) is not LeanDocument:
            raise TypeError(f"Expected a LeanDocument, not {type(document).__name__}")
        imports += [module for module in document.imports if module not in imports]
        for item in document.theorems:
            known = written.get(item.name)
            if known is None:
                written[item.name] = item.statement
                parts.append(item.text(document.operation))
            elif known != item.statement:
                raise ValueError(f"The name {item.name} is given to two statements: {known!r} and {item.statement!r}")
    if imports:
        parts.insert(0, _imports(imports))
    return "\n\n".join(parts) + "\n"
