"""The cases of every exporter area, merged, and the checks and compiles that every area's exporters must pass.

How an area task writes its cases
---------------------------------
tests/v10/cases_<area>.py (one per area of mathforge.formal.export.AREAS) holds three dicts keyed by operation name,
for exactly the operations that mathforge/formal/exporters/<area>.py registers:

    CASES: dict[str, tuple[Callable[[], Result], ...]]
        At least MIN_CASES functions per operation with MIN_CASES distinct inputs, each returning a fresh Result of
        the operation; include zero, negative and 30-digit inputs wherever the operation accepts them. Each function
        must build its symbols itself (mf.symbol("x") inside the function), so that the determinism check can give
        them other uids; a symbol that two calls share is reported. A case may be refused with
        NotExportable("too_large") when it is above a limit the exporter names; the first case may not, since GOLDEN
        and WRONG use it.
    GOLDEN: dict[str, tuple[str, ...]]
        The statements, in order, of the theorems of to_lean(CASES[op][0]()), written out by hand from the plan.
    WRONG: dict[str, Callable[[Any], Any]]
        A function from the value of CASES[op][0]() to a different value of the same type, such as lambda v: v + 1,
        or a record with one field changed (dataclasses.replace).

    import mathforge as mf

    CASES = {"integer_gcd": (lambda: mf.operations.integer_gcd(12, 18), lambda: mf.operations.integer_gcd(-12, 18),
                             lambda: mf.operations.integer_gcd(0, 0))}
    GOLDEN = {"integer_gcd": (" : Int.gcd 12 18 = 6",)}
    WRONG = {"integer_gcd": lambda value: value + 1}

What is checked
---------------
merge() joins the six modules (an operation in two modules raises RuntimeError) into a Catalogue; the module
attributes CASES, GOLDEN, WRONG and AREA_OF give its tables, merged anew on every access. export_cases() runs every
case once through to_lean, with the symbols it creates numbered in ascending order from a fixed start (so the same
input gives the same Result, uids included). Each check of CHECKS takes (catalogue, exports), both computed when
None, and returns a list of problems, one English line each, empty when all is well; test_formal_cases.py runs them
all:

    check_coverage      every exporter has cases and every case an exporter, in the same area; at least MIN_CASES
                        cases with MIN_CASES distinct inputs; GOLDEN and WRONG have the keys of CASES and the right
                        shapes
    check_golden        the statements of to_lean(CASES[op][0]()) equal GOLDEN[op]
    check_exports       every case is a Result of its operation and exports, or is refused as too_large
    check_determinism   the case run again with its symbols' uids in descending order (which reverses every order
                        that follows the uids) and again with random uids gives the same source; a symbol that two
                        calls of a case share (built outside the function) is reported
    check_wrong_values  WRONG[op] gives a different value of the same type, and export_value with it either raises
                        NotExportable or gives different statements
    check_names         names match NAME_PATTERN, equal lean_name(operation, statement), and never name two statements
    check_scan          every source, and every combined source that the compile runs (plan_sources of plan_cases and
                        plan_wrong), passes runner.scan_source and fits runner.MAX_SOURCE_BYTES

check_hash_seeds, not in CHECKS, exports every case again in fresh processes, one for each PYTHONHASHSEED of
HASH_SEEDS, and reports a source that differs from this process's (an order taken from a set of strings or symbols).
Those processes import the case and exporter modules as they are on disk, not as a test patched them; a test that
patches them passes setup, a "module:function" that the fresh process calls first to patch them the same way.
test_formal_cases.py runs it on its own.

The compile (test_formal_compile.py, only with MATHFORGE_LEAN_TESTS=1): plan_cases(area) holds the documents of all
cases of an area, plan_wrong(area) the documents of the wrong values; run_compile(plan) compiles each plan as one
combined source (split into batches only above MAX_BATCH_BYTES) and returns the problems: for cases, every theorem
must be in Lean's report and proved; for wrong values, every operation must have a theorem that is not proved (a
wrong value refused with NotExportable counts as rejected), and the control theorem CONTROL, compiled in the same
source, must be proved, so that a compile which shows nothing cannot pass. A problem names the case, the theorem and
Lean's messages within it. From the repository root:

    python -m unittest tests.v10.test_formal_cases -v
    MATHFORGE_LEAN_TESTS=1 MATHFORGE_LEAN_AREAS=<area> python -m unittest tests.v10.test_formal_compile -v

(PowerShell: $env:MATHFORGE_LEAN_TESTS = '1'; $env:MATHFORGE_LEAN_AREAS = '<area>'; python -m unittest
tests.v10.test_formal_compile -v.) MATHFORGE_LEAN_AREAS takes a comma-separated list; without it every area runs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
import concurrent.futures
import contextlib
import dataclasses
from dataclasses import dataclass, field
import importlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
from unittest.mock import patch
import uuid

import mathforge
from mathforge import model
from mathforge.contracts import OperationRequest, Result
from mathforge.formal.document import LeanDocument, LeanTheorem, combined_source
from mathforge.formal.export import AREAS, evidence_of, export_value, exportable_operations, to_lean
from mathforge.formal.runner import MAX_SOURCE_BYTES, LeanMessage, LeanReport, check_lean, scan_source
from mathforge.formal.syntax import NotExportable, lean_name
from mathforge.root_isolation import ROOT_VARIABLE

from . import cases_algebra, cases_discrete, cases_linalg, cases_ntheory, cases_primes, cases_series

MODULES = {"ntheory": cases_ntheory, "primes": cases_primes, "discrete": cases_discrete, "algebra": cases_algebra,
           "linalg": cases_linalg, "series": cases_series}
assert tuple(MODULES) == AREAS
MIN_CASES = 3
NAME_PATTERN = re.compile(r"mf_[a-z0-9_]+_[0-9a-f]{10}")
AREAS_ENV = "MATHFORGE_LEAN_AREAS"
LEAN_TIMEOUT = 1800.0               # seconds for one combined compile
MAX_BATCH_BYTES = MAX_SOURCE_BYTES  # the largest combined source; more documents are split into several compiles
_CONTROL = " : (2 : ℕ) + 2 = 4"
CONTROL = LeanDocument("control", theorems=(LeanTheorem(name=lean_name("control", _CONTROL), statement=_CONTROL,
                                                        proof="by\n  norm_num", proves="2 + 2 = 4"),))
_TABLES = {"CASES": "cases", "GOLDEN": "golden", "WRONG": "wrong", "AREA_OF": "area_of"}
_THEOREM_LINE = re.compile(r"theorem ([A-Za-z_][A-Za-z0-9_]*)")
_SHOWS_NOTHING = ("rejected", "unavailable", "timeout")
_CONTEXT_MESSAGES = 3
_CONTEXT_CHARS = 300
# The uids of the symbols that a case creates: (first, step) of a counter, as canonical UUID strings, whose text order
# is their numeric order. The two ranges never meet, so a uid found in both runs of a case was made outside them.
ASCENDING = (1 << 100, 1)
DESCENDING = (1 << 120, -1)
_FIXED_UIDS = frozenset({ROOT_VARIABLE.uid})   # symbols that MathForge itself makes once, with a fixed uid
HASH_SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)           # the PYTHONHASHSEED values of check_hash_seeds
HASH_WORKERS = 4                                # fresh processes at a time
HASH_TIMEOUT = 1800.0                           # seconds for one fresh process
_HASH_PROGRAM = """\
import importlib, json, sys
cases = importlib.import_module(sys.argv[1])
if sys.argv[2]:
    module, _, function = sys.argv[2].partition(":")
    getattr(importlib.import_module(module), function)()
for export in cases.export_cases():
    source = None if export.document is None else export.document.source()
    print("MFCASE", json.dumps([export.operation, export.index, source]))
"""


@dataclass(frozen=True)
class Catalogue:
    cases: dict[str, Any]       # operation -> CASES entry (a tuple of functions when well formed)
    golden: dict[str, Any]      # operation -> GOLDEN entry
    wrong: dict[str, Any]       # operation -> WRONG entry
    area_of: dict[str, str]     # operation -> the area whose CASES hold it
    stray: tuple[str, ...]      # problems: a GOLDEN or WRONG entry in a module whose CASES lack the operation


def merge() -> Catalogue:
    """The six case modules as they are now; an operation in the same table of two modules raises RuntimeError."""
    tables: dict[str, dict[str, Any]] = {"CASES": {}, "GOLDEN": {}, "WRONG": {}}
    owners: dict[str, dict[str, str]] = {name: {} for name in tables}
    stray = []
    for area, module in MODULES.items():
        for name, merged in tables.items():
            for operation, entry in getattr(module, name).items():
                if operation in merged:
                    raise RuntimeError(f"{operation} is in {name} of both cases_{owners[name][operation]}.py and "
                                       f"cases_{area}.py")
                merged[operation] = entry
                owners[name][operation] = area
                if name != "CASES" and operation not in module.CASES:
                    stray.append(f"{operation}: {name} of cases_{area}.py has it, but the CASES there do not")
    return Catalogue(cases=tables["CASES"], golden=tables["GOLDEN"], wrong=tables["WRONG"],
                     area_of=dict(owners["CASES"]), stray=tuple(stray))


def __getattr__(name: str) -> Any:
    """CASES, GOLDEN, WRONG and AREA_OF: the tables of merge(), as the modules are now."""
    if name in _TABLES:
        return getattr(merge(), _TABLES[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class Export:
    operation: str
    index: int                          # the position in CASES[operation]
    result: Any                         # what the case returned; None when it raised
    document: LeanDocument | None       # to_lean's document; None when the case or to_lean raised
    error: BaseException | None         # the exception of the case or of to_lean
    stage: str = ""                     # "case" when the case raised, "export" when to_lean did


@contextlib.contextmanager
def symbol_uids(order: tuple[int, int] | None) -> Iterator[None]:
    """Within the block, every new Symbol gets the next uid of the counter order = (first, step); None changes
    nothing, so the uids are random."""
    if order is None:
        yield
        return
    first, step = order
    counter = itertools.count()
    with patch.object(model, "uuid4", lambda: uuid.UUID(int=first + step * next(counter))):
        yield


def _run_case(operation: str, index: int, case: Any, order: tuple[int, int] | None = ASCENDING) -> Export:
    """The case and its export, with the uids of the symbols they create taken from order (see symbol_uids)."""
    with symbol_uids(order):
        try:
            result = case()
        except Exception as error:
            return Export(operation, index, None, None, error, "case")
        try:
            document = to_lean(result)
        except Exception as error:
            return Export(operation, index, result, None, error, "export")
    return Export(operation, index, result, document, None)


def export_cases(catalogue: Catalogue | None = None, operations: Sequence[str] | None = None) -> tuple[Export, ...]:
    """Every case (of the given operations, or of all) run once and exported with to_lean, by operation and index;
    the symbols of each case get the uids of ASCENDING, counted afresh for every case."""
    catalogue = merge() if catalogue is None else catalogue
    chosen = sorted(catalogue.cases) if operations is None else sorted(set(operations) & set(catalogue.cases))
    found = []
    for operation in chosen:
        cases = catalogue.cases[operation]
        if type(cases) is tuple:  # check_coverage reports any other shape.
            found += [_run_case(operation, index, case) for index, case in enumerate(cases)]
    return tuple(found)


def _symbols_of(value: Any) -> dict[str, str]:
    """uid -> name of every Symbol inside a value: tuples, lists, sets, dicts and dataclasses are searched."""
    found: dict[str, str] = {}
    pending, seen = [value], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if type(current) is model.Symbol:
            found[current.uid] = current.name
        elif isinstance(current, (tuple, list, set, frozenset)):
            pending.extend(current)
        elif isinstance(current, dict):
            pending.extend(current.items())
        elif dataclasses.is_dataclass(current) and not isinstance(current, type):
            pending.extend(getattr(current, item.name) for item in dataclasses.fields(current))
    return found


def _inputs_of(result: Any) -> Any:
    """The request of a Result, or None."""
    request = getattr(result, "request", None) if isinstance(result, Result) else None
    return request if isinstance(request, OperationRequest) else None


def _same(first: Any, second: Any) -> bool:
    try:
        return bool(first == second)
    except Exception:
        return False


def _inputs(catalogue: Catalogue | None, exports: Sequence[Export] | None) -> tuple[Catalogue, Sequence[Export]]:
    catalogue = merge() if catalogue is None else catalogue
    return catalogue, export_cases(catalogue) if exports is None else exports


def _describe(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def _short(value: Any, limit: int = 200) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[:limit] + " […]"


def _statements(document: LeanDocument) -> tuple[str, ...]:
    return tuple(item.statement for item in document.theorems)


def _exporter_areas() -> dict[str, str]:
    """Operation -> the area of its exporter module (the first, when several register it)."""
    found: dict[str, str] = {}
    for area in AREAS:
        for operation in importlib.import_module(f"mathforge.formal.exporters.{area}").EXPORTERS:
            found.setdefault(operation, area)
    return found


def _distinct_inputs(exports: Sequence[Export]) -> dict[str, tuple[int, int]]:
    """Operation -> (cases that returned a Result with a request, distinct requests among them). export_cases gives
    the symbols of every case the same uids, so one input built twice is one request."""
    requests: dict[str, list[Any]] = {}
    for export in exports:
        request = _inputs_of(export.result)
        if request is not None:
            requests.setdefault(export.operation, []).append(request)
    found = {}
    for operation, made in requests.items():
        unique: list[Any] = []
        for request in made:
            if not any(_same(request, other) for other in unique):
                unique.append(request)
        found[operation] = (len(made), len(unique))
    return found


def check_coverage(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None) -> list[str]:
    """Exporters and cases match one to one, in the same area; each operation has MIN_CASES cases with MIN_CASES
    distinct inputs, and its GOLDEN and WRONG entries, in the right shapes."""
    catalogue, exports = _inputs(catalogue, exports)
    problems = list(catalogue.stray)
    cased = set(catalogue.cases)
    try:
        exportable = set(exportable_operations())
    except Exception as error:
        problems.append(f"the exporters cannot be merged: {_describe(error)}")
    else:
        problems += [f"{operation}: an exporter, but no CASES" for operation in sorted(exportable - cased)]
        problems += [f"{operation}: CASES, but no exporter" for operation in sorted(cased - exportable)]
        areas = _exporter_areas()
        for operation, area in sorted(catalogue.area_of.items()):
            if areas.get(operation, area) != area:
                problems.append(f"{operation}: the exporter is in exporters/{areas[operation]}.py, the cases in "
                                f"cases_{area}.py")
    distinct = _distinct_inputs(exports)
    for operation, cases in sorted(catalogue.cases.items()):
        made, unique = distinct.get(operation, (0, 0))
        if type(cases) is not tuple or not all(callable(case) for case in cases):
            problems.append(f"{operation}: CASES[{operation!r}] must be a tuple of functions that return a Result")
        elif len(cases) < MIN_CASES:
            problems.append(f"{operation}: {len(cases)} cases; at least {MIN_CASES} are needed")
        elif made >= MIN_CASES and unique < MIN_CASES:  # Fewer Results: check_exports reports the cases that failed.
            problems.append(f"{operation}: the {len(cases)} cases hold {unique} distinct "
                            f"{'input' if unique == 1 else 'inputs'}; at least {MIN_CASES} are needed")
    for name, table in (("GOLDEN", catalogue.golden), ("WRONG", catalogue.wrong)):
        problems += [f"{operation}: CASES, but no {name} entry" for operation in sorted(cased - set(table))]
        problems += [f"{operation}: a {name} entry, but no CASES" for operation in sorted(set(table) - cased)]
    for operation, statements in sorted(catalogue.golden.items()):
        if type(statements) is not tuple or not statements or not all(type(item) is str for item in statements):
            problems.append(f"{operation}: GOLDEN[{operation!r}] must be a non-empty tuple of statements, not "
                            f"{_short(statements)}")
    for operation, function in sorted(catalogue.wrong.items()):
        if not callable(function):
            problems.append(f"{operation}: WRONG[{operation!r}] must be a function, not {_short(function)}")
    return problems


def check_golden(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None) -> list[str]:
    """The statements of to_lean(CASES[op][0]()) are GOLDEN[op]."""
    catalogue, exports = _inputs(catalogue, exports)
    first = {export.operation: export for export in exports if export.index == 0}
    problems = []
    for operation, statements in sorted(catalogue.golden.items()):
        export = first.get(operation)
        if export is None:
            continue  # No cases: check_coverage reports it.
        if export.document is None:
            problems.append(f"{operation}[0]: no document to compare with GOLDEN"
                            + (f" ({_describe(export.error)})" if export.error is not None else ""))
        elif _statements(export.document) != statements:
            problems.append(f"{operation}: the statements of CASES[{operation!r}][0]() are "
                            f"{_statements(export.document)!r}; GOLDEN has {statements!r}")
    return problems


def check_exports(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None) -> list[str]:
    """Every case returns a Result of its operation and exports; only a later case may be refused as too_large."""
    _, exports = _inputs(catalogue, exports)
    problems = []
    for export in exports:
        where = f"{export.operation}[{export.index}]"
        if export.stage == "case":
            problems.append(f"{where}: the case raised {_describe(export.error)}")
            continue
        if not isinstance(export.result, Result):
            problems.append(f"{where}: the case returned a {type(export.result).__name__}, not a Result")
            continue
        operation = getattr(export.result.request, "operation", None)
        if operation != export.operation:
            problems.append(f"{where}: the case is a Result of {operation}, not of {export.operation}")
            continue
        if export.error is None:
            continue
        if isinstance(export.error, NotExportable) and export.error.reason == "too_large":
            if export.index == 0:
                problems.append(f"{where}: the first case must export, since GOLDEN and WRONG use it, but it is "
                                f"{export.error}")
            continue
        problems.append(f"{where}: to_lean raised {_describe(export.error)}")
    return problems


def _first_difference(first: str, second: str) -> str:
    for number, (one, two) in enumerate(zip(first.split("\n"), second.split("\n")), 1):
        if one != two:
            return f"line {number}: {one!r} and {two!r}"
    return "one source is longer"


_RERUNS = (("with its symbols' uids in descending order", DESCENDING), ("with random symbol uids", None))


def check_determinism(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None) -> list[str]:
    """The case run again with its symbols' uids in descending order, and again with random uids, gives the source of
    its export (whose uids ascend); no symbol of the case's request is shared by two calls of the case."""
    catalogue, exports = _inputs(catalogue, exports)
    problems = []
    for export in exports:
        cases = catalogue.cases.get(export.operation)
        if export.document is None or type(cases) is not tuple or export.index >= len(cases):
            continue
        where = f"{export.operation}[{export.index}]"
        source = export.document.source()
        for label, order in _RERUNS:
            again = _run_case(export.operation, export.index, cases[export.index], order)
            if order is DESCENDING and again.result is not None:
                symbols = _symbols_of(_inputs_of(export.result))
                shared = sorted(name for uid, name in _symbols_of(_inputs_of(again.result)).items()
                                if uid in symbols and uid not in _FIXED_UIDS)
                if shared:
                    problems.append(f"{where}: two calls of the case share the symbols {', '.join(shared)}, so their "
                                    "uids cannot change; build every symbol inside the case function")
            if again.error is not None:
                problems.append(f"{where}: the case run again {label} raised {_describe(again.error)}")
                break
            other = again.document.source()
            if other != source:
                problems.append(f"{where}: the case run again {label} gives another source, first at "
                                f"{_first_difference(source, other)}")
                break
    return problems


def check_wrong_values(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None) -> list[str]:
    """WRONG[op] gives another value of the same type, and its statements differ unless it is refused."""
    catalogue = merge() if catalogue is None else catalogue
    problems = []
    for operation, wrong in sorted(catalogue.wrong.items()):
        cases = catalogue.cases.get(operation)
        if type(cases) is not tuple or not cases or not callable(wrong):
            continue  # check_coverage reports it.
        try:
            result = cases[0]()
            arguments, value, evidence = dict(result.request.arguments), result.value, evidence_of(result)
        except Exception as error:
            problems.append(f"{operation}: CASES[{operation!r}][0]() gives no Result to change: {_describe(error)}")
            continue
        try:
            false = wrong(value)
            same = bool(false == value)
        except Exception as error:
            problems.append(f"{operation}: WRONG[{operation!r}] raised {_describe(error)}")
            continue
        if same:
            problems.append(f"{operation}: WRONG[{operation!r}] returned the true value {_short(value)}")
            continue
        if type(false) is not type(value):
            problems.append(f"{operation}: WRONG[{operation!r}] returned a value of type {type(false).__name__}; the "
                            f"true value has type {type(value).__name__}")
            continue
        try:
            right = export_value(operation, arguments, value, evidence)
        except Exception as error:
            problems.append(f"{operation}: the true value of CASES[{operation!r}][0]() does not export: "
                            f"{_describe(error)}")
            continue
        try:
            other = export_value(operation, arguments, false, evidence)
        except NotExportable:
            continue  # Refused: the wrong value cannot become a theorem.
        except Exception as error:
            problems.append(f"{operation}: the wrong value {_short(false)} raised {_describe(error)}")
            continue
        if _statements(other) == _statements(right):
            problems.append(f"{operation}: the statements do not depend on the value: the wrong value "
                            f"{_short(false)} gives the same statements {_statements(right)!r}")
    return problems


def check_names(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None) -> list[str]:
    """Names match NAME_PATTERN, are lean_name(operation, statement), and no name stands for two statements."""
    _, exports = _inputs(catalogue, exports)
    problems = []
    seen: dict[str, tuple[str, str]] = {}
    for export in exports:
        if export.document is None:
            continue
        where = f"{export.operation}[{export.index}]"
        for item in export.document.theorems:
            if not NAME_PATTERN.fullmatch(item.name):
                problems.append(f"{where}: the theorem name {item.name} does not match mf_<operation>_<10 hex digits>")
            expected = lean_name(export.operation, item.statement)
            if item.name != expected:
                problems.append(f"{where}: the name {item.name} is not lean_name({export.operation!r}, statement) = "
                                f"{expected}")
            known = seen.setdefault(item.name, (item.statement, where))
            if known[0] != item.statement:
                problems.append(f"{where}: the name {item.name} names two statements: {known[0]!r} ({known[1]}) and "
                                f"{item.statement!r}")
    return problems


def _scan_problems(where: str, source: str) -> list[str]:
    problems = []
    token = scan_source(source)
    if token is not None:
        problems.append(f"{where}: the security scan rejects the source: {token}")
    size = len(source.encode("utf-8"))
    if size > MAX_SOURCE_BYTES:
        problems.append(f"{where}: the source has {size} bytes; check_lean takes at most {MAX_SOURCE_BYTES}")
    return problems


def check_scan(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None) -> list[str]:
    """Every source, and every combined source that the compile test runs, passes the runner's security scan and fits
    its size limit: some rules read the whole file ("config :=" in a file that uses linarith), so documents that pass
    alone can fail together."""
    catalogue, exports = _inputs(catalogue, exports)
    problems = []
    for export in exports:
        if export.document is not None:
            problems += _scan_problems(f"{export.operation}[{export.index}]", export.document.source())
    for area in AREAS:
        for plan in (plan_cases(area, catalogue, exports), plan_wrong(area, catalogue)):
            if not plan.documents:
                continue
            try:
                sources = plan_sources(plan)
            except Exception as error:
                problems.append(f"{area} {plan.kind}: the combined source cannot be written: {_describe(error)}")
                continue
            for label, batch, source in sources:
                operations = ", ".join(sorted({document.operation for document in batch}))
                problems += [f"{problem} (the combined source of {operations} that the compile test runs)"
                             for problem in _scan_problems(label, source)]
    return problems


CHECKS: tuple[Callable[..., list[str]], ...] = (check_coverage, check_golden, check_exports, check_determinism,
                                                check_wrong_values, check_names, check_scan)


def _source_root() -> Path:
    """The directory that holds the top package of this module (the repository root for tests.v10.formal_cases)."""
    return Path(__file__).resolve().parents[len(__name__.split(".")) - 1]


def _export_in_process(seed: int, setup: str) -> tuple[dict[tuple[str, int], str | None] | None, str]:
    """(operation, index) -> source of export_cases() in a fresh process under PYTHONHASHSEED=seed, or None and the
    reason it failed."""
    root = _source_root()
    paths = [str(Path(mathforge.__file__).resolve().parents[1]), str(root)]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONHASHSEED=str(seed),
                       PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    try:
        completed = subprocess.run([sys.executable, "-c", _HASH_PROGRAM, __name__, setup], cwd=root,
                                   env=environment, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=HASH_TIMEOUT)
    except subprocess.TimeoutExpired:
        return None, f"no answer within {HASH_TIMEOUT:g} seconds"
    if completed.returncode != 0:
        tail = " ".join(completed.stderr.strip().split("\n")[-3:])
        return None, f"exit code {completed.returncode}: {tail}"
    found: dict[tuple[str, int], str | None] = {}
    try:
        for line in completed.stdout.splitlines():
            if line.startswith("MFCASE "):  # Anything else is what a case printed.
                operation, index, source = json.loads(line[len("MFCASE "):])
                found[(operation, index)] = source
    except (ValueError, TypeError) as error:
        return None, f"unreadable output: {_describe(error)}"
    return found, ""


def check_hash_seeds(catalogue: Catalogue | None = None, exports: Sequence[Export] | None = None, *,
                     seeds: Sequence[int] = HASH_SEEDS, setup: str = "") -> list[str]:
    """Every case exported in a fresh process for each PYTHONHASHSEED of seeds gives the source of this process's
    export (both number the symbols' uids alike, so only an order that follows the hashes of strings, as a set's
    does, can differ).

    The fresh processes import the case and exporter modules as they are on disk; setup ("module:function") is called
    there first, to patch them as the caller patched them here. Nothing runs when there is no case.
    """
    _, exports = _inputs(catalogue, exports)
    here = {(export.operation, export.index): None if export.document is None else export.document.source()
            for export in exports}
    if not here:
        return []
    with concurrent.futures.ThreadPoolExecutor(min(HASH_WORKERS, len(seeds))) as pool:
        answers = list(zip(seeds, pool.map(lambda seed: _export_in_process(seed, setup), seeds)))
    problems = []
    reported: set[tuple[str, int]] = set()
    for seed, (there, failure) in answers:
        if there is None:
            problems.append(f"PYTHONHASHSEED={seed}: the export in a fresh process failed: {failure}")
            continue
        for key in sorted(set(here) | set(there)):
            if key in reported:
                continue
            where = f"{key[0]}[{key[1]}]"
            if key not in here or key not in there:
                problems.append(f"{where}: a case of only one process (here: {key in here}; under "
                                f"PYTHONHASHSEED={seed}: {key in there}); patch the fresh process with setup")
            elif here[key] != there[key]:
                if here[key] is None or there[key] is None:
                    difference = "it exports in one process only"
                else:
                    difference = f"first at {_first_difference(here[key], there[key])}"
                problems.append(f"{where}: the source here and the source under PYTHONHASHSEED={seed} differ, "
                                f"{difference}; an order follows the hashes of strings, as a set's does")
            else:
                continue
            reported.add(key)
    return problems


def all_problems(catalogue: Catalogue | None = None) -> list[str]:
    """The problems of every check, in the order of CHECKS; a failed merge is the one problem."""
    try:
        catalogue = merge() if catalogue is None else catalogue
    except RuntimeError as error:
        return [f"the case modules cannot be merged: {error}"]
    exports = export_cases(catalogue)
    return [problem for check in CHECKS for problem in check(catalogue, exports)]


# --- The compile -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CompilePlan:
    area: str
    kind: str                                         # "cases" or "wrong"
    operations: tuple[str, ...]                       # the area's operations that have CASES, sorted
    documents: tuple[LeanDocument, ...]
    owners: dict[str, tuple[tuple[str, int], ...]]   # theorem name -> the (operation, case index) pairs that wrote it
    refused: tuple[str, ...] = ()                     # "wrong": operations whose wrong value raised NotExportable
    problems: tuple[str, ...] = ()                    # found while planning
    wrong_values: dict[str, Any] = field(default_factory=dict)   # "wrong": operation -> the wrong value


@dataclass(frozen=True)
class CompileRun:
    plan: CompilePlan
    sources: tuple[str, ...]          # one combined source per batch
    reports: tuple[LeanReport, ...]   # check_lean's report of each source
    problems: tuple[str, ...]


def _area_operations(catalogue: Catalogue, area: str) -> tuple[str, ...]:
    return tuple(sorted(operation for operation, owner in catalogue.area_of.items() if owner == area))


def _owners(pairs: Sequence[tuple[LeanDocument, tuple[str, int]]]) -> dict[str, tuple[tuple[str, int], ...]]:
    found: dict[str, list[tuple[str, int]]] = {}
    for document, owner in pairs:
        for item in document.theorems:
            found.setdefault(item.name, []).append(owner)
    return {name: tuple(owners) for name, owners in found.items()}


def plan_cases(area: str, catalogue: Catalogue | None = None,
               exports: Sequence[Export] | None = None) -> CompilePlan:
    """The documents of every case of an area that exports (a case refused as too_large is left out)."""
    catalogue = merge() if catalogue is None else catalogue
    operations = _area_operations(catalogue, area)
    exports = export_cases(catalogue, operations) if exports is None else exports
    pairs = [(export.document, (export.operation, export.index)) for export in exports
             if export.operation in operations and export.document is not None]
    problems = (f"{area}: the area has cases, but none of them exports a document",) if operations and not pairs else ()
    return CompilePlan(area=area, kind="cases", operations=operations,
                       documents=tuple(document for document, _ in pairs), owners=_owners(pairs), problems=problems)


def plan_wrong(area: str, catalogue: Catalogue | None = None) -> CompilePlan:
    """For each operation of an area, the document of WRONG[op] applied to the value of CASES[op][0]()."""
    catalogue = merge() if catalogue is None else catalogue
    operations = _area_operations(catalogue, area)
    pairs, refused, problems, values = [], [], [], {}
    for operation in operations:
        cases, wrong = catalogue.cases[operation], catalogue.wrong.get(operation)
        if type(cases) is not tuple or not cases or not callable(wrong):
            problems.append(f"{operation}: no first case or no WRONG function to compile")
            continue
        try:
            result = cases[0]()
            false = wrong(result.value)
            document = export_value(operation, dict(result.request.arguments), false, evidence_of(result))
        except NotExportable:
            refused.append(operation)
            continue
        except Exception as error:
            problems.append(f"{operation}: the wrong value has no document: {_describe(error)}")
            continue
        pairs.append((document, (operation, 0)))
        values[operation] = false
    return CompilePlan(area=area, kind="wrong", operations=operations,
                       documents=tuple(document for document, _ in pairs), owners=_owners(pairs),
                       refused=tuple(refused), problems=tuple(problems), wrong_values=values)


def _size(documents: Sequence[LeanDocument]) -> int:
    return len(combined_source(documents).encode("utf-8"))


def batches(documents: Sequence[LeanDocument], limit: int,
            fixed: Sequence[LeanDocument] = ()) -> list[list[LeanDocument]]:
    """The documents in order, cut into runs whose combined source (with the fixed documents first) fits the limit;
    a document too large on its own still gets a run of its own."""
    found: list[list[LeanDocument]] = []
    current: list[LeanDocument] = []
    for document in documents:
        if current and _size([*fixed, *current, document]) > limit:
            found.append(current)
            current = []
        current.append(document)
    if current:
        found.append(current)
    return found


def _spans(source: str) -> dict[str, tuple[int, int]]:
    """Theorem name -> its first and last line in a combined source: from its doc comment to the next one."""
    lines = source.split("\n")
    starts = []
    for number, line in enumerate(lines, 1):
        match = _THEOREM_LINE.match(line)
        if match:
            starts.append((number, match.group(1)))
    spans = {}
    for position, (number, name) in enumerate(starts):
        end = starts[position + 1][0] - 2 if position + 1 < len(starts) else len(lines)
        spans[name] = (number - 1, end)
    return spans


def _context(messages: Sequence[LeanMessage]) -> str:
    """Up to _CONTEXT_MESSAGES of Lean's messages, one line each."""
    parts = []
    for message in messages[:_CONTEXT_MESSAGES]:
        text = " ".join(message.text.split())
        if len(text) > _CONTEXT_CHARS:
            text = text[:_CONTEXT_CHARS] + " […]"
        parts.append(f"line {message.line}: {message.severity}: {text}")
    return "; Lean: " + " | ".join(parts) if parts else ""


def _within(report: LeanReport, span: tuple[int, int] | None) -> list[LeanMessage]:
    if span is None:
        return []
    return [message for message in report.messages if span[0] <= message.line <= span[1]]


def _verdict(report: LeanReport) -> str:
    return f"status {report.status}, reason {report.reason or 'none'}"


def _judge_cases(plan: CompilePlan, batch: Sequence[LeanDocument], source: str, report: LeanReport,
                 label: str) -> list[str]:
    if report.status in _SHOWS_NOTHING:
        return [f"{label}: the compile shows nothing: {_verdict(report)}{_context(report.messages)}"]
    spans = _spans(source)
    problems = []
    written = {}
    for document in batch:
        for item in document.theorems:
            written.setdefault(item.name, item.statement)
    for name, statement in written.items():
        owners = ", ".join(f"{operation}[{index}]" for operation, index in plan.owners.get(name, ()))
        audit = report.theorem(name)
        context = _context(_within(report, spans.get(name)))
        if audit is None:
            problems.append(f"{label}: {owners} {name}{statement}: missing from Lean's report, so not proved "
                            f"({_verdict(report)}){context}")
        elif not audit.proved:
            problems.append(f"{label}: {owners} {name}{statement}: not proved, axioms {list(audit.axioms)}{context}")
    if not problems and not report.proved:
        problems.append(f"{label}: every theorem is proved, but the file is not: {_verdict(report)}"
                        f"{_context(report.messages)}")
    elif any(report.theorem(name) is None for name in written):
        # A compiler that stops before the end of the file says why in a message that belongs to no theorem.
        outside = [message for message in report.messages
                   if not any(first <= message.line <= last for first, last in spans.values())]
        if outside:
            problems.insert(0, f"{label}: the compile left theorems out of its report: {_verdict(report)}"
                               f"{_context(outside)}")
    return problems


def _judge_wrong(plan: CompilePlan, batch: Sequence[LeanDocument], report: LeanReport, label: str) -> list[str]:
    if report.status not in ("ok", "error"):
        return [f"{label}: the compile shows nothing: {_verdict(report)}{_context(report.messages)}"]
    control = CONTROL.theorems[0].name
    audit = report.theorem(control)
    if audit is None or not audit.proved:
        return [f"{label}: the control theorem {control} is not proved, so the compile shows nothing: "
                f"{_verdict(report)}{_context(report.messages)}"]
    problems = []
    for document in batch:
        audits = [report.theorem(item.name) for item in document.theorems]
        if all(audit is not None and audit.proved for audit in audits):
            value = plan.wrong_values.get(document.operation)
            problems.append(f"{label}: {document.operation}: every theorem was proved with the wrong value "
                            f"WRONG[{document.operation!r}](value) = {_short(value)}: {_statements(document)!r}")
    return problems


def plan_sources(plan: CompilePlan) -> list[tuple[str, list[LeanDocument], str]]:
    """(label, batch, combined source) of every compile of a plan, as run_compile compiles them: the documents in
    batches under MAX_BATCH_BYTES, with CONTROL first in a wrong-value plan. A name given to two statements raises
    ValueError (combined_source)."""
    fixed = (CONTROL,) if plan.kind == "wrong" else ()
    runs = batches(plan.documents, MAX_BATCH_BYTES, fixed)
    found = []
    for number, batch in enumerate(runs, 1):
        label = f"{plan.area} {plan.kind}" + (f" (batch {number} of {len(runs)})" if len(runs) > 1 else "")
        found.append((label, batch, combined_source([*fixed, *batch])))
    return found


def run_compile(plan: CompilePlan, check: Callable[..., LeanReport] | None = None,
                timeout: float = LEAN_TIMEOUT) -> CompileRun:
    """Compile a plan, one combined source per batch (plan_sources), with check(source, timeout=timeout) (check_lean
    by default), and judge the reports: see the module's documentation."""
    check = check_lean if check is None else check
    sources, reports, problems = [], [], []
    for label, batch, source in plan_sources(plan):
        report = check(source, timeout=timeout)
        sources.append(source)
        reports.append(report)
        if plan.kind == "cases":
            problems += _judge_cases(plan, batch, source, report, label)
        else:
            problems += _judge_wrong(plan, batch, report, label)
    return CompileRun(plan=plan, sources=tuple(sources), reports=tuple(reports), problems=tuple(problems))


def selected_areas(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The areas that MATHFORGE_LEAN_AREAS names (comma-separated), in the order of AREAS; all when it is unset or
    empty. An unknown name raises ValueError."""
    environ = os.environ if environ is None else environ
    names = [part.strip() for part in environ.get(AREAS_ENV, "").split(",") if part.strip()]
    if not names:
        return AREAS
    unknown = sorted(set(names) - set(AREAS))
    if unknown:
        raise ValueError(f"{AREAS_ENV} names unknown areas {', '.join(unknown)}; the areas are {', '.join(AREAS)}")
    return tuple(area for area in AREAS if area in names)
