"""The Lean gate (v0.10, Lean bridge): every case of every exporter area, compiled with the installed Lean.

    python tools/check_lean.py [--area A ...] [--workspace PATH] [--timeout S] [--report PATH] [--list]

The gate exports every case of tests/v10/cases_<area>.py with to_lean and compiles the documents of each area as one
combined source with check_lean (more than one only above the runner's source limit), through the functions that the
compile test uses (tests/v10/formal_cases.py: export_cases, plan_cases, plan_sources, run_compile). It prints one row
per operation: its cases; its theorems, counted once per distinct name over all its cases; how many of them Lean
proved with the standard axioms only; the compile seconds of its area; and what its theorems do not prove (the
not_proved items of its first case, and how many further items its other cases add). Every theorem that is not
proved or is missing from Lean's report is printed with its case, its statement and Lean's messages about it.
--report PATH writes the same as Markdown, with every not_proved item of every operation. --list prints the
operations and their numbers of cases; it compiles nothing and writes no report.

Exit status:
    0  every theorem of every case of the chosen areas is proved, every chosen area has at least one operation,
       every operation of those areas exports at least one document, and at least one theorem was compiled; a run
       of every area (no --area, or --area naming all of them) moreover needs at least MIN_OPERATIONS operations
       that exported a document whose every theorem Lean proved in this run, and a run with --area needs at least
       MIN_OPERATIONS operations exportable in all;
    1  a theorem is not proved or is missing from Lean's report, a compile shows nothing (the security scan rejected
       the source, the compile timed out), a case fails to export, an operation exports nothing, a chosen area has
       no operation, no theorem was compiled, or the operations fall short of MIN_OPERATIONS as above;
    2  Lean is not found (check_lean reports the status "unavailable"; compiling stops there, and a run that could
       not compile never counts as passed) or the command line is wrong.
--list exits 0. Only a run of every area is the gate: its verdict line says "Gate passed" when it exits 0. A run with
--area checks only some areas, so its verdict line begins "Partial run passed" or "Partial run failed", never "Gate".

main(argv, check=...) takes the compiler as an argument, so that tests can replace check_lean. The tool imports
tests/v10 as the package tests.v10: it puts the repository root on sys.path, and the checkout's src before it, so that
the exporters it compiles are the ones that the cases were written for.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import datetime
import importlib
import math
from pathlib import Path
import sys
from typing import Any

TOOLS = Path(__file__).resolve().parent
REPOSITORY = TOOLS.parent
for _entry in (REPOSITORY, REPOSITORY / "src"):  # src ends up first; also under `python -I`.
    if _entry.is_dir() and str(_entry) not in sys.path:
        sys.path.insert(0, str(_entry))

from mathforge.formal.document import LeanDocument  # noqa: E402
from mathforge.formal.export import AREAS, exportable_operations  # noqa: E402
from mathforge.formal.runner import LeanReport, check_lean  # noqa: E402

from tests.v10 import formal_cases  # noqa: E402

MIN_OPERATIONS = 30
DEFAULT_TIMEOUT = formal_cases.LEAN_TIMEOUT   # seconds for one combined compile
SETUP_COMMAND = "python -m mathforge.formal setup"
PROGRAM = "python tools/check_lean.py"
_MORE = " (+{} more)"


@dataclass
class Row:
    """One operation of the table."""

    area: str
    operation: str
    cases: int                                        # entries of CASES[operation] in this area's case module
    theorems: list[str] = field(default_factory=list)   # distinct theorem names, in case order
    proved: int = 0
    first_items: list[str] = field(default_factory=list)   # the not_proved items of its first exported case
    items: list[str] = field(default_factory=list)         # every distinct not_proved item, in case order
    refused: int = 0                                  # later cases refused as too_large (left out of the compile)
    seconds: float | None = None                      # the compile seconds of its area


@dataclass
class AreaRun:
    """One compiled area."""

    area: str
    rows: list[Row]
    seconds: float | None     # the sum over its compiles; None when nothing was compiled
    status: str               # "ok" when every compile's status is ok, otherwise the first other status
    compiles: int


@dataclass
class Gate:
    """What a run found; exit_code is 0, 1 or 2 as the module's documentation says."""

    areas: tuple[str, ...]
    timeout: float
    runs: list[AreaRun] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    exportable: int = 0
    toolchain: str = ""
    unavailable: LeanReport | None = None

    @property
    def full(self) -> bool:
        """Whether the run covers every area: only such a run is the gate."""
        return set(self.areas) == set(AREAS)

    @property
    def rows(self) -> list[Row]:
        return [row for run in self.runs for row in run.rows]

    @property
    def theorems(self) -> int:
        return sum(len(row.theorems) for row in self.rows)

    @property
    def proved(self) -> int:
        return sum(row.proved for row in self.rows)

    @property
    def proved_operations(self) -> int:
        """The operations that exported a document and whose every theorem Lean proved in this run."""
        return sum(1 for row in self.rows if row.theorems and row.proved == len(row.theorems))

    @property
    def exit_code(self) -> int:
        if self.unavailable is not None:
            return 2
        return 1 if self.problems else 0


class _Unavailable(Exception):
    """Raised through run_compile by the first report whose status is "unavailable"."""

    def __init__(self, report: LeanReport):
        super().__init__(report.reason)
        self.report = report


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number of seconds: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError(f"the timeout must be a positive number of seconds, not {text!r}")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROGRAM, description="Export every case of every exporter area with "
                                     "to_lean, compile one combined source per area with the installed Lean, and "
                                     "print one row per operation. Exit 0: every theorem proved; 1: a theorem not "
                                     "proved, nothing compiled or too few operations; 2: Lean not found or a usage "
                                     "error. Only a run of every area is the gate.")
    parser.add_argument("--area", action="extend", nargs="+", choices=AREAS, metavar="AREA",
                        help=f"compile only these areas, a partial run (repeatable; default: all of "
                             f"{', '.join(AREAS)})")
    parser.add_argument("--workspace", type=Path, metavar="PATH",
                        help="the Lean workspace (default: check_lean's default workspace)")
    parser.add_argument("--timeout", type=_seconds, default=DEFAULT_TIMEOUT, metavar="S",
                        help=f"seconds for one combined compile (default: {DEFAULT_TIMEOUT:g})")
    parser.add_argument("--report", type=Path, metavar="PATH", help="also write the result as Markdown to PATH")
    parser.add_argument("--list", action="store_true",
                        help="print the operations and their numbers of cases; compile nothing")
    return parser


def exporter_areas() -> dict[str, str]:
    """Operation -> the area whose exporter module registers it (the first, when several do)."""
    found: dict[str, str] = {}
    for area in AREAS:
        for operation in importlib.import_module(f"mathforge.formal.exporters.{area}").EXPORTERS:
            found.setdefault(operation, area)
    return found


def area_operations(area: str, catalogue: formal_cases.Catalogue, exporters: dict[str, str]) -> list[str]:
    """The operations of an area: those its exporter module registers and those its case module holds, sorted."""
    return sorted({op for op, owner in exporters.items() if owner == area}
                  | {op for op, owner in catalogue.area_of.items() if owner == area})


def _case_count(catalogue: formal_cases.Catalogue, area: str, operation: str) -> int:
    cases = catalogue.cases.get(operation) if catalogue.area_of.get(operation) == area else None
    return len(cases) if type(cases) is tuple else 0


def _distinct(values: Sequence[str], into: list[str]) -> None:
    into += [value for value in dict.fromkeys(values) if value not in into]


def _items(document: LeanDocument) -> list[str]:
    found: list[str] = []
    for item in document.theorems:
        _distinct(item.not_proved, found)
    return found


def _no_document(area: str, operation: str, cases: int, exporters: dict[str, str]) -> str:
    if operation not in exporters:
        why = "no exporter handles it"
    elif cases == 0:
        why = f"no case in tests/v10/cases_{area}.py exports it"
    else:
        why = f"none of its {cases} cases exports a document"
    return f"{area} {operation}: {why}, so nothing of it is proved"


def _run_area(area: str, catalogue: formal_cases.Catalogue, exporters: dict[str, str],
              compile_: Callable[..., LeanReport], gate: Gate) -> None:
    """Export, compile and judge one area; its rows and problems go into gate. Raises _Unavailable."""
    operations = area_operations(area, catalogue, exporters)
    if not operations:
        gate.problems.append(f"{area}: no exporter in mathforge.formal.exporters.{area} and no case in "
                             f"tests/v10/cases_{area}.py, so nothing of the area is compiled or proved")
    exports = formal_cases.export_cases(catalogue, [op for op in operations if catalogue.area_of.get(op) == area])
    plan = formal_cases.plan_cases(area, catalogue, exports)
    gate.problems += formal_cases.check_exports(catalogue, exports)
    gate.problems += plan.problems
    verdicts: dict[str, list[bool]] = {}
    reports: list[LeanReport] = []
    if plan.documents:
        run = formal_cases.run_compile(plan, compile_, gate.timeout)
        reports = list(run.reports)
        gate.problems += run.problems
        for (_, batch, _), report in zip(formal_cases.plan_sources(plan), run.reports):
            for document in batch:
                for item in document.theorems:
                    audit = report.theorem(item.name)
                    verdicts.setdefault(item.name, []).append(audit is not None and audit.proved)
        if not gate.toolchain:
            gate.toolchain = next((report.toolchain for report in reports if report.toolchain), "")
    measured = [report.seconds for report in reports if report.seconds is not None]
    seconds = round(sum(measured), 3) if measured else None
    rows = []
    for operation in operations:
        row = Row(area=area, operation=operation, cases=_case_count(catalogue, area, operation), seconds=seconds)
        documents = [export.document for export in exports
                     if export.operation == operation and export.document is not None]
        for document in documents:
            _distinct([item.name for item in document.theorems], row.theorems)
            _distinct(_items(document), row.items)
        if documents:
            row.first_items = _items(documents[0])
        row.proved = sum(1 for name in row.theorems if verdicts.get(name) and all(verdicts[name]))
        row.refused = sum(1 for export in exports if export.operation == operation and export.document is None
                          and getattr(export.error, "reason", None) == "too_large" and export.index > 0)
        if not documents:
            gate.problems.append(_no_document(area, operation, row.cases, exporters))
        rows.append(row)
    status = next((report.status for report in reports if report.status != "ok"), "ok" if reports else "none")
    gate.runs.append(AreaRun(area=area, rows=rows, seconds=seconds, status=status, compiles=len(reports)))


def run_gate(areas: Sequence[str], check: Callable[..., LeanReport], timeout: float,
             workspace: Path | None) -> Gate:
    """Compile the cases of the areas, in order; compiling stops at the first report that finds no Lean. A run that
    compiled no theorem, or (in a run of every area) proved fewer than MIN_OPERATIONS operations, has a problem."""
    gate = Gate(areas=tuple(areas), timeout=timeout)

    def compile_(source: str, timeout: float) -> LeanReport:
        report = check(source, timeout=timeout, workspace=workspace)
        if report.status == "unavailable":
            raise _Unavailable(report)
        return report

    try:
        catalogue = formal_cases.merge()
        exporters = exporter_areas()
        gate.exportable = len(exportable_operations())
    except (RuntimeError, TypeError, ValueError) as error:
        gate.problems.append(f"the cases or the exporters cannot be read: {type(error).__name__}: {error}")
        return gate
    if not gate.full and gate.exportable < MIN_OPERATIONS:
        gate.problems.append(f"{gate.exportable} operations are exportable; the gate needs at least "
                             f"{MIN_OPERATIONS}")
    for area in areas:
        try:
            _run_area(area, catalogue, exporters, compile_, gate)
        except _Unavailable as stop:
            gate.unavailable = stop.report
            return gate
    if gate.theorems == 0:
        gate.problems.append("no theorem was compiled, so nothing is proved")
    if gate.full and gate.proved_operations < MIN_OPERATIONS:
        gate.problems.append(f"{gate.proved_operations} operations exported a document whose every theorem Lean "
                             f"proved; the gate needs at least {MIN_OPERATIONS} ({gate.exportable} operations are "
                             "exportable)")
    return gate


# --- Output ------------------------------------------------------------------------------------------------------


def _number(seconds: float | None) -> str:
    return "-" if seconds is None else f"{seconds:.1f}"


def _not_proved(row: Row) -> str:
    text = "; ".join(row.first_items)
    more = len(row.items) - len(row.first_items)
    if more > 0:
        text += _MORE.format(more)
    if row.refused:
        text += ("; " if text else "") + f"{row.refused} later {'case' if row.refused == 1 else 'cases'} " \
                "refused as too large"
    return text


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], numeric: set[int]) -> list[str]:
    """Columns two spaces apart; numeric columns right-aligned; the last column unpadded."""
    widths = [max(len(str(line[index])) for line in (header, *rows)) for index in range(len(header))]
    lines = []
    for line in (header, *rows):
        cells = []
        for index, cell in enumerate(line):
            if index == len(line) - 1:
                cells.append(cell)
            elif index in numeric:
                cells.append(cell.rjust(widths[index]))
            else:
                cells.append(cell.ljust(widths[index]))
        lines.append("  ".join(cells).rstrip())
    return lines


def _operation_cells(row: Row) -> list[str]:
    return [row.area, row.operation, str(row.cases), str(len(row.theorems)), str(row.proved), _number(row.seconds),
            _not_proved(row)]


def _area_cells(run: AreaRun) -> list[str]:
    return [run.area, str(len(run.rows)), str(sum(row.cases for row in run.rows)),
            str(sum(len(row.theorems) for row in run.rows)), str(sum(row.proved for row in run.rows)),
            _number(run.seconds), run.status]


def _total_cells(gate: Gate) -> list[str]:
    measured = [run.seconds for run in gate.runs if run.seconds is not None]
    return ["total", str(len(gate.rows)), str(sum(row.cases for row in gate.rows)), str(gate.theorems),
            str(gate.proved), _number(sum(measured) if measured else None), ""]


def _unavailable_text(report: LeanReport) -> list[str]:
    lines = [f"Lean was not found, so nothing more was compiled: check_lean reported status {report.status} "
             f"(reason {report.reason or 'none'}). Install Lean and the workspace with {SETUP_COMMAND}, or name an "
             "installed workspace with --workspace."]
    lines += [" ".join(message.text.split()) for message in report.messages]
    return lines


def _run_name(gate: Gate) -> str:
    """The name of the run in the output: a run with --area is only a partial run, never the gate."""
    return "Gate" if gate.full else "Partial run"


def verdict(gate: Gate) -> str:
    """The last line of the output."""
    code = gate.exit_code
    name = _run_name(gate)
    if code == 2:
        return f"{name} failed: Lean was not found; exit code {code}."
    proved = f"{gate.proved} of {gate.theorems} theorems proved"
    if code == 0:
        if gate.full:
            return f"Gate passed: {proved}; exit code 0."
        return (f"Partial run passed: {proved} in {', '.join(gate.areas)}; only a run of every area is the gate; "
                "exit code 0.")
    count = len(gate.problems)
    return f"{name} failed: {proved}, {count} {'problem' if count == 1 else 'problems'}; exit code {code}."


def _operations_line(gate: Gate) -> str:
    checked = (f"Operations: {len(gate.rows)} checked in {len(gate.runs)} "
               f"{'area' if len(gate.runs) == 1 else 'areas'}")
    if gate.full:
        return (f"{checked}, {gate.proved_operations} of them with every theorem proved; {gate.exportable} "
                f"exportable in all (the gate needs at least {MIN_OPERATIONS} proved).")
    return (f"{checked} (a partial run: the gate is a run of every area, with at least {MIN_OPERATIONS} operations "
            f"proved); {gate.exportable} exportable in all.")


def console(gate: Gate) -> str:
    lines = [f"Lean gate: every case of {', '.join(gate.areas)} exported with to_lean and compiled as one combined "
             "source per area.",
             f"Toolchain: {gate.toolchain or 'none'}; timeout {gate.timeout:g} s per compile.", ""]
    if gate.rows:
        lines += _table(("area", "operation", "cases", "theorems", "proved", "seconds", "not proved"),
                        [_operation_cells(row) for row in gate.rows], {2, 3, 4, 5})
        lines.append("")
        lines += _table(("area", "operations", "cases", "theorems", "proved", "seconds", "status"),
                        [*(_area_cells(run) for run in gate.runs), _total_cells(gate)], {1, 2, 3, 4, 5})
        lines.append("")
    if gate.unavailable is not None:
        lines += [*_unavailable_text(gate.unavailable), ""]
    if gate.problems:
        lines.append(f"Problems ({len(gate.problems)}):")
        lines += [f"  {problem}" for problem in gate.problems]
        lines.append("")
    lines.append(_operations_line(gate))
    lines.append(verdict(gate))
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _markdown_table(header: Sequence[str], align: str, rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows]
    return [line.replace("|  |", "| |") for line in lines]


def markdown(gate: Gate, today: datetime.date) -> str:
    code = gate.exit_code
    passed = "passed" if code == 0 else "failed"
    if gate.full:
        operations = (f"{len(gate.rows)} operations checked, {gate.proved_operations} of them with every theorem "
                      f"proved (at least {MIN_OPERATIONS} required), {gate.exportable} exportable in all.")
    else:
        operations = (f"{len(gate.rows)} operations checked in {', '.join(gate.areas)} only, {gate.exportable} "
                      f"exportable in all; only a run of every area, with at least {MIN_OPERATIONS} operations "
                      "proved, is the gate.")
    lines = ["# Lean gate report", "",
             f"`{PROGRAM}` on {today.isoformat()} (UTC): every case of {', '.join(gate.areas)} exported with "
             f"`to_lean` and compiled with {gate.toolchain or 'no toolchain'}, one combined source per area "
             f"(timeout {gate.timeout:g} s per compile).", "",
             f"**{_run_name(gate)} {passed} (exit code {code}):** {gate.proved} of {gate.theorems} theorems proved; "
             f"{operations}", ""]
    if gate.unavailable is not None:
        lines += [*_unavailable_text(gate.unavailable), ""]
    if gate.rows:
        lines += ["## Areas", ""]
        lines += _markdown_table(("Area", "Operations", "Cases", "Theorems", "Proved", "Compile seconds", "Status"),
                                 ("---", "---:", "---:", "---:", "---:", "---:", "---"),
                                 [*(_area_cells(run) for run in gate.runs), _total_cells(gate)])
        lines += ["", "## Operations", "",
                  "Theorems are counted once per distinct statement over all cases of the operation; the seconds are "
                  "those of its area's compile; \"Not proved\" gives the items of its first case.", ""]
        lines += _markdown_table(("Area", "Operation", "Cases", "Theorems", "Proved", "Area seconds", "Not proved"),
                                 ("---", "---", "---:", "---:", "---:", "---:", "---"),
                                 [_operation_cells(row) for row in gate.rows])
        lines.append("")
    lines += ["## Problems", ""]
    if gate.problems:
        lines += ["```text", *gate.problems, "```"]
    else:
        lines.append("None.")
    lines.append("")
    stated = [row for row in gate.rows if row.items]
    if stated:
        lines += ["## What the theorems do not prove", "",
                  "Every `not_proved` item of every case, by operation; the theorems of the other operations list "
                  "none.", ""]
        lines += [f"- `{row.operation}`: {'; '.join(row.items)}." for row in stated]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def write_report(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def list_operations(areas: Sequence[str]) -> int:
    try:
        catalogue = formal_cases.merge()
        exporters = exporter_areas()
    except (RuntimeError, TypeError, ValueError) as error:
        print(f"The cases or the exporters cannot be read: {type(error).__name__}: {error}")
        return 1
    rows = [(area, operation, str(_case_count(catalogue, area, operation)))
            for area in areas for operation in area_operations(area, catalogue, exporters)]
    for line in _table(("area", "operation", "cases"), rows, {2}):
        print(line)
    cases = sum(int(row[2]) for row in rows)
    print(f"{len(rows)} operations, {cases} cases in {len(areas)} {'area' if len(areas) == 1 else 'areas'}; "
          "nothing compiled.")
    return 0


def main(argv: Sequence[str] | None = None, *, check: Callable[..., LeanReport] = check_lean) -> int:
    """Run the gate; the exit status as the module's documentation says. check replaces check_lean: it is called as
    check(source, timeout=seconds, workspace=path_or_None) and returns a LeanReport."""
    try:
        options = _parser().parse_args(argv)
    except SystemExit as stop:  # argparse has printed the usage and the error.
        return stop.code if isinstance(stop.code, int) else 2
    areas = tuple(area for area in AREAS if area in options.area) if options.area else AREAS
    if options.list:
        return list_operations(areas)
    gate = run_gate(areas, check, options.timeout, options.workspace)
    print(console(gate))
    if options.report is not None:
        try:
            write_report(options.report, markdown(gate, datetime.datetime.now(datetime.timezone.utc).date()))
        except OSError as error:
            print(f"The report could not be written to {options.report}: {error.strerror or error}")
            return max(gate.exit_code, 1)
        print(f"Report written to {options.report}.")
    return gate.exit_code


def _tolerant_streams() -> None:
    """Text that the console cannot encode (the ℤ of a statement) is escaped instead of stopping the tool."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure: Any = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")


if __name__ == "__main__":
    _tolerant_streams()
    sys.exit(main())
