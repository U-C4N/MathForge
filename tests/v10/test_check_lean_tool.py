"""tools/check_lean.py, the Lean gate: its exit codes, its table and its report, without Lean (v0.10, Lean bridge).

The gate exports every case of tests/v10/cases_<area>.py, compiles one combined source per area and prints one row
per operation. Its main takes the compiler as check=..., so these tests hand it stand-ins: FakeCheck reads the theorem
names of the combined source and proves them, except the ones it is told to leave unproved or out of the report, and
one test runs the real check_lean with the fake compiler of tests/v10/fake_lean.py. The real gate is
`python tools/check_lean.py` itself, with Lean installed. WorkflowTests read the lean job of the CI workflow: it must
run, with MATHFORGE_LEAN_TESTS=1, every test module that reads that variable.
"""

import contextlib
import fnmatch
import functools
import importlib
import importlib.util
import io
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from mathforge.formal.export import AREAS, exportable_operations
from mathforge.formal.runner import LeanMessage, LeanReport, TheoremAudit, check_lean

from . import fake_lean, formal_cases

REPOSITORY = Path(__file__).resolve().parents[2]
TOOL = REPOSITORY / "tools" / "check_lean.py"
THEOREM = re.compile(r"^theorem ([A-Za-z_][A-Za-z0-9_]*)", re.MULTILINE)
EXPORTER_MODULES = {area: importlib.import_module(f"mathforge.formal.exporters.{area}") for area in AREAS}


def load_tool():
    """tools/check_lean.py as a module (importing it compiles nothing), reading the cases through this package's
    formal_cases: under `discover -s tests` this package is v10, not tests.v10, and the tool's own import would be a
    second copy of the case modules, which the patches of only() would not reach."""
    spec = importlib.util.spec_from_file_location("check_lean_tool", TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolves the string annotations of the tool through it.
    spec.loader.exec_module(module)
    module.formal_cases = formal_cases
    return module


class FakeCheck:
    """A stand-in for check_lean: every theorem of the source is proved with the standard axioms, except those named
    in unproved (audited with sorryAx, with an error message on their line) and those named in missing (left out of
    the report, as Lean leaves out a theorem that the kernel rejected). status "unavailable", "rejected" or "timeout"
    gives the report of a compile that shows nothing. note is the runner's own message of a broken compile: like
    the runner's, it stands on line 1, which belongs to no theorem."""

    def __init__(self, unproved=(), missing=(), status="ok", seconds=12.5, note=""):
        self.unproved, self.missing, self.status, self.seconds = set(unproved), set(missing), status, seconds
        self.note = note
        self.calls = []

    def __call__(self, source, *, timeout=120.0, workspace=None):
        self.calls.append({"source": source, "timeout": timeout, "workspace": workspace})
        if self.status == "unavailable":
            return LeanReport(status="unavailable", proved=False, reason="no_toolchain", messages=(), theorems=(),
                              seconds=None, toolchain="")
        if self.status in ("rejected", "timeout"):
            reason = "unsafe_source:eval%" if self.status == "rejected" else "timeout"
            return LeanReport(status=self.status, proved=False, reason=reason, messages=(), theorems=(),
                              seconds=None if self.status == "rejected" else timeout, toolchain="fake")
        lines = source.split("\n")
        messages, theorems = [], []
        for number, line in enumerate(lines, 1):
            match = THEOREM.match(line)
            if not match:
                continue
            name = match.group(1)
            if name in self.unproved:
                messages.append(LeanMessage(severity="error", line=number + 1, column=2, end_line=None,
                                            end_column=None, text="unsolved goals"))
            if name not in self.missing:
                axioms = ("propext", "sorryAx") if name in self.unproved else ("propext",)
                theorems.append(TheoremAudit(name=name, axioms=axioms, proved=name not in self.unproved))
        broken = bool(self.unproved or self.missing & set(THEOREM.findall(source)))
        if broken and self.note:
            messages.insert(0, LeanMessage(severity="error", line=1, column=0, end_line=None, end_column=None,
                                           text=self.note))
        return LeanReport(status="error" if broken else "ok", proved=not broken,
                          reason="compile_error" if broken else "", messages=tuple(messages),
                          theorems=tuple(sorted(theorems, key=lambda audit: audit.name)), seconds=self.seconds,
                          toolchain="Fake Lean 0.0, Fake Mathlib")


def never(source, **options):
    raise AssertionError("the tool compiled something")


def first_theorem(operation):
    """The name and statement of the first theorem of CASES[operation][0]()."""
    export = formal_cases.export_cases(operations=[operation])[0]
    item = export.document.theorems[0]
    return item.name, item.statement


def case_theorems():
    """Operation -> the distinct theorem names of all its cases, as the gate counts them."""
    found = {}
    for export in formal_cases.export_cases():
        if export.document is not None:
            names = found.setdefault(export.operation, [])
            names += [item.name for item in export.document.theorems if item.name not in names]
    return found


@contextlib.contextmanager
def only(operations, extra_exporters=None):
    """The exporter registry and the case tables cut down to the given operations (with their real exporters and
    cases), plus extra_exporters ({area: {operation: exporter}}) that have no cases."""
    extra_exporters = extra_exporters or {}
    with contextlib.ExitStack() as stack:
        for area in AREAS:
            module = EXPORTER_MODULES[area]
            kept = {op: exporter for op, exporter in module.EXPORTERS.items() if op in operations}
            kept.update(extra_exporters.get(area, {}))
            stack.enter_context(patch.dict(module.EXPORTERS, kept, clear=True))
            tables = formal_cases.MODULES[area]
            for name in ("CASES", "GOLDEN", "WRONG"):
                table = getattr(tables, name)
                stack.enter_context(patch.dict(table, {op: entry for op, entry in table.items() if op in operations},
                                               clear=True))
        yield


def without(area):
    """The operations of every area but one: that area's exporters and cases are emptied."""
    return only({operation for operation, owner in formal_cases.AREA_OF.items() if owner != area})


class GateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tool = load_tool()
        cls.theorems = case_theorems()

    def run_tool(self, argv, check):
        """main(argv, check=check): its exit code and everything it printed."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = self.tool.main(argv, check=check)
        return code, output.getvalue()

    def row(self, output, area, operation):
        """The table row of an operation: its cells, split on runs of two or more spaces."""
        for line in output.splitlines():
            cells = re.split(r"\s{2,}", line.strip())
            if cells[:2] == [area, operation]:
                return cells
        self.fail(f"no row for {area} {operation} in:\n{output}")

    def test_every_theorem_proved_exits_0(self):
        check = FakeCheck()
        code, output = self.run_tool([], check)
        self.assertEqual(code, 0, output)
        plans = [formal_cases.plan_cases(area) for area in AREAS]
        self.assertEqual(len(check.calls), sum(len(formal_cases.plan_sources(plan)) for plan in plans))
        self.assertEqual({call["timeout"] for call in check.calls}, {formal_cases.LEAN_TIMEOUT})
        self.assertEqual({call["workspace"] for call in check.calls}, {None})
        areas = formal_cases.AREA_OF
        for operation in exportable_operations():
            with self.subTest(operation=operation):
                count = len(self.theorems[operation])
                cells = self.row(output, areas[operation], operation)
                self.assertEqual(cells[2:6], [str(len(formal_cases.CASES[operation])), str(count), str(count),
                                              "12.5"], output)
        total = sum(len(names) for names in self.theorems.values())
        self.assertIn(f"{total} of {total} theorems proved", output)
        self.assertEqual(output.splitlines()[-1], f"Gate passed: {total} of {total} theorems proved; exit code 0.")
        count = len(exportable_operations())
        self.assertIn(f"{count} checked in {len(AREAS)} areas, {count} of them with every theorem proved", output)
        self.assertIn("Fake Lean 0.0, Fake Mathlib", output)

    def test_the_not_proved_items_of_an_operation_are_shown(self):
        code, output = self.run_tool(["--area", "algebra"], FakeCheck())
        self.assertEqual(code, 0, output)
        items = formal_cases.export_cases(operations=["factor"])[0].document.theorems[0].not_proved
        self.assertTrue(items)
        self.assertIn(items[0], self.row(output, "algebra", "factor")[-1])

    def test_an_unproved_theorem_exits_1_and_is_named_with_its_reason(self):
        name, statement = first_theorem("integer_gcd")
        code, output = self.run_tool([], FakeCheck(unproved={name}))
        self.assertEqual(code, 1, output)
        problems = [line for line in output.splitlines() if name in line]
        self.assertTrue(problems, output)
        self.assertTrue(any("integer_gcd[0]" in line and "not proved" in line and "sorryAx" in line
                            and "unsolved goals" in line and statement in line for line in problems), output)
        count = len(self.theorems["integer_gcd"])
        self.assertEqual(self.row(output, "ntheory", "integer_gcd")[3:5], [str(count), str(count - 1)])
        self.assertNotIn("passed", output.splitlines()[-1])

    def test_a_theorem_missing_from_the_report_exits_1(self):
        name, _ = first_theorem("binomial")
        code, output = self.run_tool(["--area", "discrete"], FakeCheck(missing={name}))
        self.assertEqual(code, 1, output)
        self.assertTrue(any(name in line and "missing from Lean's report" in line for line in output.splitlines()),
                        output)
        count = len(self.theorems["binomial"])
        self.assertEqual(self.row(output, "discrete", "binomial")[3:5], [str(count), str(count - 1)])

    def test_a_compile_that_stops_early_shows_the_note_of_the_runner(self):
        """A compiler that stops before the end of the file reports no theorem after that point. Its reason is in a
        message on line 1, which belongs to no theorem: the gate prints it once, with the theorems left out."""
        name, _ = first_theorem("binomial")
        note = "The compiler exited with status 134."
        code, output = self.run_tool(["--area", "discrete"], FakeCheck(missing={name}, note=note))
        self.assertEqual(code, 1, output)
        lines = [line for line in output.splitlines() if note in line]
        self.assertEqual(len(lines), 1, output)
        self.assertIn("the compile left theorems out of its report", lines[0])
        self.assertTrue(any(name in line and "missing from Lean's report" in line for line in output.splitlines()),
                        output)
        code, output = self.run_tool(["--area", "discrete"], FakeCheck(note=note))
        self.assertEqual(code, 0, output)
        self.assertNotIn(note, output)

    def test_lean_not_found_exits_2_and_compiles_nothing_more(self):
        check = FakeCheck(status="unavailable")
        code, output = self.run_tool([], check)
        self.assertEqual(code, 2, output)
        self.assertEqual(len(check.calls), 1)
        self.assertIn("Lean was not found", output)
        self.assertIn("python -m mathforge.formal setup", output)
        self.assertNotIn("passed", output)

    def test_a_compile_that_shows_nothing_exits_1(self):
        for status in ("rejected", "timeout"):
            with self.subTest(status=status):
                code, output = self.run_tool(["--area", "series"], FakeCheck(status=status))
                self.assertEqual(code, 1, output)
                self.assertIn(f"status {status}", output)

    def test_a_file_that_is_not_proved_exits_1_even_when_every_listed_theorem_is(self):
        def unaudited(source, **options):
            report = FakeCheck()(source, **options)
            return LeanReport(status="ok", proved=False, reason="nonstandard_axiom:mf_extra", messages=(),
                              theorems=report.theorems, seconds=1.0, toolchain=report.toolchain)

        code, output = self.run_tool(["--area", "series"], unaudited)
        self.assertEqual(code, 1, output)
        self.assertIn("nonstandard_axiom:mf_extra", output)

    def test_list_prints_the_operations_and_their_cases_and_exits_0(self):
        code, output = self.run_tool(["--list"], never)
        self.assertEqual(code, 0, output)
        for operation, cases in formal_cases.CASES.items():
            with self.subTest(operation=operation):
                self.assertEqual(self.row(output, formal_cases.AREA_OF[operation], operation)[2], str(len(cases)))
        self.assertIn(f"{len(exportable_operations())} operations", output)

    def test_list_takes_the_area_filter(self):
        code, output = self.run_tool(["--list", "--area", "series", "linalg"], never)
        self.assertEqual(code, 0, output)
        self.row(output, "series", "geometric_sum")
        self.row(output, "linalg", "det")
        self.assertNotIn("integer_gcd", output)

    def test_fewer_than_30_operations_exits_1(self):
        with only({"integer_gcd", "integer_lcm", "binomial"}):
            code, output = self.run_tool([], FakeCheck())
        self.assertEqual(code, 1, output)
        self.assertIn("3 operations exported a document whose every theorem Lean proved; the gate needs at least 30 "
                      "(3 operations are exportable)", output)
        self.row(output, "ntheory", "integer_gcd")
        self.row(output, "discrete", "binomial")
        self.row(output, "total", "3")  # Three operations in all: the cases were cut down with the exporters.
        self.assertTrue(output.splitlines()[-1].startswith("Gate failed:"), output)

    def test_a_partial_run_needs_30_exportable_operations(self):
        with only({"integer_gcd", "integer_lcm", "binomial"}):
            code, output = self.run_tool(["--area", "ntheory"], FakeCheck())
        self.assertEqual(code, 1, output)
        self.assertIn("3 operations are exportable; the gate needs at least 30", output)
        self.assertTrue(output.splitlines()[-1].startswith("Partial run failed:"), output)

    def test_an_empty_area_exits_1_and_compiles_nothing(self):
        """--area naming an area whose exporters and cases are both empty: nothing is compiled, so nothing passes,
        with Lean installed or not."""
        for status in ("ok", "unavailable"):
            with self.subTest(status=status):
                check = FakeCheck(status=status)
                with without("series"):
                    code, output = self.run_tool(["--area", "series"], check)
                self.assertEqual(code, 1, output)
                self.assertEqual(check.calls, [])
                lines = output.splitlines()
                self.assertIn("  series: no exporter in mathforge.formal.exporters.series and no case in "
                              "tests/v10/cases_series.py, so nothing of the area is compiled or proved", lines)
                self.assertIn("  no theorem was compiled, so nothing is proved", lines)
                self.assertEqual(lines[-1], "Partial run failed: 0 of 0 theorems proved, 2 problems; exit code 1.")

    def test_a_run_of_every_area_with_an_empty_area_exits_1(self):
        check = FakeCheck()
        with without("series"):
            code, output = self.run_tool([], check)
        self.assertEqual(code, 1, output)
        self.assertEqual(len(check.calls), len(AREAS) - 1)
        self.assertIn("series: no exporter in mathforge.formal.exporters.series", output)
        self.assertNotIn("passed", output)

    def test_a_partial_run_is_never_called_the_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lean-report.md"
            code, output = self.run_tool(["--area", "series", "--report", str(path)], FakeCheck())
            text = path.read_text(encoding="utf-8")
        self.assertEqual(code, 0, output)
        total = sum(len(self.theorems[operation]) for operation, area in formal_cases.AREA_OF.items()
                    if area == "series")
        self.assertEqual(output.splitlines()[-2:], [f"Partial run passed: {total} of {total} theorems proved in "
                                                    "series; only a run of every area is the gate; exit code 0.",
                                                    f"Report written to {path}."])
        self.assertIn("(a partial run: the gate is a run of every area, with at least 30 operations proved)", output)
        self.assertIn("**Partial run passed (exit code 0):**", text)
        for shown in (output, text):
            self.assertNotIn("Gate passed", shown)

    def test_naming_every_area_is_the_gate(self):
        code, output = self.run_tool(["--area", *reversed(AREAS)], FakeCheck())
        self.assertEqual(code, 0, output)
        self.assertTrue(output.splitlines()[-1].startswith("Gate passed:"), output)

    def test_an_operation_without_cases_exits_1(self):
        def exporter(arguments, value, evidence):
            raise AssertionError("never called: the operation has no cases")

        with only(set(formal_cases.CASES), {"series": {"mystery_sum": exporter}}):
            code, output = self.run_tool(["--area", "series"], FakeCheck())
        self.assertEqual(code, 1, output)
        self.assertEqual(self.row(output, "series", "mystery_sum")[2:5], ["0", "0", "0"])
        self.assertTrue(any("mystery_sum" in line and "no case" in line for line in output.splitlines()), output)

    def test_the_area_filter_compiles_only_those_areas(self):
        check = FakeCheck()
        code, output = self.run_tool(["--area", "series", "--area", "linalg"], check)
        self.assertEqual(code, 0, output)
        self.assertEqual(len(check.calls), 2)
        self.row(output, "series", "sum_polynomial")
        self.row(output, "linalg", "trace")
        self.assertNotIn("integer_gcd", output)
        self.assertIn(f"{len(exportable_operations())} exportable", output)

    def test_timeout_and_workspace_reach_the_compiler(self):
        check = FakeCheck()
        with tempfile.TemporaryDirectory() as directory:
            code, output = self.run_tool(["--area", "series", "--timeout", "99.5", "--workspace", directory], check)
        self.assertEqual(code, 0, output)
        self.assertEqual([(call["timeout"], call["workspace"]) for call in check.calls], [(99.5, Path(directory))])

    def test_usage_errors_exit_2(self):
        for argv in (["--area", "nowhere"], ["--timeout", "0"], ["--timeout", "-5"], ["--timeout", "nan"],
                     ["--timeout", "soon"], ["--frobnicate"], ["--area"]):
            with self.subTest(argv=argv):
                code, output = self.run_tool(argv, never)
                self.assertEqual(code, 2, output)
                self.assertIn("usage", output)

    def test_the_report_is_written_as_markdown(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "lean-report.md"
            code, output = self.run_tool(["--area", "series", "--report", str(path)], FakeCheck())
            data = path.read_bytes()
        self.assertEqual(code, 0, output)
        text = data.decode("utf-8")
        self.assertNotIn(b"\r", data)
        self.assertTrue(text.startswith("# "), text)
        self.assertTrue(text.endswith("\n") and not text.endswith("\n\n"), text)
        self.assertIn("| Area | Operation | Cases | Theorems | Proved |", text)
        self.assertIn("| series | geometric_sum |", text)
        self.assertIn("exit code 0", text)
        self.assertIn("Fake Lean 0.0, Fake Mathlib", text)

    def test_the_report_names_the_failures(self):
        name, _ = first_theorem("geometric_sum")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lean-report.md"
            code, output = self.run_tool(["--area", "series", "--report", str(path)], FakeCheck(unproved={name}))
            text = path.read_text(encoding="utf-8")
        self.assertEqual(code, 1, output)
        self.assertIn(name, text)
        self.assertIn("exit code 1", text)

    def test_the_real_runner_with_the_fake_compiler(self):
        check = functools.partial(check_lean, command=(sys.executable, str(Path(fake_lean.__file__).resolve())))
        with tempfile.TemporaryDirectory() as directory:
            code, output = self.run_tool(["--area", "series", "--workspace", directory], check)
        self.assertEqual(code, 0, output)
        self.assertIn("custom command", output)


WORKFLOW = REPOSITORY / ".github" / "workflows" / "ci.yml"
LEAN_VARIABLE = "MATHFORGE_LEAN_TESTS"
READS_LEAN_VARIABLE = re.compile(r"os\.(?:environ\.get\(|environ\[|getenv\()\s*[\"']" + LEAN_VARIABLE + r"[\"']")


def job_commands(text, job):
    """The run commands of a job of a workflow, one string per command (the lines of a `run: |` block each)."""
    block = re.search(rf"(?ms)^  {re.escape(job)}:\n(.*?)(?=^  \S|\Z)", text)
    if block is None:
        return []
    lines = block.group(1).split("\n")
    commands = []
    for position, line in enumerate(lines):
        match = re.match(r"^(\s*)(?:- )?run:\s*(.*?)\s*$", line)
        if match is None:
            continue
        if match.group(2) not in ("|", ">"):
            commands.append(match.group(2))
            continue
        indent = len(match.group(1))
        for following in lines[position + 1:]:
            if following.strip() and len(following) - len(following.lstrip()) <= indent:
                break
            if following.strip():
                commands.append(following.strip())
    return commands


def unittest_files(command):
    """The test files that `python -m unittest ...` runs, for a command that sets MATHFORGE_LEAN_TESTS=1 before it;
    None for any other command."""
    words = shlex.split(command)
    environment = {}
    while words and re.fullmatch(r"[A-Z_][A-Z0-9_]*=.*", words[0]):
        name, _, value = words.pop(0).partition("=")
        environment[name] = value
    if environment.get(LEAN_VARIABLE) != "1" or words[:3] != ["python", "-m", "unittest"]:
        return None
    arguments = words[3:]
    if arguments[:1] == ["discover"]:
        options, positional, rest = {}, [], arguments[1:]
        while rest:
            word = rest.pop(0)
            if word in ("-s", "--start-directory", "-p", "--pattern", "-t", "--top-level-directory"):
                options[word.lstrip("-")[0]] = rest.pop(0)
            elif not word.startswith("-"):
                positional.append(word)
        start = options.get("s", positional[0] if positional else ".")
        pattern = options.get("p", positional[1] if len(positional) > 1 else "test*.py")
        return {path.resolve() for path in (REPOSITORY / start).rglob("*.py") if fnmatch.fnmatch(path.name, pattern)}
    found = set()
    for name in (word for word in arguments if not word.startswith("-")):
        parts = name.split(".")
        for end in range(len(parts), 0, -1):
            path = REPOSITORY.joinpath(*parts[:end]).with_suffix(".py")
            if path.is_file():
                found.add(path.resolve())
                break
    return found


class WorkflowTests(unittest.TestCase):
    @unittest.skipUnless(WORKFLOW.is_file(), "the CI workflow is not here: a source distribution does not ship it")
    def test_the_lean_job_runs_every_module_that_reads_the_variable(self):
        """Every test module that reads MATHFORGE_LEAN_TESTS has tests that compile with the real Lean; the lean job
        of the CI workflow is the only place that sets the variable, so it must run every such module with it."""
        modules = {path.resolve() for path in (REPOSITORY / "tests").rglob("test_*.py")
                   if READS_LEAN_VARIABLE.search(path.read_text(encoding="utf-8"))}
        self.assertIn((REPOSITORY / "tests" / "v10" / "test_mcp_formal.py").resolve(), modules)
        self.assertIn((REPOSITORY / "tests" / "v10" / "test_formal_compile.py").resolve(), modules)
        commands = job_commands(WORKFLOW.read_text(encoding="utf-8"), "lean")
        self.assertIn("python tools/check_lean.py", commands)
        covered = set()
        for command in commands:
            covered |= unittest_files(command) or set()
        self.assertTrue(covered, commands)
        missing = sorted(path.relative_to(REPOSITORY).as_posix() for path in modules - covered)
        self.assertEqual(missing, [], f"the lean job runs none of these with {LEAN_VARIABLE}=1: {commands}")

    def test_the_reader_of_the_workflow(self):
        """job_commands and unittest_files on a small workflow: a discover pattern that leaves a module out."""
        text = ("jobs:\n  core:\n    steps:\n      - run: MATHFORGE_LEAN_TESTS=1 python -m unittest discover -s tests\n"
                "  lean:\n    steps:\n      - name: Gate\n        run: python tools/check_lean.py\n"
                "      - run: |\n          echo start\n          MATHFORGE_LEAN_TESTS=1 python -m unittest discover "
                "-s tests/v10 -t . -p \"test_formal_*.py\"\n"
                "      - run: python -m unittest tests.v10.test_mcp_formal\n")
        commands = job_commands(text, "lean")
        self.assertEqual(commands, ["python tools/check_lean.py", "echo start",
                                    "MATHFORGE_LEAN_TESTS=1 python -m unittest discover -s tests/v10 -t . "
                                    "-p \"test_formal_*.py\"", "python -m unittest tests.v10.test_mcp_formal"])
        self.assertIsNone(unittest_files(commands[0]))
        self.assertIsNone(unittest_files(commands[3]))  # Without the variable: its real tests skip.
        files = unittest_files(commands[2])
        self.assertIn((REPOSITORY / "tests" / "v10" / "test_formal_compile.py").resolve(), files)
        self.assertNotIn((REPOSITORY / "tests" / "v10" / "test_mcp_formal.py").resolve(), files)
        self.assertEqual(unittest_files("MATHFORGE_LEAN_TESTS=1 python -m unittest tests.v10.test_mcp_formal."
                                        "RealCompileTests -v"),
                         {(REPOSITORY / "tests" / "v10" / "test_mcp_formal.py").resolve()})


class ScriptTests(unittest.TestCase):
    def test_the_script_runs_from_the_repository_root(self):
        """python tools/check_lean.py --list, without PYTHONPATH: the tool finds src and the tests package itself."""
        environment = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
        environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
        completed = subprocess.run([sys.executable, str(Path("tools") / "check_lean.py"), "--list"], cwd=REPOSITORY,
                                   env=environment, capture_output=True, text=True, encoding="utf-8",
                                   errors="replace", timeout=600)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertRegex(completed.stdout, r"(?m)^\s*ntheory\s+integer_gcd\s+\d+")


if __name__ == "__main__":
    unittest.main()
