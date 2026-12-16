"""The cases of every exporter area, compiled with the real Lean (v0.10, Lean bridge): only when MATHFORGE_LEAN_TESTS=1.

For each area, one combined source of all case documents is compiled (more than one only when it would exceed the
runner's source limit) and every theorem of every case must be proved; a second combined source holds, for each
operation, the document of the wrong value WRONG[op] gives for CASES[op][0](), and at least one theorem of every such
operation must not be proved (a wrong value that the exporter refuses with NotExportable counts as rejected). The
wrong-value source also holds a control theorem that must be proved, so that a compile which shows nothing (an audit
that never arrived, a source the scan rejected) cannot pass for one that refused every wrong value.

MATHFORGE_LEAN_AREAS=ntheory,primes restricts the run to those areas; an area without cases is skipped with a message.
A missing toolchain fails the tests. Without an area filter, FrameCompileTests also compiles a fake area through the
same functions: a true gcd theorem must pass, its wrong-value twin must not, and two broken exporters must be caught.
All compiles start in setUpClass, at most WORKERS at a time (import Mathlib costs about 20 seconds per compile).
"""

import concurrent.futures
import contextlib
import importlib
import math
import os
import unittest
from unittest.mock import patch

import mathforge as mf
from mathforge.formal.export import AREAS
from mathforge.formal.exporters import tactic, theorem
from mathforge.formal.runner import find_toolchain
from mathforge.formal.syntax import lean_int, lean_name, lean_nat

from . import formal_cases

ENABLED = os.environ.get("MATHFORGE_LEAN_TESTS") == "1"
FILTERED = bool(os.environ.get("MATHFORGE_LEAN_AREAS", "").strip())
WORKERS = 4
TRUE_GCD = " : Int.gcd 12 18 = 6"
WRONG_GCD = " : Int.gcd 12 18 = 7"


def gcd_exporter(arguments, value, evidence):
    a, b = arguments["a"], arguments["b"]
    statement = f" : Int.gcd {lean_int(a)} {lean_int(b)} = {lean_nat(value)}"
    return (theorem("integer_gcd", statement, tactic("norm_num"), f"gcd({a}, {b}) = {value}"),)


def lcm_ignoring_the_value(arguments, value, evidence):
    """Broken: recomputes the lcm, so a wrong value still yields a true theorem."""
    a, b = arguments["a"], arguments["b"]
    statement = f" : Int.lcm {lean_int(a)} {lean_int(b)} = {lean_nat(math.lcm(a, b))}"
    return (theorem("integer_lcm", statement, tactic("norm_num"), f"lcm({a}, {b}) = {math.lcm(a, b)}"),)


def binomial_off_by_one(arguments, value, evidence):
    """Broken: states value + 1, so no case compiles."""
    n, k = arguments["n"], arguments["k"]
    statement = f" : Nat.choose {lean_nat(n)} {lean_nat(k)} = {lean_nat(value + 1)}"
    return (theorem("binomial", statement, tactic("decide"), f"C({n}, {k}) = {value + 1}"),)


@contextlib.contextmanager
def frame_area():
    """An ntheory area of three fake operations, with every other registry entry hidden."""
    ops = mf.operations
    exporters = {"integer_gcd": gcd_exporter, "integer_lcm": lcm_ignoring_the_value, "binomial": binomial_off_by_one}
    cases = {"integer_gcd": (lambda: ops.integer_gcd(12, 18), lambda: ops.integer_gcd(-12, 18),
                             lambda: ops.integer_gcd(0, 0)),
             "integer_lcm": (lambda: ops.integer_lcm(4, 6), lambda: ops.integer_lcm(-4, 6),
                             lambda: ops.integer_lcm(0, 5)),
             "binomial": (lambda: ops.binomial(10, 3), lambda: ops.binomial(0, 0), lambda: ops.binomial(6, 6))}
    with contextlib.ExitStack() as stack:
        for area in AREAS:
            module = importlib.import_module(f"mathforge.formal.exporters.{area}")
            stack.enter_context(patch.dict(module.EXPORTERS, exporters if area == "ntheory" else {}, clear=True))
            tables = formal_cases.MODULES[area]
            for name, table in (("CASES", cases), ("GOLDEN", {}), ("WRONG", {op: lambda value: value + 1
                                                                            for op in cases})):
                stack.enter_context(patch.dict(getattr(tables, name), table if area == "ntheory" else {}, clear=True))
        yield


def start(plans):
    """Every plan that has documents, compiled at most WORKERS at a time: plan key -> CompileRun."""
    runnable = {key: plan for key, plan in plans.items() if plan.documents}
    if not runnable:
        return {}
    with concurrent.futures.ThreadPoolExecutor(min(WORKERS, len(runnable))) as pool:
        futures = {key: pool.submit(formal_cases.run_compile, plan) for key, plan in runnable.items()}
        return {key: future.result() for key, future in futures.items()}


@unittest.skipUnless(ENABLED, "set MATHFORGE_LEAN_TESTS=1 to compile with the installed Lean toolchain")
class CompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if find_toolchain() is None:
            raise AssertionError("MATHFORGE_LEAN_TESTS=1, but find_toolchain() found no Lean toolchain")
        try:
            cls.areas = formal_cases.selected_areas()
        except ValueError as error:
            raise AssertionError(str(error)) from None
        catalogue = formal_cases.merge()
        exports = formal_cases.export_cases(catalogue)
        cls.plans = {}
        for area in cls.areas:
            cls.plans[(area, "cases")] = formal_cases.plan_cases(area, catalogue, exports)
            cls.plans[(area, "wrong")] = formal_cases.plan_wrong(area, catalogue)
        if not FILTERED:
            with frame_area():
                frame = formal_cases.merge()
                cls.plans[("frame", "cases")] = formal_cases.plan_cases("ntheory", frame)
                cls.plans[("frame", "wrong")] = formal_cases.plan_wrong("ntheory", frame)
        cls.runs = start(cls.plans)

    def judge(self, area, kind):
        plan = self.plans[(area, kind)]
        if not plan.operations:
            self.skipTest(f"{area}: no cases yet (tests/v10/cases_{area}.py has no CASES)")
        problems = list(plan.problems)
        if plan.documents:
            problems += self.runs[(area, kind)].problems
        self.assertEqual(problems, [], "\n" + "\n".join(problems))

    def test_cases_compile(self):
        for area in self.areas:
            with self.subTest(area=area):
                self.judge(area, "cases")

    def test_wrong_values_do_not_compile(self):
        for area in self.areas:
            with self.subTest(area=area):
                self.judge(area, "wrong")


@unittest.skipUnless(ENABLED, "set MATHFORGE_LEAN_TESTS=1 to compile with the installed Lean toolchain")
@unittest.skipIf(FILTERED, "MATHFORGE_LEAN_AREAS is set: the frame is compiled only in the full run")
class FrameCompileTests(unittest.TestCase):
    """The functions of CompileTests, with the real compiler, on an area whose verdicts are known."""

    runs = None

    @classmethod
    def setUpClass(cls):
        if CompileTests.__dict__.get("runs") is None:  # Run alone (unittest -k): compile here.
            if find_toolchain() is None:
                raise AssertionError("MATHFORGE_LEAN_TESTS=1, but find_toolchain() found no Lean toolchain")
            with frame_area():
                frame = formal_cases.merge()
                plans = {("frame", "cases"): formal_cases.plan_cases("ntheory", frame),
                         ("frame", "wrong"): formal_cases.plan_wrong("ntheory", frame)}
            cls.runs = start(plans)
        else:
            cls.runs = CompileTests.runs

    def test_true_cases_pass_and_a_false_one_is_caught(self):
        run = self.runs[("frame", "cases")]
        report = run.reports[0]
        self.assertEqual(len(run.reports), 1)
        self.assertTrue(report.theorem(lean_name("integer_gcd", TRUE_GCD)).proved, report)
        for problem in run.problems:
            self.assertIn("binomial", problem)
        for index, statement in enumerate((" : Nat.choose 10 3 = 121", " : Nat.choose 0 0 = 2",
                                           " : Nat.choose 6 6 = 2")):
            name = lean_name("binomial", statement)
            with self.subTest(statement=statement):
                self.assertTrue(any(name in problem and f"binomial[{index}]" in problem for problem in run.problems),
                                run.problems)
        self.assertEqual(len(run.problems), 3, run.problems)
        for audit in report.theorems:
            self.assertEqual(audit.proved, not audit.name.startswith("mf_binomial_"), audit)

    def test_wrong_values_fail_and_a_value_free_statement_is_caught(self):
        run = self.runs[("frame", "wrong")]
        report = run.reports[0]
        audit = report.theorem(lean_name("integer_gcd", WRONG_GCD))
        self.assertTrue(audit is None or not audit.proved, audit)  # The wrong-value twin is not proved.
        self.assertTrue(report.theorem(formal_cases.CONTROL.theorems[0].name).proved, report)
        self.assertEqual(len(run.problems), 1, run.problems)
        self.assertIn("integer_lcm", run.problems[0])  # Its wrong value still gave the true lcm theorem.
        self.assertTrue(report.theorem(lean_name("integer_lcm", " : Int.lcm 4 6 = 12")).proved)


if __name__ == "__main__":
    unittest.main()
