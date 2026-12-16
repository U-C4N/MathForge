"""Theorem documents, to_lean and the frame that the exporters and their cases plug into (v0.10, Lean bridge).

mathforge.formal.document holds LeanTheorem and LeanDocument and writes their Lean text; mathforge.formal.export turns
a verified Result into a document through the exporter that exporters/<area>.py registers for its operation, and
refuses everything else with a NotExportable reason. The six exporter modules and the six case modules are filled by
later tasks, so these tests register exporters and cases of their own and hide every other entry for the duration
(unittest.mock.patch.dict with clear=True): they pass whatever the areas hold. The shared checks of
test_formal_cases.py and the compile plans of test_formal_compile.py are plain functions of tests/v10/formal_cases.py;
FrameTests and CompileFrameTests feed them deliberately broken areas and show that every breakage is reported.
Nothing here needs Lean: compiles go through tests/v10/fake_lean.py.
"""

import contextlib
import dataclasses
import functools
import hashlib
import importlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import mathforge as mf
import mathforge.formal
from mathforge.formal import export, syntax
from mathforge.formal.document import LeanDocument, LeanTheorem, combined_source
from mathforge.formal.export import AREAS, export_value, exportable_operations, prove, to_lean
from mathforge.formal.exporters import binders, lean_expr, lean_symbols, lean_variable_names, tactic, theorem
from mathforge.formal.runner import MAX_SOURCE_BYTES, LeanMessage, LeanReport, TheoremAudit, check_lean, scan_source
from mathforge.formal.syntax import NotExportable, lean_int, lean_name, lean_nat

from . import fake_lean, formal_cases

FAKE = Path(fake_lean.__file__).resolve()
COMMAND = (sys.executable, str(FAKE))
EXPORTER_MODULES = {area: importlib.import_module(f"mathforge.formal.exporters.{area}") for area in AREAS}
GCD = " : Int.gcd 12 18 = 6"
NAME = "mf_integer_gcd_" + hashlib.sha256(GCD.encode("utf-8")).hexdigest()[:10]
SOURCE = ("import Mathlib\n"
          "\n"
          "/-- MathForge integer_gcd. Proves: gcd(12, 18) = 6. -/\n"
          f"theorem {NAME} : Int.gcd 12 18 = 6 := by\n"
          "  norm_num\n"
          "\n"
          f"#print axioms {NAME}\n")
PUBLIC = ("to_lean", "prove", "export_value", "exportable_operations", "combined_source", "LeanTheorem", "LeanDocument",
          "NotExportable", "check_lean", "find_toolchain", "scan_source", "LeanReport", "LeanMessage", "TheoremAudit",
          "Toolchain", "lean_symbols")


def gcd_exporter(arguments, value, evidence):
    a, b = arguments["a"], arguments["b"]
    statement = f" : Int.gcd {lean_int(a)} {lean_int(b)} = {lean_nat(value)}"
    return (theorem("integer_gcd", statement, tactic("norm_num"), f"gcd({a}, {b}) = {value}"),)


def lcm_exporter(arguments, value, evidence):
    a, b = arguments["a"], arguments["b"]
    statement = f" : Int.lcm {lean_int(a)} {lean_int(b)} = {lean_nat(value)}"
    return (theorem("integer_lcm", statement, tactic("norm_num"), f"lcm({a}, {b}) = {value}"),)


def wrong_gcd(value):
    return value + 1


GCD_CASES = (lambda: mf.operations.integer_gcd(12, 18), lambda: mf.operations.integer_gcd(-12, 18),
             lambda: mf.operations.integer_gcd(0, 0))
LCM_CASES = (lambda: mf.operations.integer_lcm(4, 6), lambda: mf.operations.integer_lcm(-4, 6),
             lambda: mf.operations.integer_lcm(0, 5))


def expand_statement(arguments, value, names_of=lean_variable_names):
    """The statement of an expansion, written as rule 5 of mathforge.formal.exporters says."""
    expression = arguments["expression"]
    symbols = lean_symbols(expression, value)
    names = names_of(symbols)
    return (f" {binders([names[item.uid] for item in symbols], 'ℚ')} : {lean_expr(expression, names)} = "
            f"{lean_expr(value, names)}")


def expand_exporter(operation, names_of=lean_variable_names):
    def exporter(arguments, value, evidence):
        return (theorem(operation, expand_statement(arguments, value, names_of), tactic("ring"), "the expansion"),)
    return exporter


def uid_ordered_exporter(arguments, value, evidence):
    """Broken: MathForge's own text of the value, whose operands are in the order of the symbols' uids."""
    return (theorem("expand_multivariate", f" (x y : ℚ) : {value} = {value}", tactic("ring"), "the expansion"),)


def hash_ordered_exporter(arguments, value, evidence):
    """Broken: the binders come from a set of names, whose order follows the hashes of the strings."""
    expression = arguments["expression"]
    symbols = lean_symbols(expression, value)
    names = lean_variable_names(symbols)
    binder = " ".join({names[item.uid] for item in symbols})
    statement = f" ({binder} : ℚ) : {lean_expr(expression, names)} = {lean_expr(value, names)}"
    return (theorem("expand_multivariate", statement, tactic("ring"), "the expansion"),)


def expand_case(build, symbols=None):
    """A case of expand_multivariate: build(x, y), with x and y made inside the case unless symbols gives them."""
    def case():
        x, y = (mf.symbol("x"), mf.symbol("y")) if symbols is None else symbols
        return mf.operations.expand_multivariate(build(x, y), (x, y))
    return case


BUILDS = (lambda x, y: (x + y) ** 2, lambda x, y: (x - y) ** 2, lambda x, y: (x + y + 1) ** 2)
EXPAND_CASES = tuple(expand_case(build) for build in BUILDS)
SHARED_CASES = tuple(expand_case(build, (mf.symbol("x"), mf.symbol("y"))) for build in BUILDS)  # Wrong: made once
EXPAND_GOLDEN = (" (x y : ℚ) : (x + y) ^ 2 = 2 * x * y + x ^ 2 + y ^ 2",)


def install(exporter, cases):
    """Only expand_multivariate, in the algebra area, stays registered in this process: for the fresh processes of
    check_hash_seeds, which import the modules as they are on disk."""
    for area in AREAS:
        EXPORTER_MODULES[area].EXPORTERS.clear()
        for name in ("CASES", "GOLDEN", "WRONG"):
            getattr(formal_cases.MODULES[area], name).clear()
    EXPORTER_MODULES["algebra"].EXPORTERS["expand_multivariate"] = exporter
    formal_cases.MODULES["algebra"].CASES["expand_multivariate"] = cases


def install_hash_ordered_area():
    install(hash_ordered_exporter, EXPAND_CASES)


def install_sound_area():
    install(expand_exporter("expand_multivariate"), EXPAND_CASES)


@functools.lru_cache(maxsize=None)
def seeds_of_both_orders():
    """Two PYTHONHASHSEED values under which a set of the names x and y, filled in that order as
    hash_ordered_exporter fills it, iterates in different orders."""
    found = {}
    for seed in range(64):
        completed = subprocess.run([sys.executable, "-c", "print(' '.join({name for name in ('x', 'y')}))"],
                                   capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED=str(seed)),
                                   timeout=120)
        found.setdefault(completed.stdout.strip(), seed)
        if len(found) == 2:
            return tuple(found.values())
    raise AssertionError(f"no two of 64 seeds order the set differently: {found}")


@contextlib.contextmanager
def world(exporters=None, cases=None, golden=None, wrong=None):
    """Only the given entries are registered; each argument maps an area to its table, and every other entry of the
    twelve registries is hidden until the block ends."""
    tables = {"EXPORTERS": exporters or {}, "CASES": cases or {}, "GOLDEN": golden or {}, "WRONG": wrong or {}}
    with contextlib.ExitStack() as stack:
        for area in AREAS:
            stack.enter_context(patch.dict(EXPORTER_MODULES[area].EXPORTERS, tables["EXPORTERS"].get(area, {}),
                                           clear=True))
            for name in ("CASES", "GOLDEN", "WRONG"):
                stack.enter_context(patch.dict(getattr(formal_cases.MODULES[area], name), tables[name].get(area, {}),
                                               clear=True))
        yield


def gcd_world(exporter=gcd_exporter, cases=GCD_CASES, golden=(GCD,), wrong=wrong_gcd, *, exporter_area="ntheory",
              extra_cases=None):
    """An ntheory area with integer_gcd alone, sound unless an argument breaks it; None leaves a table's entry out."""
    exporters = {exporter_area: {"integer_gcd": exporter}} if exporter is not None else {}
    tables = {"cases": cases, "golden": golden, "wrong": wrong}
    entries = {key: ({"ntheory": {"integer_gcd": value}} if value is not None else {}) for key, value in tables.items()}
    for area, table in (extra_cases or {}).items():
        entries["cases"].setdefault(area, {}).update(table)
    return world(exporters=exporters, **entries)


def report(status="ok", theorems=(), messages=()):
    proved = status == "ok" and bool(theorems) and all(audit.proved for audit in theorems)
    return LeanReport(status=status, proved=proved, reason="" if proved else "compile_error", messages=messages,
                      theorems=tuple(sorted(theorems, key=lambda audit: audit.name)), seconds=1.0, toolchain="fake")


def audit(name, proved=True):
    return TheoremAudit(name=name, axioms=("propext",) if proved else ("propext", "sorryAx"), proved=proved)


def lean_theorem(**fields):
    values = {"name": NAME, "statement": GCD, "proof": "by\n  norm_num", "proves": "gcd(12, 18) = 6",
              "not_proved": ()}
    values.update(fields)
    return LeanTheorem(**values)


class DocumentTests(unittest.TestCase):
    def test_source_text(self):
        with gcd_world():
            document = to_lean(mf.operations.integer_gcd(12, 18))
        self.assertEqual(document.source(), SOURCE)
        self.assertEqual(document.operation, "integer_gcd")
        self.assertEqual(document.imports, ("Mathlib",))
        self.assertEqual([(item.name, item.statement, item.proof) for item in document.theorems],
                         [(NAME, GCD, "by\n  norm_num")])
        self.assertEqual(LeanDocument("integer_gcd", theorems=(lean_theorem(),)).source(), SOURCE)
        self.assertIsNone(scan_source(SOURCE))

    def test_not_proved_is_printed(self):
        item = lean_theorem(not_proved=("irreducibility of the factors",))
        source = LeanDocument("factor", theorems=(item,)).source()
        self.assertIn("/-- MathForge factor. Proves: gcd(12, 18) = 6. Not proved: irreducibility of the factors. -/\n",
                      source)
        item = lean_theorem(not_proved=("the order of the base", "that the exponent is the least"))
        self.assertIn("Not proved: the order of the base; that the exponent is the least. -/",
                      LeanDocument("discrete_log", theorems=(item,)).source())
        for text in ("gcd -/ #eval 1", "a /- nested comment"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    lean_theorem(proves=text)
                with self.assertRaises(ValueError):
                    lean_theorem(not_proved=("fine", text))

    def test_several_theorems(self):
        first = theorem("poly_xgcd", " (x : ℚ) : x * 1 = x", tactic("ring"), "x * 1 = x")
        second = theorem("poly_xgcd", " (x : ℚ) : x + 0 = x", tactic("constructor", "· ring", "· intro t\n  ring"),
                         "x + 0 = x", ("that d is the gcd",))
        source = LeanDocument("poly_xgcd", theorems=(first, second)).source()
        self.assertEqual(source, (
            "import Mathlib\n\n"
            "/-- MathForge poly_xgcd. Proves: x * 1 = x. -/\n"
            f"theorem {first.name} (x : ℚ) : x * 1 = x := by\n  ring\n\n"
            "/-- MathForge poly_xgcd. Proves: x + 0 = x. Not proved: that d is the gcd. -/\n"
            f"theorem {second.name} (x : ℚ) : x + 0 = x := by\n  constructor\n  · ring\n  · intro t\n    ring\n\n"
            f"#print axioms {first.name}\n"
            f"#print axioms {second.name}\n"))
        self.assertNotIn("\r", source)
        self.assertTrue(source.endswith("\n") and not source.endswith("\n\n"))

    def test_theorem_fields_are_checked(self):
        bad_values = {
            "name": ("", "1abc", "mf name", "theorem", "mf_é"),
            "statement": ("", ": no leading space", " : trailing ", " : two\nlines", " : a -- comment", " : a /- b -/",
                          " : tab\there", " : surrogate \ud800", ' : "a" = "a"', " : «x» = 1", " : a -/ b"),
            "proof": ("", "norm_num", "byx", "by\nnorm_num", "by\n  norm_num\n", "by\n\n  norm_num", "by\r\n  norm_num",
                      "by\n\tnorm_num", "by\n  norm_num /- the gcd", "by norm_num -/", "by\n  /-- doc -/ norm_num",
                      'by\n  simp [show "a"]', "by\n  exact «x»", "by\n  exact x»"),
            "proves": ("", " padded", "two\nlines", "ends with a period.", "a\ttab"),
        }
        for field, values in bad_values.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        lean_theorem(**{field: value})
        for field, value in (("name", 1), ("statement", None), ("proof", b"by"), ("proves", 3),
                             ("not_proved", ["a list"]), ("not_proved", "one str"), ("not_proved", (1,))):
            with self.subTest(field=field, value=value):
                with self.assertRaises(TypeError):
                    lean_theorem(**{field: value})
        self.assertEqual(lean_theorem(proof="by norm_num").proof, "by norm_num")
        self.assertEqual(lean_theorem(proof="by\n  norm_num -- a line comment ends at the line").proof[-4:], "line")
        self.assertEqual(lean_theorem(name="t").name, "t")
        self.assertEqual(lean_theorem().not_proved, ())

    def test_a_proof_cannot_swallow_the_theorems_after_it(self):
        # An open comment, string or quoted name in one proof would run into the next theorem of a combined source
        # and on to the end of the file, taking every later theorem and the runner's footer with it.
        for proof in ("by\n  norm_num /- the gcd", 'by\n  norm_num\n  trace "unclosed', "by\n  exact «unclosed"):
            with self.subTest(proof=proof):
                with self.assertRaises(ValueError):
                    theorem("integer_gcd", GCD, proof, "gcd(12, 18) = 6")
                with self.assertRaises(ValueError):
                    lean_theorem(proof=proof)

    def test_document_fields_are_checked(self):
        item = lean_theorem()
        for fields, error in (({"operation": "integer gcd"}, ValueError), ({"operation": 1}, TypeError),
                              ({"theorems": ()}, ValueError), ({"theorems": [item]}, TypeError),
                              ({"theorems": (item, "text")}, TypeError), ({"theorems": (item, item)}, ValueError),
                              ({"imports": ["Mathlib"]}, TypeError), ({"imports": ("Mathlib", "Mathlib")}, ValueError),
                              ({"imports": ("Mathlib\n#eval 1",)}, ValueError), ({"imports": ("",)}, ValueError)):
            with self.subTest(fields=fields):
                values = {"operation": "integer_gcd", "theorems": (item,)}
                values.update(fields)
                with self.assertRaises(error):
                    LeanDocument(**values)
        twin = lean_theorem(statement=" : Int.gcd 12 18 = 7")  # Another statement under the same name
        with self.assertRaises(ValueError):
            LeanDocument("integer_gcd", theorems=(item, twin))
        bare = LeanDocument("integer_gcd", imports=(), theorems=(item,))
        self.assertTrue(bare.source().startswith("/-- MathForge integer_gcd."))
        self.assertEqual(LeanDocument("integer_gcd", ("Mathlib.Tactic", "Mathlib"), (item,)).source().split("\n")[:3],
                         ["import Mathlib.Tactic", "import Mathlib", ""])

    def test_combined_source(self):
        with world(exporters={"ntheory": {"integer_gcd": gcd_exporter, "integer_lcm": lcm_exporter}}):
            gcd = to_lean(mf.operations.integer_gcd(12, 18))
            lcm = to_lean(mf.operations.integer_lcm(4, 6))
        lcm_name = lcm.theorems[0].name
        combined = combined_source([gcd, lcm])
        self.assertEqual(combined, (
            "import Mathlib\n\n"
            "/-- MathForge integer_gcd. Proves: gcd(12, 18) = 6. -/\n"
            f"theorem {NAME} : Int.gcd 12 18 = 6 := by\n  norm_num\n\n"
            "/-- MathForge integer_lcm. Proves: lcm(4, 6) = 12. -/\n"
            f"theorem {lcm_name} : Int.lcm 4 6 = 12 := by\n  norm_num\n"))
        self.assertEqual(combined.count("import Mathlib"), 1)
        self.assertNotIn("#print", combined)
        self.assertEqual(combined_source((gcd, gcd)).count(f"theorem {NAME} "), 1)
        self.assertEqual(combined_source((gcd, gcd)), combined_source((gcd,)))
        self.assertIsNone(scan_source(combined))
        narrow = LeanDocument("integer_lcm", ("Mathlib.Tactic", "Mathlib"), lcm.theorems)
        self.assertEqual(combined_source((gcd, narrow)).split("\n")[:3],
                         ["import Mathlib", "import Mathlib.Tactic", ""])
        other_proof = LeanDocument("integer_gcd", theorems=(lean_theorem(proof="by\n  decide"),))
        self.assertEqual(combined_source((gcd, other_proof)), combined_source((gcd,)))  # The first proof stays.
        clash = LeanDocument("integer_gcd", theorems=(lean_theorem(statement=" : Int.gcd 12 18 = 7"),))
        with self.assertRaises(ValueError):
            combined_source((gcd, clash))
        with self.assertRaises(ValueError):
            combined_source(())
        with self.assertRaises(TypeError):
            combined_source((gcd, "text"))
        with self.assertRaises(TypeError):
            combined_source(gcd)

    def test_helpers(self):
        item = theorem("integer_gcd", GCD, tactic("norm_num"), "gcd(12, 18) = 6")
        self.assertEqual(item, lean_theorem())
        self.assertEqual(item.name, lean_name("integer_gcd", GCD))
        self.assertEqual(theorem("factor", GCD, "by norm_num", "p", ["q", "r"]).not_proved, ("q", "r"))
        with self.assertRaises(TypeError):
            theorem("factor", GCD, "by norm_num", "p", "one item")
        self.assertEqual(tactic("norm_num"), "by\n  norm_num")
        nested = tactic("refine ⟨by norm_num, ?_⟩", "primality (cert := .witnesses [\n  .lucas { root := 5 }])")
        self.assertEqual(nested, "by\n  refine ⟨by norm_num, ?_⟩\n"
                                 "  primality (cert := .witnesses [\n    .lucas { root := 5 }])")
        for steps in ((), ("",), ("norm_num", "  "), ("a\n\nb",), ("a\tb",), ("a\r\nb",)):
            with self.subTest(steps=steps):
                with self.assertRaises(ValueError):
                    tactic(*steps)
        with self.assertRaises(TypeError):
            tactic(["norm_num"])
        self.assertEqual(binders(["x", "y"], "ℚ"), "(x y : ℚ)")
        self.assertEqual(binders(("n",), "ℕ"), "(n : ℕ)")
        for names, lean_type in (((), "ℚ"), (("x", "x"), "ℚ"), (("x y",), "ℚ"), (("fun",), "ℚ"), (("x",), ""),
                                 (("x",), "ℚ)")):
            with self.subTest(names=names, lean_type=lean_type):
                with self.assertRaises(ValueError):
                    binders(names, lean_type)
        with self.assertRaises(TypeError):
            binders("xy", "ℚ")


class ExportTests(unittest.TestCase):
    def test_refusals(self):
        x = mf.symbol("x")
        refusals = ((object(), "not_a_result"), (1, "not_a_result"),
                    (dataclasses.replace(mf.operations.integer_gcd(12, 18), request=None), "no_request"),
                    (mf.operations.complex_roots(mf.Polynomial.from_expression(x ** 3 - 2, x)), "no_value"),
                    (mf.operations.mean((1, 2, 3)), "unsupported_operation"))
        with gcd_world():
            for value, reason in refusals:
                with self.subTest(reason=reason):
                    with self.assertRaises(NotExportable) as caught:
                        to_lean(value)
                    self.assertEqual(caught.exception.reason, reason)
        with world():  # With nothing registered, every operation is unsupported.
            with self.assertRaises(NotExportable) as caught:
                to_lean(mf.operations.integer_gcd(12, 18))
            self.assertEqual(caught.exception.reason, "unsupported_operation")

    def test_refusals_come_in_order(self):
        result = mf.operations.integer_gcd(12, 18)
        tampered = self.tampered()
        cases = ((dataclasses.replace(result, request=None, value=None), "no_request"),
                 (dataclasses.replace(tampered, value=None), "no_value"),
                 (dataclasses.replace(tampered, request=mf.OperationRequest("integer_lcm", (("a", 12), ("b", 18)))),
                  "unsupported_operation"))
        with gcd_world():
            for value, reason in cases:
                with self.subTest(reason=reason):
                    with self.assertRaises(NotExportable) as caught:
                        to_lean(value)
                    self.assertEqual(caught.exception.reason, reason)

    def tampered(self):
        document = json.loads(mf.dumps(mf.operations.integer_gcd(12, 18)))
        self.assertEqual(document["data"]["value"]["value"], "6")
        document["data"]["value"]["value"] = "7"
        return mf.loads(json.dumps(document))

    def test_unverified_result_is_refused(self):
        tampered = self.tampered()
        self.assertEqual(tampered.value, 7)
        with gcd_world():
            with self.assertRaises(NotExportable) as caught:
                to_lean(tampered)
            self.assertEqual(caught.exception.reason, "not_verified")
            document = to_lean(tampered, verify=False)
            self.assertEqual(document.theorems[0].statement, " : Int.gcd 12 18 = 7")
            with self.assertRaises(TypeError):
                to_lean(tampered, verify="no")

    def test_a_verifier_that_fails_means_not_verified(self):
        def broken(result):
            raise RuntimeError("checker crashed")

        with gcd_world(), patch.object(export, "verify_result", broken):
            with self.assertRaises(NotExportable) as caught:
                to_lean(mf.operations.integer_gcd(12, 18))
        self.assertEqual(caught.exception.reason, "not_verified")
        self.assertIn("checker crashed", caught.exception.detail)

    def test_duplicate_exporter_names_raise(self):
        with world(exporters={"ntheory": {"integer_gcd": gcd_exporter}, "primes": {"integer_gcd": gcd_exporter}}):
            with self.assertRaises(RuntimeError) as caught:
                exportable_operations()
            self.assertIn("ntheory", str(caught.exception))
            self.assertIn("primes", str(caught.exception))
            with self.assertRaises(RuntimeError):
                to_lean(mf.operations.integer_gcd(12, 18))

    def test_registry_entries_are_checked(self):
        for table, error in (({"integer gcd": gcd_exporter}, ValueError), ({1: gcd_exporter}, TypeError),
                             ({"integer_gcd": "not callable"}, TypeError)):
            with self.subTest(table=table):
                with world(exporters={"ntheory": table}):
                    with self.assertRaises(error):
                        exportable_operations()

    def test_exportable_operations(self):
        with world(exporters={"series": {"integer_lcm": lcm_exporter}, "ntheory": {"integer_gcd": gcd_exporter}}):
            self.assertEqual(exportable_operations(), ("integer_gcd", "integer_lcm"))
        with world():
            self.assertEqual(exportable_operations(), ())

    def test_exporter_without_theorems_is_out_of_scope(self):
        for returned in ((), []):
            with self.subTest(returned=returned):
                with gcd_world(exporter=lambda arguments, value, evidence: returned):
                    with self.assertRaises(NotExportable) as caught:
                        to_lean(mf.operations.integer_gcd(12, 18))
                    self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_exporter_receives_arguments_value_and_evidence(self):
        calls = []

        def spy(operation):
            def exporter(arguments, value, evidence):
                calls.append((dict(arguments), type(arguments), value, evidence))
                arguments["a"] = "changed"  # A fresh dict: the caller's arguments stay as they were.
                return (theorem(operation, " : (1 : ℚ) = 1", tactic("rfl"), "1 = 1"),)
            return exporter

        x = mf.symbol("x")
        result = mf.operations.solve(mf.Eq(x ** 2 - 5 * x + 6, 0), for_=x)
        self.assertEqual(len(result.steps), 3)
        with world(exporters={"ntheory": {"integer_gcd": spy("integer_gcd")}, "algebra": {"solve": spy("solve")}}):
            to_lean(mf.operations.integer_gcd(12, 18))
            to_lean(result)
            arguments = {"a": 12, "b": 18}
            export_value("integer_gcd", arguments, 6, ("certificate",))
        self.assertEqual(calls[0], ({"a": 12, "b": 18}, dict, 6, (-1, 1)))
        self.assertEqual(calls[1][2], result.value)
        self.assertEqual(set(calls[1][0]), {"problem", "for_"})
        self.assertEqual(calls[1][3], ())  # Three steps: no single certificate
        self.assertEqual(calls[2], ({"a": 12, "b": 18}, dict, 6, ("certificate",)))
        self.assertEqual(arguments, {"a": 12, "b": 18})

    def test_export_value_checks_nothing_about_the_value(self):
        with gcd_world():
            document = export_value("integer_gcd", {"a": 12, "b": 18}, 7, ())
            self.assertEqual(document.theorems[0].statement, " : Int.gcd 12 18 = 7")
            self.assertEqual(export_value("integer_gcd", (("a", 12), ("b", 18)), 6, ()).source(), SOURCE)
            with self.assertRaises(NotExportable) as caught:
                export_value("mean", {"data": (1, 2, 3)}, mf.Rational(2), ())
            self.assertEqual(caught.exception.reason, "unsupported_operation")

    def test_exporter_output_is_checked(self):
        good = lean_theorem()
        outputs = {
            "a str": ("text", TypeError),
            "a theorem alone": (good, TypeError),
            "a dict in the tuple": ((good, {}), TypeError),
            "a name that is not lean_name": ((dataclasses.replace(good, name="mf_integer_gcd_0000000000"),),
                                             ValueError),
            "a name of another operation": ((theorem("integer_lcm", GCD, "by norm_num", "p"),), ValueError),
            "the same statement twice": ((good, good), ValueError),
        }
        for label, (returned, error) in outputs.items():
            with self.subTest(label=label):
                with gcd_world(exporter=lambda arguments, value, evidence, returned=returned: returned):
                    with self.assertRaises(error):
                        to_lean(mf.operations.integer_gcd(12, 18))
        with gcd_world(exporter=lambda arguments, value, evidence: [good]):
            self.assertEqual(to_lean(mf.operations.integer_gcd(12, 18)).source(), SOURCE)
        unsafe = (dataclasses.replace(good, proves="gcd(12, 18) = 6 by unsafe means"),)
        with gcd_world(exporter=lambda arguments, value, evidence: unsafe):  # Words the scan rejects: a refusal
            with self.assertRaises(NotExportable) as caught:
                to_lean(mf.operations.integer_gcd(12, 18))
        self.assertEqual(caught.exception.reason, "out_of_scope")
        self.assertIn("security scan", caught.exception.detail)
        self.assertIn("unsafe", caught.exception.detail)
        huge = " : Int.gcd 12 18 = 6 ∧ " + " ∧ ".join(["True"] * (MAX_SOURCE_BYTES // 7))
        with gcd_world(exporter=lambda arguments, value, evidence: (theorem("integer_gcd", huge, "by simp", "p"),)):
            with self.assertRaises(NotExportable) as caught:
                to_lean(mf.operations.integer_gcd(12, 18))
            self.assertEqual(caught.exception.reason, "too_large")

    def test_symbol_names_that_the_scan_rejects(self):
        # The caller names the symbols. An exporter that follows rule 5 renames a name the scan would reject; one that
        # names the variables some other way gets a refusal, never a ValueError.
        x = mf.symbol("x")
        with world(exporters={"algebra": {"expand": expand_exporter("expand")}}):
            plain = to_lean(mf.operations.expand((x + 1) ** 2, x)).theorems[0].statement
        self.assertEqual(plain, " (x : ℚ) : (x + 1) ^ 2 = x ^ 2 + 2 * x + 1")
        rejected = ("oracle", "extern", "delab", "polyrith", "discharger", "add", "isunsafe", "mymacro", "register_x")
        for name in (*rejected, "config"):
            symbol = mf.symbol(name)
            result = mf.operations.expand((symbol + 1) ** 2, symbol)
            with self.subTest(name=name):
                with world(exporters={"algebra": {"expand": expand_exporter("expand")}}):
                    self.assertEqual(to_lean(result).theorems[0].statement, plain.replace("x", "v1"))
                if name not in rejected:
                    continue  # "config" fails only before ":=" in a source that uses linarith.
                with world(exporters={"algebra": {"expand": expand_exporter("expand", syntax.lean_variable_names)}}):
                    with self.assertRaises(NotExportable) as caught:
                        to_lean(result)
                self.assertEqual(caught.exception.reason, "out_of_scope")
                self.assertIn("security scan", caught.exception.detail)

    def test_variable_names_avoid_words_the_scan_rejects(self):
        symbols = [mf.symbol(name) for name in ("oracle", "x", "config", "add", "v1", "ring")]
        names = lean_variable_names(symbols, reserved=("h",))
        self.assertEqual([names[item.uid] for item in symbols], ["v1", "x", "v3", "v4", "v5", "ring"])
        raw = syntax.lean_variable_names(symbols, reserved=("h",))
        self.assertEqual([raw[item.uid] for item in symbols], ["oracle", "x", "config", "add", "v1", "ring"])
        for name in set(names.values()):
            self.assertIsNone(scan_source(f"theorem t ({name} : ℚ) : ({name}) = {name} := by\n  linarith"), name)
        x = symbols[1]
        self.assertEqual(lean_variable_names([x], reserved=("x",)), {x.uid: "v1"})
        self.assertEqual(lean_variable_names((item for item in [x])), {x.uid: "x"})
        with self.assertRaises(TypeError):
            lean_variable_names([x], reserved="x")
        with self.assertRaises(TypeError):
            lean_variable_names(["x"])
        with self.assertRaises(TypeError):
            lean_variable_names([x], reserved=(1,))

    def test_exporter_errors_pass_through(self):
        def refuse(arguments, value, evidence):
            raise NotExportable("too_large", "beyond the limit")

        with gcd_world(exporter=refuse):
            with self.assertRaises(NotExportable) as caught:
                to_lean(mf.operations.integer_gcd(12, 18))
        self.assertEqual((caught.exception.reason, caught.exception.detail), ("too_large", "beyond the limit"))

    def test_prove_without_toolchain(self):
        with tempfile.TemporaryDirectory() as empty, gcd_world():
            document, lean_report = prove(mf.operations.integer_gcd(12, 18), workspace=Path(empty), timeout=30.0)
        self.assertEqual(document.source(), SOURCE)
        self.assertEqual((lean_report.status, lean_report.proved, lean_report.reason),
                         ("unavailable", False, "no_toolchain"))

    def test_prove_compiles_the_document(self):
        calls = []

        def fake_check(source, *, workspace=None, timeout=120.0):
            calls.append((source, workspace, timeout))
            return check_lean(source, workspace=workspace, timeout=timeout, command=COMMAND)

        with tempfile.TemporaryDirectory() as folder, gcd_world(), patch.object(export, "check_lean", fake_check):
            document, lean_report = prove(mf.operations.integer_gcd(12, 18), workspace=Path(folder), timeout=60.0)
        self.assertEqual(calls, [(SOURCE, Path(folder), 60.0)])
        self.assertEqual((lean_report.status, lean_report.proved), ("ok", True))
        self.assertTrue(lean_report.theorem(NAME).proved)
        tampered = self.tampered()
        with gcd_world(), patch.object(export, "check_lean", fake_check):
            with self.assertRaises(NotExportable) as caught:  # prove verifies the result before anything compiles
                prove(tampered, workspace=Path(self.id()), timeout=60.0)
        self.assertEqual(caught.exception.reason, "not_verified")
        self.assertEqual(len(calls), 1)

    def test_public_names(self):
        self.assertEqual(sorted(mathforge.formal.__all__), sorted(PUBLIC))
        for name in PUBLIC:
            self.assertTrue(hasattr(mathforge.formal, name), name)
        self.assertIs(mathforge.formal.to_lean, to_lean)
        self.assertIs(mathforge.formal.NotExportable, NotExportable)

    def test_exporters_load_on_first_use(self):
        program = ("import sys, mathforge.formal as formal\n"
                   "areas = ['mathforge.formal.exporters.' + area for area in formal.export.AREAS]\n"
                   "assert not any(name in sys.modules for name in areas), 'loaded early'\n"
                   "formal.exportable_operations()\n"
                   "assert all(name in sys.modules for name in areas), 'not loaded'\n"
                   "import mathforge\n")
        environment = dict(os.environ, PYTHONPATH=str(Path(mf.__file__).resolve().parents[1]))
        completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True,
                                   env=environment, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)


class FrameTests(unittest.TestCase):
    """The shared checks of test_formal_cases.py report every kind of broken area."""

    def problems(self):
        """Every check's problems, by check name, for the registries as they are now."""
        catalogue = formal_cases.merge()
        exports = formal_cases.export_cases(catalogue)
        return {check.__name__: check(catalogue, exports) for check in formal_cases.CHECKS}

    def assertReported(self, check, *fragments):
        found = self.problems()
        self.assertTrue(found[check], f"{check} found nothing; all problems: {found}")
        for fragment in fragments:
            self.assertTrue(any(fragment in problem for problem in found[check]), (fragment, found[check]))
        return found

    def test_a_sound_area_has_no_problems(self):
        with gcd_world():
            self.assertEqual(self.problems(), {check.__name__: [] for check in formal_cases.CHECKS})
            self.assertEqual(formal_cases.all_problems(), [])
            self.assertEqual(formal_cases.merge().area_of, {"integer_gcd": "ntheory"})
        with world():  # The empty registries of the start pass every check.
            self.assertEqual(formal_cases.all_problems(), [])

    def test_wrong_golden_statement(self):
        with gcd_world(golden=(" : Int.gcd 12 18 = 7",)):
            self.assertReported("check_golden", "integer_gcd", "Int.gcd 12 18 = 7")
        with gcd_world(golden=(GCD, GCD)):
            self.assertReported("check_golden", "integer_gcd")
        with gcd_world(golden=GCD):  # A str, not a tuple of statements
            self.assertReported("check_coverage", "GOLDEN")

    def test_missing_wrong_entry(self):
        with gcd_world(wrong=None):
            self.assertReported("check_coverage", "WRONG", "integer_gcd")
        with gcd_world(golden=None):
            self.assertReported("check_coverage", "GOLDEN", "integer_gcd")

    def test_wrong_value_that_is_the_true_value(self):
        with gcd_world(wrong=lambda value: value):
            self.assertReported("check_wrong_values", "integer_gcd", "true value")

    def test_wrong_value_of_another_type(self):
        def lenient(arguments, value, evidence):  # Writes any value, so only the type check can object.
            statement = f" : Int.gcd {lean_int(arguments['a'])} {lean_int(arguments['b'])} = {value}"
            return (theorem("integer_gcd", statement, tactic("norm_num"), "gcd"),)

        with gcd_world(exporter=lenient, wrong=lambda value: mf.Rational(value + 1)):
            self.assertReported("check_wrong_values", "integer_gcd", "type Rational", "type int")
        with gcd_world(wrong=lambda value: mf.Rational(value + 1)):
            self.assertReported("check_wrong_values", "integer_gcd", "Rational")
        with gcd_world(wrong=lambda value: 1 / 0):
            self.assertReported("check_wrong_values", "integer_gcd", "ZeroDivisionError")

    def test_statement_that_ignores_the_value(self):
        def recomputes(arguments, value, evidence):
            return gcd_exporter(arguments, math.gcd(arguments["a"], arguments["b"]), evidence)

        with gcd_world(exporter=recomputes):
            self.assertReported("check_wrong_values", "integer_gcd", "do not depend on the value")

    def test_wrong_value_that_is_refused_counts_as_rejected(self):
        def refuses_seven(arguments, value, evidence):
            if value == 7:
                raise NotExportable("out_of_scope", "no such gcd")
            return gcd_exporter(arguments, value, evidence)

        with gcd_world(exporter=refuses_seven):
            self.assertEqual(formal_cases.all_problems(), [])

    def test_non_deterministic_statement(self):
        counter = itertools.count()

        def flaky(arguments, value, evidence):
            item = gcd_exporter(arguments, value, evidence)[0]
            if next(counter) % 2:
                return (theorem("integer_gcd", item.statement + " ∧ True", item.proof, item.proves),)
            return (item,)

        with gcd_world(exporter=flaky, golden=None, wrong=None):
            self.assertReported("check_determinism", "integer_gcd")

    def expand_world(self, exporter, cases=EXPAND_CASES, golden=EXPAND_GOLDEN):
        return world(exporters={"algebra": {"expand_multivariate": exporter}},
                     cases={"algebra": {"expand_multivariate": cases}},
                     golden={"algebra": {"expand_multivariate": golden}},
                     wrong={"algebra": {"expand_multivariate": lambda value: value + 1}})

    def test_a_sound_symbolic_area_has_no_problems(self):
        with self.expand_world(expand_exporter("expand_multivariate")):
            self.assertEqual(self.problems(), {check.__name__: [] for check in formal_cases.CHECKS})
            self.assertEqual(formal_cases.check_hash_seeds(seeds=seeds_of_both_orders(),
                                                           setup=f"{__name__}:install_sound_area"), [])

    def test_order_that_follows_symbol_uids(self):
        # The operands of MathForge's own text follow the uids of the symbols. The rerun with the uids in descending
        # order reverses them every time, whatever uids the first run drew.
        with self.expand_world(uid_ordered_exporter):
            for attempt in range(3):
                with self.subTest(attempt=attempt):
                    found = self.problems()["check_determinism"]
                    self.assertEqual(len(found), 3, found)
                    for index, problem in enumerate(found):
                        self.assertIn(f"expand_multivariate[{index}]: the case run again with its symbols' uids in "
                                      "descending order gives another source", problem)

    def test_symbols_built_outside_the_cases(self):
        for exporter in (uid_ordered_exporter, expand_exporter("expand_multivariate")):
            with self.subTest(exporter=exporter.__name__), self.expand_world(exporter, SHARED_CASES):
                found = self.problems()["check_determinism"]
                self.assertEqual(len(found), 3, found)
                self.assertTrue(all("share the symbols x, y" in problem for problem in found), found)

    def test_order_that_follows_string_hashes(self):
        # One process always iterates the set alike; fresh processes under two seeds that order it differently
        # disagree with this process in at least one of them, for every case.
        seeds = seeds_of_both_orders()
        with self.expand_world(hash_ordered_exporter):
            self.assertEqual(self.problems()["check_determinism"], [])
            found = formal_cases.check_hash_seeds(seeds=seeds, setup=f"{__name__}:install_hash_ordered_area")
            self.assertEqual(len(found), 3, found)
            for index, problem in enumerate(found):
                self.assertIn(f"expand_multivariate[{index}]: the source here and the source under PYTHONHASHSEED=",
                              problem)
                self.assertIn("(x y : ℚ)", problem)
                self.assertIn("(y x : ℚ)", problem)
            found = formal_cases.check_hash_seeds(seeds=seeds[:1])  # Without setup the fresh process is not patched:
            named = {problem.split(":")[0] for problem in found}    # it exports the areas as they are on disk.
            self.assertLessEqual({f"expand_multivariate[{index}]" for index in range(3)}, named, found)
            self.assertTrue(all("only one process" in problem or problem.startswith("expand_multivariate[")
                                for problem in found), found)
            found = formal_cases.check_hash_seeds(seeds=seeds[:1], setup=f"{__name__}:no_such_function")
            self.assertEqual(len(found), 1, found)
            self.assertIn("the export in a fresh process failed: exit code", found[0])
        with world():
            self.assertEqual(formal_cases.check_hash_seeds(seeds=(1,), setup=f"{__name__}:no_such_function"), [])

    def test_one_input_counts_once(self):
        one = GCD_CASES[0]
        with gcd_world(cases=(one, one, one)):
            self.assertReported("check_coverage", "integer_gcd: the 3 cases hold 1 distinct input;")
        with gcd_world(cases=(one, GCD_CASES[1], lambda: mf.operations.integer_gcd(12, 18))):
            self.assertReported("check_coverage", "integer_gcd: the 3 cases hold 2 distinct inputs;")
        same = tuple(expand_case(BUILDS[0]) for _ in range(3))  # Fresh symbols each time, but one input
        with self.expand_world(expand_exporter("expand_multivariate"), same):
            self.assertReported("check_coverage", "expand_multivariate: the 3 cases hold 1 distinct input;")
        with gcd_world(cases=(one, one, lambda: 1 / 0)):  # check_exports reports the case that raised
            found = self.problems()
            self.assertFalse(any("distinct" in problem for problem in found["check_coverage"]), found)
            self.assertTrue(found["check_exports"])

    def test_documents_that_fail_the_scan_only_together(self):
        def linarith_gcd(arguments, value, evidence):
            item = gcd_exporter(arguments, value, evidence)[0]
            return (theorem("integer_gcd", item.statement, tactic("norm_num", "linarith"), item.proves),)

        def config_lcm(arguments, value, evidence):
            item = lcm_exporter(arguments, value, evidence)[0]
            return (theorem("integer_lcm", item.statement, tactic("simp (config := {decide := true})"), item.proves),)

        with world(exporters={"ntheory": {"integer_gcd": linarith_gcd, "integer_lcm": config_lcm}},
                   cases={"ntheory": {"integer_gcd": GCD_CASES, "integer_lcm": LCM_CASES}},
                   golden={"ntheory": {"integer_gcd": (GCD,), "integer_lcm": (" : Int.lcm 4 6 = 12",)}},
                   wrong={"ntheory": {"integer_gcd": wrong_gcd, "integer_lcm": wrong_gcd}}):
            found = self.problems()
        self.assertEqual(found["check_exports"], [])  # Every document passes the scan alone.
        for kind in ("cases", "wrong"):
            with self.subTest(kind=kind):
                self.assertTrue(any(problem.startswith(f"ntheory {kind}: the security scan rejects the source: "
                                                       "linarith config") and "integer_gcd, integer_lcm" in problem
                                    for problem in found["check_scan"]), found["check_scan"])

    def test_bad_theorem_name(self):
        def misnamed(arguments, value, evidence):
            return (dataclasses.replace(gcd_exporter(arguments, value, evidence)[0], name="mf_gcd"),)

        with gcd_world(exporter=misnamed):
            self.assertReported("check_exports", "integer_gcd", "lean_name")
        # A document that bypassed export_value: check_names judges the names themselves.
        document = LeanDocument("integer_gcd", theorems=(lean_theorem(name="Mf_integer_gcd_0123456789"),))
        twin = LeanDocument("integer_gcd", theorems=(lean_theorem(name=lean_name("integer_gcd", " : 1 = 1")),))
        exports = (formal_cases.Export("integer_gcd", 0, None, document, None),
                   formal_cases.Export("integer_gcd", 1, None, twin, None))
        problems = formal_cases.check_names(None, exports)
        self.assertTrue(any("Mf_integer_gcd_0123456789" in problem for problem in problems), problems)
        self.assertTrue(any("is not lean_name" in problem for problem in problems), problems)
        upper = lean_name("Det", GCD)  # lean_name itself, but not the pattern: the operation is not lower case
        document = LeanDocument("Det", theorems=(lean_theorem(name=upper),))
        problems = formal_cases.check_names(None, (formal_cases.Export("Det", 0, None, document, None),))
        self.assertEqual(len(problems), 1, problems)
        self.assertIn("does not match", problems[0])
        twice = (formal_cases.Export("integer_gcd", 0, None, LeanDocument("integer_gcd", theorems=(lean_theorem(),)),
                                     None),
                 formal_cases.Export("integer_gcd", 1, None,
                                     LeanDocument("integer_gcd", theorems=(lean_theorem(statement=" : 1 = 1"),)), None))
        self.assertTrue(any("two statements" in problem for problem in formal_cases.check_names(None, twice)))

    def test_source_the_scan_rejects(self):
        def unsafe(arguments, value, evidence):
            return (dataclasses.replace(gcd_exporter(arguments, value, evidence)[0], proves="gcd by an IO action"),)

        with gcd_world(exporter=unsafe):
            self.assertReported("check_exports", "integer_gcd", "security scan", "IO")
        document = LeanDocument("integer_gcd", theorems=(lean_theorem(proves="see #eval gcd"),))
        problems = formal_cases.check_scan(None, (formal_cases.Export("integer_gcd", 0, None, document, None),))
        self.assertTrue(any("#eval" in problem for problem in problems), problems)

    def test_fewer_than_three_cases(self):
        with gcd_world(cases=GCD_CASES[:2]):
            self.assertReported("check_coverage", "integer_gcd", "2 cases")

    def test_exporters_and_cases_must_match(self):
        with gcd_world(cases=None, golden=None, wrong=None):
            self.assertReported("check_coverage", "integer_gcd", "no CASES")
        with world(cases={"ntheory": {"integer_gcd": GCD_CASES}}, golden={"ntheory": {"integer_gcd": (GCD,)}},
                   wrong={"ntheory": {"integer_gcd": wrong_gcd}}):
            self.assertReported("check_coverage", "integer_gcd", "no exporter")
        with gcd_world(exporter_area="primes"):
            self.assertReported("check_coverage", "integer_gcd", "primes", "ntheory")
        with gcd_world(golden=None), patch.dict(formal_cases.MODULES["primes"].GOLDEN, {"integer_gcd": (GCD,)}):
            self.assertReported("check_coverage", "integer_gcd", "cases_primes")
        with gcd_world(), patch.dict(formal_cases.MODULES["primes"].CASES, {"integer_gcd": GCD_CASES}):
            with self.assertRaises(RuntimeError) as caught:
                formal_cases.merge()
            self.assertIn("cases_primes", str(caught.exception))
            self.assertTrue(formal_cases.all_problems())
        with gcd_world(), patch.dict(EXPORTER_MODULES["primes"].EXPORTERS, {"integer_gcd": gcd_exporter}):
            self.assertReported("check_coverage", "RuntimeError")

    def test_cases_must_export(self):
        lcm_case = GCD_CASES + (lambda: mf.operations.integer_lcm(4, 6),)
        lcm_registered = patch.dict(EXPORTER_MODULES["ntheory"].EXPORTERS, {"integer_lcm": lcm_exporter})
        with gcd_world(cases=lcm_case), lcm_registered:
            self.assertReported("check_exports", "integer_gcd[3]", "a Result of integer_lcm")
        with gcd_world(cases=GCD_CASES + (lambda: 1 / 0,)):
            self.assertReported("check_exports", "integer_gcd[3]", "ZeroDivisionError")
        with gcd_world(cases=GCD_CASES + (lambda: 12,)):
            self.assertReported("check_exports", "integer_gcd[3]", "not a Result")

        def limited(arguments, value, evidence):
            if abs(arguments["a"]) > 10 ** 6:
                raise NotExportable("too_large", "above the limit")
            if arguments["a"] < 0:
                raise NotExportable("out_of_scope", "negative")
            return gcd_exporter(arguments, value, evidence)

        big = (lambda: mf.operations.integer_gcd(10 ** 30, 18),)
        with gcd_world(exporter=limited, cases=GCD_CASES[:1] + GCD_CASES[2:] + big):
            self.assertEqual(formal_cases.all_problems(), [])  # A case that is too large may be refused.
        with gcd_world(exporter=limited, cases=big + GCD_CASES[:1] + GCD_CASES[2:]):
            self.assertReported("check_exports", "integer_gcd[0]", "too_large")
        with gcd_world(exporter=limited):
            self.assertReported("check_exports", "integer_gcd[1]", "out_of_scope")

    def test_module_names_follow_merge(self):
        with gcd_world():
            self.assertEqual(set(formal_cases.CASES), {"integer_gcd"})
            self.assertEqual(formal_cases.GOLDEN, {"integer_gcd": (GCD,)})
            self.assertEqual(formal_cases.WRONG, {"integer_gcd": wrong_gcd})
            self.assertEqual(formal_cases.AREA_OF, {"integer_gcd": "ntheory"})
        with self.assertRaises(AttributeError):
            formal_cases.NOT_A_NAME


class CompileFrameTests(unittest.TestCase):
    """The compile plans and their judgement, with tests/v10/fake_lean.py or a fake check in place of Lean."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)

    def fake(self, case="ok"):
        """A check that compiles with the fake compiler, which behaves as `case` says."""
        def check(source, *, timeout):
            return check_lean(f"-- fake: {case}\n" + source, workspace=self.workspace, timeout=timeout,
                              command=COMMAND)
        return check

    def plans(self, **options):
        with gcd_world(**options):
            catalogue = formal_cases.merge()
            return formal_cases.plan_cases("ntheory", catalogue), formal_cases.plan_wrong("ntheory", catalogue)

    def test_plans_hold_every_exported_case(self):
        cases, wrong = self.plans()
        self.assertEqual((cases.area, cases.kind, wrong.area, wrong.kind), ("ntheory", "cases", "ntheory", "wrong"))
        self.assertEqual(cases.operations, ("integer_gcd",))
        self.assertEqual([document.theorems[0].statement for document in cases.documents],
                         [GCD, " : Int.gcd (-12) 18 = 6", " : Int.gcd 0 0 = 0"])
        self.assertEqual(cases.owners[NAME], (("integer_gcd", 0),))
        self.assertEqual(cases.problems, ())
        self.assertEqual([document.theorems[0].statement for document in wrong.documents], [" : Int.gcd 12 18 = 7"])
        self.assertEqual(wrong.refused, ())
        with world():
            empty = formal_cases.plan_cases("ntheory")
        self.assertEqual((empty.operations, empty.documents), ((), ()))

    def test_true_cases_compile_and_wrong_values_do_not(self):
        cases, wrong = self.plans()
        run = formal_cases.run_compile(cases, check=self.fake("ok"))
        self.assertEqual(run.problems, ())
        self.assertEqual(len(run.reports), 1)
        self.assertTrue(run.reports[0].theorem(NAME).proved)
        self.assertNotIn("#print", run.sources[0])
        run = formal_cases.run_compile(wrong, check=self.fake("error"))  # Lean rejects the wrong statements...
        self.assertTrue(run.problems)  # ...but the fake rejects the control theorem too, so nothing is shown.
        self.assertTrue(any("control" in problem for problem in run.problems), run.problems)

    def test_failed_cases_are_reported(self):
        cases, _ = self.plans()
        run = formal_cases.run_compile(cases, check=self.fake("error"))
        self.assertEqual(len([problem for problem in run.problems if "not proved" in problem]), 3, run.problems)
        # The fake writes its one error on the first theorem's line: the problem of that case quotes it.
        self.assertTrue(any("integer_gcd[0]" in problem and "unsolved goals" in problem for problem in run.problems),
                        run.problems)
        self.assertFalse(any("integer_gcd[1]" in problem and "unsolved goals" in problem for problem in run.problems),
                         run.problems)
        run = formal_cases.run_compile(cases, check=self.fake("kernel"))  # The first theorem is missing.
        self.assertTrue(any("missing" in problem and "integer_gcd[0]" in problem for problem in run.problems),
                        run.problems)

    def test_wrong_values_that_compile_are_reported(self):
        _, wrong = self.plans()
        run = formal_cases.run_compile(wrong, check=self.fake("ok"))  # The fake proves every theorem.
        self.assertEqual(len(run.problems), 1, run.problems)
        self.assertIn("integer_gcd", run.problems[0])
        self.assertIn("7", run.problems[0])
        self.assertTrue(run.reports[0].theorem(formal_cases.CONTROL.theorems[0].name).proved)

    def test_the_control_theorem_guards_the_wrong_compile(self):
        _, wrong = self.plans()
        name = wrong.documents[0].theorems[0].name
        control = formal_cases.CONTROL.theorems[0].name
        for theorems, label in (((audit(name, False),), "control missing"),
                                ((audit(name, False), audit(control, False)), "control not proved")):
            with self.subTest(label=label):
                run = formal_cases.run_compile(wrong, check=lambda source, timeout: report("error", theorems))
                self.assertTrue(any("control" in problem for problem in run.problems), run.problems)
        run = formal_cases.run_compile(wrong, check=lambda source, timeout: report(
            "error", (audit(name, False), audit(control))))
        self.assertEqual(run.problems, ())
        run = formal_cases.run_compile(wrong, check=lambda source, timeout: report("error", (audit(control),)))
        self.assertEqual(run.problems, ())  # A theorem that Lean rejected outright is missing: not proved.

    def test_reports_that_show_nothing_are_problems(self):
        cases, wrong = self.plans()
        for status in ("unavailable", "rejected", "timeout"):
            for plan in (cases, wrong):
                with self.subTest(status=status, kind=plan.kind):
                    run = formal_cases.run_compile(plan, check=lambda source, timeout, status=status: report(status))
                    self.assertEqual(len(run.problems), 1, run.problems)  # One line, not one per theorem
                    self.assertIn(f"the compile shows nothing: status {status}", run.problems[0])
                    self.assertNotIn("control", run.problems[0])
        with tempfile.TemporaryDirectory() as empty:  # The real check_lean with no toolchain
            run = formal_cases.run_compile(cases, check=functools.partial(check_lean, workspace=Path(empty)))
        self.assertTrue(any("unavailable" in problem for problem in run.problems), run.problems)

    def test_cases_of_an_area_that_export_nothing_are_a_problem(self):
        def refuses(arguments, value, evidence):
            raise NotExportable("too_large", "everything")

        cases, wrong = self.plans(exporter=refuses)
        self.assertEqual(cases.documents, ())
        self.assertTrue(cases.problems)
        self.assertEqual((wrong.documents, wrong.refused), ((), ("integer_gcd",)))
        self.assertEqual(formal_cases.run_compile(wrong, check=self.fake("ok")).problems, ())

    def test_messages_point_at_the_failing_theorem(self):
        cases, _ = self.plans()
        source = combined_source(cases.documents)
        second = f"theorem {cases.documents[1].theorems[0].name} : Int.gcd (-12) 18 = 6 := by"
        line = source.split("\n").index(second) + 1
        names = [document.theorems[0].name for document in cases.documents]
        message = LeanMessage("error", line + 1, 2, None, None, "linarith failed")
        lean_report = report("error", (audit(names[0]), audit(names[1], False), audit(names[2])), (message,))
        run = formal_cases.run_compile(cases, check=lambda source, timeout: lean_report)
        failing = [problem for problem in run.problems if names[1] in problem]
        self.assertEqual(len(failing), 1, run.problems)
        self.assertIn("linarith failed", failing[0])
        self.assertFalse(any("linarith failed" in problem for problem in run.problems if problem not in failing))

    def test_batches_stay_under_the_size_limit(self):
        cases, wrong = self.plans()
        with gcd_world():
            documents = tuple(export_value("integer_gcd", {"a": a, "b": 18}, math.gcd(a, 18), ()) for a in range(1, 13))
        limit = len(combined_source(documents[:3]).encode("utf-8")) + 10
        batches = formal_cases.batches(documents, limit)
        self.assertGreater(len(batches), 3)
        self.assertEqual([document for batch in batches for document in batch], list(documents))
        for batch in batches:
            self.assertLessEqual(len(combined_source(batch).encode("utf-8")), limit)
        for batch in formal_cases.batches(documents, limit, (formal_cases.CONTROL,)):
            self.assertLessEqual(len(combined_source((formal_cases.CONTROL, *batch)).encode("utf-8")), limit)
        self.assertEqual(formal_cases.batches(documents, MAX_SOURCE_BYTES), [list(documents)])
        self.assertEqual(formal_cases.batches(documents, 1), [[document] for document in documents])
        self.assertEqual(formal_cases.batches((), MAX_SOURCE_BYTES), [])
        seen = []
        owners = {document.theorems[0].name: (("integer_gcd", index),) for index, document in enumerate(documents)}
        plan = dataclasses.replace(cases, documents=documents, owners=owners)
        with patch.object(formal_cases, "MAX_BATCH_BYTES", limit):
            run = formal_cases.run_compile(plan, check=lambda source, timeout: seen.append(source) or report(
                "ok", tuple(audit(name) for name in owners)))
        self.assertEqual(len(seen), len(batches))
        self.assertEqual(run.sources, tuple(seen))
        self.assertEqual(run.problems, ())
        self.assertEqual(sum(source.count("\ntheorem ") for source in seen), len(documents))

    def test_selected_areas(self):
        self.assertEqual(formal_cases.selected_areas({}), AREAS)
        self.assertEqual(formal_cases.selected_areas({"MATHFORGE_LEAN_AREAS": ""}), AREAS)
        self.assertEqual(formal_cases.selected_areas({"MATHFORGE_LEAN_AREAS": "primes, ntheory,primes"}),
                         ("ntheory", "primes"))
        with self.assertRaises(ValueError):
            formal_cases.selected_areas({"MATHFORGE_LEAN_AREAS": "ntheory,numbers"})


if __name__ == "__main__":
    unittest.main()
