"""The Lean runner without Lean: the security scan, the audit, the report and the process handling (v0.10).

mathforge.formal.runner decides whether MathForge may say "Lean proved it", so these tests try to make it say so
wrongly: forged, missing, truncated and duplicated audits, sources that run code at compile time, compilers that hang,
flood their output or write garbage. The compiler is tests/v10/fake_lean.py, run as command=[python, fake_lean.py]
(or through a fake lake for the toolchain path); it replays the real records of data/lean_messages.jsonl. Every test
uses its own temporary workspace and never touches the real one. Compiling with the real Lean is
test_formal_runner_real.py.
"""

import base64
import errno
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from mathforge.formal import runner
from mathforge.formal.runner import (ALLOWED_HASH_COMMANDS, ALLOWED_IMPORT_ROOTS, ALLOWED_OPTIONS, MAX_MESSAGE_CHARS,
                                     MAX_MESSAGES, MAX_SOURCE_BYTES, META_ROOTS, STANDARD_AXIOMS, STATUSES,
                                     LeanReport, TheoremAudit, Toolchain, check_lean, find_toolchain, scan_source)
from mathforge.formal.workspace import install_workspace

from . import fake_lean

FAKE = Path(fake_lean.__file__).resolve()
COMMAND = (sys.executable, str(FAKE))
DATA = Path(__file__).resolve().parent / "data"
RECORDS = {record["case"]: record
           for record in map(json.loads, (DATA / "lean_messages.jsonl").read_text("utf-8").splitlines())}
BOM = b"\xef\xbb\xbf"
THEOREM_T = "theorem t : (2 : ℕ) + 2 = 4 := by norm_num\n"
THREE = ("theorem a : (2 : ℕ) + 2 = 4 := by norm_num\n\ntheorem b : (2 : ℕ) + 2 = 5 := by norm_num\n\n"
         "theorem c : (3 : ℕ) + 3 = 6 := by norm_num\n")


def fake(case, body=THEOREM_T, imports="import Mathlib\n"):
    """A source for the fake compiler: line 1 names the case, line 2 imports, line 4 starts the body."""
    return f"-- fake: {case}\n{imports}\n{body}"


def wait_gone(pid, seconds=10.0):
    """Whether a process has stopped within some seconds (a killed process may take a moment to go)."""
    deadline = time.monotonic() + seconds
    while fake_lean.process_running(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


class FakeCompilerCase(unittest.TestCase):
    """A temporary workspace and a log of the fake compiler's calls."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.log = self.root / "fake.log"
        environment = patch.dict(os.environ, {"FAKE_LEAN_LOG": str(self.log)})
        environment.start()
        self.addCleanup(environment.stop)

    def check(self, source, **options):
        options.setdefault("command", COMMAND)
        options.setdefault("workspace", self.workspace)
        report = check_lean(source, **options)
        self.assertIsInstance(report, LeanReport)
        self.assertIn(report.status, STATUSES)
        self.assertEqual(report.proved, report.reason == "")
        if report.proved:
            self.assertEqual(report.status, "ok")
            self.assertTrue(report.theorems)
            self.assertTrue(all(theorem.proved for theorem in report.theorems))
        return report

    def calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text("utf-8").splitlines()]

    def compiled(self, call):
        return base64.b64decode(call["data"])

    def leftovers(self):
        return sorted((self.workspace / runner.CHECK_DIRECTORY).glob("*.lean"))


class ContractTests(unittest.TestCase):
    def test_constants_are_the_plans(self):
        self.assertEqual(STANDARD_AXIOMS, frozenset({"propext", "Classical.choice", "Quot.sound"}))
        self.assertEqual((MAX_SOURCE_BYTES, MAX_MESSAGES, MAX_MESSAGE_CHARS), (262_144, 100, 4_000))
        self.assertEqual(STATUSES, ("ok", "error", "rejected", "unavailable", "timeout"))
        self.assertEqual(ALLOWED_IMPORT_ROOTS, ("Mathlib", "Batteries", "Aesop", "Std", "Init"))
        self.assertEqual(ALLOWED_HASH_COMMANDS, ("#check", "#print", "#synth", "#reduce"))
        self.assertEqual(ALLOWED_OPTIONS, ("maxHeartbeats", "maxRecDepth", "maxSynthPendingDepth", "autoImplicit",
                                           "relaxedAutoImplicit", "exponentiation.threshold", "synthInstance.", "pp.",
                                           "linter.", "trace."))
        self.assertEqual(META_ROOTS, ("Lean", "Elab", "Meta", "Qq", "ProofWidgets", "Lake", "System"))

    def test_report_looks_up_theorems_by_name(self):
        audit = TheoremAudit(name="A.b", axioms=("propext",), proved=True)
        report = LeanReport(status="ok", proved=True, reason="", messages=(), theorems=(audit,), seconds=1.0,
                            toolchain="")
        self.assertIs(report.theorem("A.b"), audit)
        self.assertIsNone(report.theorem("b"))

    def test_argument_types(self):
        for arguments, options, error in (((b"theorem t : True := trivial",), {}, TypeError),
                                          ((None,), {}, TypeError),
                                          (("",), {"timeout": "1"}, TypeError),
                                          (("",), {"timeout": True}, TypeError),
                                          (("",), {"memory_mb": 1.5}, TypeError),
                                          (("",), {"memory_mb": True}, TypeError),
                                          (("",), {"command": "python"}, TypeError),
                                          (("",), {"command": [sys.executable, 1]}, TypeError),
                                          (("",), {"workspace": 1}, TypeError),
                                          (("",), {"timeout": 0}, ValueError),
                                          (("",), {"timeout": -1.0}, ValueError),
                                          (("",), {"timeout": math.nan}, ValueError),
                                          (("",), {"timeout": math.inf}, ValueError),
                                          (("",), {"memory_mb": 0}, ValueError),
                                          (("",), {"command": []}, ValueError)):
            with self.subTest(arguments=arguments, options=options), self.assertRaises(error):
                check_lean(*arguments, **options)
        with self.assertRaises(TypeError):
            scan_source(None)
        with self.assertRaises(TypeError):
            find_toolchain(1)


class ScanTests(FakeCompilerCase):
    def assert_rejected(self, source, token):
        self.assertEqual(scan_source(source), token, source)
        report = self.check(source)
        self.assertEqual((report.status, report.proved, report.reason), ("rejected", False, "unsafe_source:" + token))
        self.assertEqual((report.messages, report.theorems, report.seconds, report.toolchain), ((), (), None, ""))

    def test_compile_time_code_is_rejected_before_compiling(self):
        header = "import Mathlib\n\n"
        cases = ((header + "#eval 1\n", "#eval"),
                 (header + "#guard true\n", "#guard"),
                 (header + "run_cmd pure ()\n", "run_cmd"),
                 (header + "theorem t : True := by\n  run_tac pure ()\n", "run_tac"),
                 (header + "theorem t : True := by_elab pure ()\n", "by_elab"),
                 (header + "initialize counter : Nat ← pure 0\n", "initialize"),
                 (header + 'macro "go" : tactic => `(tactic| trivial)\n', "macro"),
                 (header + "simproc foo (_) := fun _ => pure .continue\n", "simproc"),
                 (header + 'def f := IO.FS.readFile "secret"\n', "IO"),
                 (header + "def f := Std.Internal.IO.Async.sleep 1\n", "IO"),
                 (header + "def f := unsafeCast 1\n", "unsafeCast"),
                 (header + "open Lean Elab in\ntheorem t : True := trivial\n", "Lean"),
                 (header + "open Nat -- c\n  Lean\ntheorem t : True := trivial\n", "Lean"),
                 (header + "open _root_.Lean\ntheorem t : True := trivial\n", "Lean"),
                 (header + "def f := Lean.Elab.Command.elabCommand\n", "Lean"),
                 (header + "def f := «Lean».Elab.foo\n", "Lean"),
                 (header + "def f := System.FilePath.readDir\n", "System"),
                 ("import Foo\n\ntheorem t : True := trivial\n", "import Foo"),
                 ("import Lean\n\ntheorem t : True := trivial\n", "import Lean"),
                 (header + "@[tactic foo] def f := 1\n", "attribute tactic"))
        for source, token in cases:
            with self.subTest(token=token, source=source):
                self.assert_rejected(source, token)
        self.assertEqual(self.calls(), [])  # Nothing was compiled,
        self.assertFalse((self.workspace / runner.CHECK_DIRECTORY).exists())  # and nothing was written.

    def test_more_forbidden_constructs(self):
        header = "import Mathlib\n\n"
        cases = ((header + "#exit\n", "#exit"),
                 (header + "#eval! 1\n", "#eval!"),
                 (header + "#check_failure f\n", "#check_failure"),
                 (header + "elab \"x\" : term => default\n", "elab"),
                 (header + "syntax \"x\" : term\n", "syntax"),
                 (header + "local notation \"π'\" => 3\n", "notation"),
                 (header + "notation3 \"π'\" => 3\n", "notation3"),
                 (header + "binder_predicate x \" ≫ \" y:term => `($x > $y)\n", "binder_predicate"),
                 (header + "infixl:65 \" +' \" => Nat.add\n", "infixl"),
                 (header + "register_simp_attr my_simp\n", "register_simp_attr"),
                 (header + "declare_aesop_rule_sets [x]\n", "declare_aesop_rule_sets"),
                 (header + "@[extern \"c_fn\"] opaque f : Nat\n", "extern"),
                 (header + "@[implemented_by g] def f := 1\n", "implemented_by"),
                 (header + "def s := include_str \"secret.txt\"\n", "include_str"),
                 (header + "unsafe def f := 1\n", "unsafe"),
                 (header + "def f := Nat.UNSAFE_thing\n", "UNSAFE_thing"),
                 (header + "def f (x : MetaM Unit) := x\n", "MetaM"),
                 (header + "def f := Mathlib.Meta.NormNum.isNat\n", "Meta"),
                 (header + "open scoped Qq\n", "Qq"),
                 (header + "namespace Lean\n", "Lean"),
                 (header + "export Lean (Name)\n", "Lean"),
                 (header + "open Nat /- a\n block -/ hiding foo (bar) ProofWidgets\n", "ProofWidgets"),
                 (header + "open Foo renaming a → b, c -> Lake\n", "Lake"),
                 ("import Mathlib\nimport Std.Data\nimport all Mathlib\n", "import all"),
                 ("import Plausible\n", "import Plausible"),
                 (header + "set_option debug.skipKernelTC true in\ntheorem t : True := trivial\n",
                  "set_option debug.skipKernelTC"),
                 (header + "set_option Elab.async false\n", "set_option Elab.async"),
                 (header + "set_option compiler.small true\n", "set_option compiler.small"),
                 (header + "set_option maxHeartbeatsX 1\n", "set_option maxHeartbeatsX"),
                 (header + "set_option /- hidden -/ compiler.extract_closed false\n",
                  "set_option compiler.extract_closed"),
                 (header + "set_option\n", "set_option"),
                 (header + "attribute [local init foo] bar\n", "attribute init"),
                 (header + "@[simp, csimp] theorem t : True := trivial\n", "attribute csimp"),
                 (header + "@[to_additive (attr := delab foo)] theorem t : True := trivial\n",
                  "attribute to_additive"),  # Not on the list of ALLOWED_ATTRIBUTES: what it takes is not read.
                 (header + "attribute [command_elab x] y\n", "command_elab"),  # A word ending with elab
                 (header + "theorem t : True := by\n  first | 2macro\n", "macro"))  # Lean reads 2, then macro.
        for source, token in cases:
            with self.subTest(token=token):
                self.assertEqual(scan_source(source), token, source)
        self.assertEqual(self.calls(), [])

    def test_guillemets_neither_join_nor_hide_words(self):
        """«» quote one name: deleting them would join run_cmd«Lean» into one word, and a quoted name may hold a
        comment mark that the scan would read as a comment."""
        self.assert_rejected(fake("ok", 'run_cmd«Lean».logInfo "MFREVIEW"\n' + THEOREM_T), "run_cmd")
        self.assert_rejected(fake("ok", "open«Lean»Elab in\n" + THEOREM_T), "Lean")
        self.assert_rejected(fake("ok", "set_option«debug».skipKernelTC true in\n" + THEOREM_T),
                             "set_option debug.skipKernelTC")
        for source, token in (("namespace «/-» Nat «-/»\n", "«/-»"),
                              ("theorem «a -- b» : True := trivial\n", "«a -- b»"),
                              ("def f := Lean.«Elab».foo\n", "Lean"),
                              ("def f := «Lean».«Elab».foo\n", "Lean"),
                              ("def «Lean».«Meta» := 1\n", "Lean")):
            with self.subTest(source=source):
                self.assertEqual(scan_source(source), token)
        for source in ("theorem «my theorem» : True := trivial\n", "def Nat.«1» := 1\n",
                       "theorem t : («x» : ℕ) = «x» := rfl\n", "theorem «a/b» : True := trivial\n"):
            with self.subTest(source=source):
                self.assertIsNone(scan_source(source))

    def test_namespace_commands_take_names_like_open(self):
        """with_weak_namespace and scoped[...] enter a namespace, so a name after them is read like one after open."""
        delab = ("with_weak_namespace Lean\n  @[app_delab Nat.succ] def mfDelab : PrettyPrinter.Delaborator.Delab :="
                 " pure (mkIdent `MFREVIEW_DELAB_RAN)\n#check Nat.succ 1\n")
        forge = ("with_weak_namespace Lean\n  def u (x : ℚ) (h : 0 < x) : 0 < x := by\n"
                 "    linarith (config := { discharger := do\n"
                 "      Core.withOptionsUnrestricted (fun o => o.setBool `debug.skipKernelTC true)\n"
                 "          (addDecl (.thmDecl { name := `bad, levelParams := [], type := mkConst ``False, "
                 "value := mkConst ``True.intro }))\n"
                 "      ({} : Mathlib.Tactic.Linarith.LinarithConfig).discharger })\n")
        self.assert_rejected(fake("ok", delab + THEOREM_T), "Lean")
        self.assert_rejected(fake("ok", forge + THEOREM_T), "Lean")
        for source, token in (("with_weak_namespace Nat\nwith_weak_namespace /- c -/ Elab\ndef x := 1\n", "Elab"),
                              ("scoped[Lean] infix:50 \" ≺ \" => Nat.lt\n", "Lean"),
                              ("@[app_delab Nat.succ] def f := 1\n", "app_delab")):  # A word ending with elab
            with self.subTest(source=source):
                self.assertEqual(scan_source(source), token)
        self.assertIsNone(scan_source("with_weak_namespace Nat\n  theorem t : True := trivial\n"))

    def test_code_in_tactic_options_and_attributes_is_rejected(self):
        """Mathlib runs a linarith config, preprocessor or oracle as meta code, and attributes such as gcongr_forward
        register a function of the source; their types need not be written where an expected type gives them."""
        self.assert_rejected("import Mathlib\ntheorem t (x : ℚ) (h : 0 < x) : 0 < x := by\n"
                             "  linarith (config := { discharger := do\n"
                             "    println! \"MFREVIEW printed by a linarith discharger of the source\"\n"
                             "    ({} : Mathlib.Tactic.Linarith.LinarithConfig).discharger })\n", "linarith config")
        self.assert_rejected("import Mathlib\n@[gcongr_forward] def mfFwd : Mathlib.Tactic.GCongr.ForwardExt where\n"
                             "  eval _ _ := do\n    println! \"MFREVIEW printed by a gcongr_forward extension\"\n"
                             "    failure\ntheorem t (a b c : ℕ) (h : a ≤ b) : a + c ≤ b + c := by gcongr\n",
                             "attribute gcongr_forward")
        self.assert_rejected("import Mathlib\nimport Std.Time\n\n"
                             "def clock : Mathlib.Tactic.Linarith.GlobalBranchingPreprocessor where\n"
                             "  description := \"clock\"\n  transform := fun _ _ => do\n"
                             "    let t ← Std.Time.Timestamp.now\n"
                             "    throwError s!\"compile-time clock read: {t}\"\n\n"
                             "theorem t1 (x : ℚ) (h : 0 < x) : 0 < x := by\n  linarith (preprocessors := [clock])\n",
                             "GlobalBranchingPreprocessor")
        header = "import Mathlib\n\ntheorem t (x : ℚ) (h : 0 < x) : 0 < x := by\n  "
        for tactic, token in (("linarith (config := ⟨do\n    let _ ← Std.Time.Timestamp.now\n    pure (), true, "
                               ".reducible, true, false, true, [], .simplexAlgorithmSparse⟩)", "linarith config"),
                              ("nlinarith! (config := .mk (pure ()))", "linarith config"),
                              ("linarith (preprocessors := [{ description := \"\", transform := fun _ _ => failure }])",
                               "preprocessors"),
                              ("linarith (oracle := ⟨fun _ _ => failure⟩)", "oracle"),
                              ("aesop (add safe tactic (by positivity))", "(add"),
                              ("aesop («add» norm unfold f)", "(add"),
                              ("exact by_elabq pure q(h)", "by_elabq"),
                              ("run_tacq pure ()", "run_tacq"),
                              ("positivity\n@[positivity _] def p := 1", "attribute positivity"),
                              ("norm_num\n@[norm_num _] def n := 1", "attribute norm_num"),
                              ("aesop\n@[aesop safe] def a := 1", "attribute aesop")):
            with self.subTest(token=token, tactic=tactic):
                self.assertEqual(scan_source(header + tactic + "\n"), token)
        for tactic in ("linarith", "nlinarith [sq_nonneg (x - 1), h]", "linarith (splitNe := true)",
                       "linarith -- with the default config",
                       "simp (config := { decide := true })"):
            with self.subTest(tactic=tactic):
                self.assertIsNone(scan_source(header + tactic + "\n"))
        self.assertEqual(scan_source(header + "simp (config := {})\n  linarith\n"), "linarith config")

    def test_evaluating_terms_is_rejected(self):
        self.assert_rejected('import Mathlib\ntheorem t : (eval% (dbgTrace "MFREVIEW evaluated by eval%" fun _ => '
                             "(2 + 2 : Nat))) = 4 := rfl\n", "eval%")
        self.assertEqual(scan_source("test_extern Nat.add 1 2\n"), "test_extern")

    def test_attributes_come_from_a_list(self):
        for source in ("@[simp, norm_cast] theorem t : True := trivial\n", "attribute [local simp] Nat.add_comm\n",
                       "attribute [-simp] Nat.add_comm\n", "@[simp high] theorem t : True := trivial\n",
                       "@[instance 100] def i : Inhabited ℕ := ⟨0⟩\n",
                       "@[scoped simp ←] theorem t : True := trivial\n",
                       "@[ext, reducible] structure P where\n  x : ℕ\n", "attribute [simp] foo bar\n"):
            with self.subTest(source=source):
                self.assertIsNone(scan_source(source))
        for source, token in (("@[app_unexpander Nat.succ] def f := 1\n", "attribute app_unexpander"),
                              ("@[simp, scoped my_attr] theorem t : True := trivial\n", "attribute my_attr"),
                              ("attribute [local simp, coe, env_linter] foo\n", "attribute env_linter"),
                              ('@[simp, deprecated "use u"] theorem t : True := trivial\n', 'attribute "'),
                              ("@[simp /- ] -/, tactic x] theorem t : True := trivial\n", "attribute /-"),
                              ("@[simp «]», tactic x] theorem t : True := trivial\n", "attribute «"),
                              ("@[simp 'a', tactic x] theorem t : True := trivial\n", "attribute '"),
                              ("@[local tactic foo] def f := 1\n", "attribute tactic"),
                              ("attribute /- c -/ [macro_rules x] y\n", "macro_rules")):  # A forbidden word, earlier
            with self.subTest(source=source):
                self.assertEqual(scan_source(source), token)

    def test_a_keyword_in_a_string_or_comment_hides_nothing(self):
        """A comment mark inside a string, a number or character literal before a word, or a malformed literal that
        makes Lean resume reading inside a word: each keyword is still read on its own."""
        skip = "set_option debug.skipKernelTC true in\ntheorem bad : (1 : Nat) = 2 := by decide +kernel\n"
        cases = (('def s := "set_option /-"\n' + skip + "-- -/ maxHeartbeats\n", "set_option debug.skipKernelTC"),
                 ("-- import /-\nimport Lean\n-- -/ Mathlib\n", "import Lean"),
                 ('def s := "open /-"\nopen Lean\n-- -/\n', "Lean"),
                 ('def s := "attribute /-"\nattribute [app_unexpander Nat.succ] foo\n-- -/\n',
                  "attribute app_unexpander"),
                 ("/- '-/ " + skip + "-- -/ maxHeartbeats\n", "set_option debug.skipKernelTC"),
                 ("def x := 0b1" + skip, "set_option debug.skipKernelTC"),
                 ("def x := 0x1Fopen Lean\n", "Lean"),
                 ("def x := 0o7run_cmd pure ()\n", "run_cmd"),
                 ("def x := 1e5run_cmd pure ()\n", "run_cmd"),
                 ("def x := 2.5E-3run_cmd pure ()\n", "run_cmd"),
                 ("def x := 1_0run_cmd pure ()\n", "run_cmd"),
                 ("def c := 'a'" + skip, "set_option debug.skipKernelTC"),
                 ("def c := '\\n'run_cmd pure ()\n", "run_cmd"),
                 ("def c := '\\x41'run_cmd pure ()\n", "run_cmd"),
                 ("def c := '\\u0041'open Lean\n", "Lean"),
                 ("def b := !1e5" + skip, "set_option debug.skipKernelTC"),
                 ('def s := "\\x4run_cmd pure ()\n', "x4run_cmd"),  # Lean resumes reading at "run_cmd".
                 ('def s := "\\x4macro \"go\" : tactic => `(tactic| trivial)\n', "x4macro"),
                 ("def c := 'axopen Lean\n", "Lean"),
                 ("def c := 'axattribute [app_unexpander Nat.succ] f\n", "attribute app_unexpander"),
                 ("def x := 0bxelab \"x\" : term => default\n", "xelab"))
        for source, token in cases:
            with self.subTest(source=source):
                self.assertEqual(scan_source("import Mathlib\n\n" + source), token)
        for source in ("example : 'a' ≠ 'b' := by decide", "example : (0x1F : ℕ) = 31 := by norm_num",
                       "example : (1.5e3 : ℝ) = 1500 := by norm_num", "example : '\\'' = '\\'' := rfl",
                       "theorem t (x : ℕ) (h : x' = 1) (h' : x'' = 2) : x' + x'' = 3 := by omega",
                       "theorem t (h : 1 = 1 ∧ (2 = 2 ∧ 3 = 3)) : 3 = 3 := h.2.2",
                       "example : [1, 2].length = 2 := rfl", "example : (2 : ℕ) ^ 10 = 1024 := by norm_num"):
            with self.subTest(source=source):
                self.assertIsNone(scan_source("import Mathlib\n\n" + source + "\n"))

    def test_the_scan_reads_the_text_once(self):
        """Sources that would make a rescanning scanner quadratic, at the largest size, are scanned quickly."""
        for unit, token in (("open ", None), ("import /- ", "import"), ("@[", None), ("set_option /- ", "set_option"),
                            ("attribute [", "attribute attribute"), ("/-", None), ("a.", None), ("open (", None),
                            ("-- x\n", None), ("Nat.", None), ("«", None), ("»", None), ("«a».", None),
                            ("x.«", None), ("'", None), ("'a'", None), ("0b", None), ("1e", None), ("0x1.", None),
                            ("(", None), ("@[simp, ", None), ("attribute [simp] x ", None), ("@[simp (", None),
                            ("with_weak_namespace ", None), ("scoped[", None),
                            ("config := linarith ", "linarith config"), ("«a /- »", "«a /- »"), ("a «", None),
                            ("@[@[simp] ", None), ("@[a, [b], ", "attribute a"), ("( add ", "(add"), ("'\\x", None)):
            source = unit * (MAX_SOURCE_BYTES // len(unit.encode("utf-8")))
            started = time.monotonic()
            self.assertEqual(scan_source(source), token, unit)
            self.assertLess(time.monotonic() - started, 5.0, unit)

    def test_the_first_match_in_the_text_is_the_token(self):
        self.assertEqual(scan_source("import Lean\n#eval 1\n"), "import Lean")
        self.assertEqual(scan_source("theorem t : True := trivial\n#eval 1\nimport Lean\n"), "#eval")
        self.assertEqual(scan_source("def f := IO.x\ndef g := macro\n"), "IO")
        self.assertEqual(scan_source("def g := macro\ndef f := IO.x\n"), "macro")
        self.assertEqual(scan_source("open System\nopen Lean\n"), "System")
        self.assertEqual(scan_source("import Lean.Elab\n"), "import Lean.Elab")  # The keyword starts the match.
        self.assertEqual(scan_source("@[csimp] def f := System.x\n"), "attribute csimp")
        self.assertEqual(scan_source("def f := System.IO.x\n"), "System")
        self.assertEqual(scan_source("def f := unsafeIO\n"), "unsafeIO")

    def test_kernel_check_cannot_be_disabled(self):
        self.assert_rejected(fake("ok", "set_option debug.skipKernelTC true in\n" + THEOREM_T),
                             "set_option debug.skipKernelTC")
        for option in ("set_option maxRecDepth 8000 in\n", "set_option maxHeartbeats 400000\n",
                       "set_option linter.unusedVariables false\n", "set_option synthInstance.maxHeartbeats 0 in\n",
                       "set_option pp.all true in\n", "set_option exponentiation.threshold 600 in\n",
                       "set_option «autoImplicit» false\n"):
            with self.subTest(option=option):
                source = fake("ok", option + THEOREM_T)
                self.assertIsNone(scan_source(source))
                report = self.check(source)
                self.assertTrue(report.proved, report)

    def test_the_error_limit_cannot_be_set_by_the_source(self):
        """The compiler runs with -DmaxErrors=0 so that the audit runs after any number of errors; a source may not
        set a limit of its own."""
        self.assertFalse(runner._option_allowed("maxErrors"))
        for option in ("set_option maxErrors 1 in\n", "set_option maxErrors 0\n", "set_option «maxErrors» 5 in\n"):
            with self.subTest(option=option):
                self.assert_rejected(fake("ok", option + THEOREM_T), "set_option maxErrors")
        self.assertEqual(self.calls(), [])

    def test_forbidden_words_in_comments_and_strings_are_rejected_too(self):
        self.assertEqual(scan_source(fake("ok", "-- #eval 1\n" + THEOREM_T)), "#eval")
        self.assertEqual(scan_source(fake("ok", 'def s := "run_cmd"\n' + THEOREM_T)), "run_cmd")
        self.assertEqual(scan_source(fake("ok", "/- open Lean -/\n" + THEOREM_T)), "Lean")
        for comment in ("-- Lean 4 proof\n", "-- for example, a prefix_sum lemma\n"):
            with self.subTest(comment=comment):
                source = fake("ok", comment + THEOREM_T)
                self.assertIsNone(scan_source(source))
                self.assertTrue(self.check(source).proved)

    def test_ordinary_proofs_pass_the_scan(self):
        for case in ("ok", "classical", "namespaced", "two", "noaxioms", "warning", "error", "sorry", "native",
                     "axiom", "kernel", "example", "unknown", "statement_error", "unclosed_comment"):
            with self.subTest(case=case):
                self.assertIsNone(scan_source(RECORDS[case]["source"]))
        ordinary = ("example : (2 : ℕ) + 2 = 4 := by norm_num",
                    "open Nat\ntheorem t : Nat.Prime 7 := by norm_num",
                    "open Finset in\ntheorem t : ∑ i ∈ range 3, i = 3 := by decide",
                    "open scoped BigOperators\nopen Real Polynomial Matrix",
                    "namespace Foo\ntheorem prefix_sum : True := trivial\nend Foo",
                    "theorem t (x : ℝ) : x ^ 2 + x + 1 ≠ 0 := by nlinarith [sq_nonneg (x + 1 / 2)]",
                    "theorem t : Nat.Prime 1000003 := by\n  primality (cert := .witnesses [.lucas { root := 2, "
                    "primeFactors := [2, 3] }])",
                    "theorem t : 7 ^ 5 % 11 = 10 := by rw [← Nat.powMod_def]; decide +kernel",
                    "theorem t : !![1, 1; 1, 0] ^ 2 = !![2, 1; 1, 1] := by decide +kernel",
                    "@[simp] lemma l : True := trivial\nattribute [simp] l",
                    "theorem t : True := by native_decide",
                    "axiom cheat : False",
                    "#check Nat.Prime\n#print axioms t\n#synth Inhabited ℕ\n#reduce 2 + 2",
                    "theorem h₁ (α : Type) (x : α) : x = x := rfl",
                    "theorem t : macro_count = 1 := rfl",  # Not a forbidden word: one identifier.
                    "theorem t : Foo.macro = x.run_cmd' := rfl",  # Parts of dotted names, and run_cmd' is a name.
                    "-- MathForge integer_gcd. Proves: gcd(12, 18) = 6.\ntheorem mf_integer_gcd_0123456789 : "
                    "Int.gcd 12 18 = 6 := by norm_num")
        for source in ordinary:
            with self.subTest(source=source):
                self.assertIsNone(scan_source("import Mathlib\n\n" + source + "\n"))

    def test_source_too_large_is_rejected(self):
        line = "-- fake: ok\nimport Mathlib\n\n" + THEOREM_T
        exact = line + "-" * (MAX_SOURCE_BYTES - len(line.encode("utf-8")))
        self.assertEqual(len(exact.encode("utf-8")), MAX_SOURCE_BYTES)
        self.assertTrue(self.check(exact).proved)  # The limit itself is allowed.
        for source in (exact + "-", line + "ℚ" * (MAX_SOURCE_BYTES // 3)):  # Bytes count, not characters.
            with self.subTest(length=len(source)):
                self.assertGreater(len(source.encode("utf-8")), MAX_SOURCE_BYTES)
                report = self.check(source + "#eval 1\n")  # Size is checked before the scan.
                self.assertEqual((report.status, report.reason, report.messages), ("rejected", "source_too_large", ()))
        self.assertEqual(len(self.calls()), 1)

    def test_unpaired_surrogates_are_rejected(self):
        report = self.check(fake("ok", "-- \ud800\n" + THEOREM_T))
        self.assertEqual((report.status, report.reason), ("rejected", "unsafe_source:U+D800"))
        self.assertEqual(self.calls(), [])


class AuditTests(FakeCompilerCase):
    def test_ok_is_proved(self):
        report = self.check(fake("ok"))
        self.assertEqual((report.status, report.proved, report.reason), ("ok", True, ""))
        self.assertEqual(report.theorem("t").axioms, ("propext",))
        self.assertEqual(report.theorems, (TheoremAudit(name="t", axioms=("propext",), proved=True),))
        self.assertEqual(report.toolchain, "custom command")
        self.assertIsInstance(report.seconds, float)
        self.assertEqual(report.messages, ())  # The audit message is never reported.
        self.assertTrue(self.check(fake("noaxioms")).proved)

    def test_error_reports_position(self):
        for imports in ("import Mathlib\n", "import Std\n", "-- no imports\n"):  # The last two get an import line.
            with self.subTest(imports=imports):
                report = self.check(fake("error", imports=imports))
                self.assertEqual((report.status, report.proved, report.reason), ("error", False, "compile_error"))
                first = report.messages[0]
                self.assertEqual(first.severity, "error")
                self.assertEqual((first.line, first.column, first.end_line, first.end_column), (4, 31, 4, 42))
                self.assertEqual(first.text, "unsolved goals\n⊢ False")
                self.assertEqual(report.theorem("t").axioms, ("propext", "sorryAx"))
                self.assertFalse(report.theorem("t").proved)

    def test_sorry_is_not_proved(self):
        report = self.check(fake("sorry"))
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "sorry"))
        self.assertEqual([(message.severity, message.line) for message in report.messages], [("warning", 4)])
        report = self.check(fake("sorry_elsewhere"))  # Every theorem is clean; the warning alone decides.
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "sorry"))
        self.assertTrue(all(theorem.proved for theorem in report.theorems))

    def test_native_decide_is_not_proved(self):
        report = self.check(fake("native"))
        self.assertFalse(report.proved)
        self.assertTrue(report.reason.startswith("nonstandard_axiom:"))
        self.assertEqual(report.reason, "nonstandard_axiom:t._native.native_decide.ax_1_1")

    def test_an_axiom_of_the_file_makes_it_unproved(self):
        """An axiom that only a def or an example uses leaves every theorem clean, but the file is not proved."""
        report = self.check(fake("file_axiom"))
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "nonstandard_axiom:cheat"))
        self.assertEqual(report.theorems, (TheoremAudit(name="t", axioms=("propext",), proved=True),))
        body = "axiom cheat : (1 : ℕ) = 2\ndef bad : (1 : ℕ) = 2 := cheat\n\n" + THEOREM_T
        report = self.check(fake("ok", body))  # The fake lists the axiom lines of the file.
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "nonstandard_axiom:cheat"))
        report = self.check(fake("ok", "private axiom cheat : False\n" + THEOREM_T))
        self.assertEqual(report.reason, "nonstandard_axiom:_private.<source>.0.cheat")  # Redacted like the others

    def test_kernel_rejected_theorem_is_not_proved(self):
        report = self.check(fake("kernel"))
        self.assertEqual((report.status, report.proved, report.reason), ("error", False, "compile_error"))
        self.assertIsNone(report.theorem("t"))
        self.assertEqual(report.messages[0].line, 4)

    def test_per_theorem_audit(self):
        report = self.check(fake("mixed", THREE))
        self.assertEqual([theorem.name for theorem in report.theorems], ["a", "b", "c"])
        self.assertEqual([theorem.proved for theorem in report.theorems], [True, False, True])
        self.assertIs(report.proved, False)
        self.assertEqual(report.messages[0].line, 6)  # The error is at the second theorem.

    def test_no_theorem_is_not_proved(self):
        for body in ("def f := 1\n", "example : (2 : ℕ) + 2 = 4 := by norm_num\n"):
            with self.subTest(body=body):
                report = self.check("import Mathlib\n\n" + body)
                self.assertEqual((report.status, report.proved, report.reason, report.theorems),
                                 ("ok", False, "no_theorem", ()))

    def test_missing_or_truncated_audit_is_not_proved(self):
        for case in ("silent", "truncated"):
            with self.subTest(case=case):
                report = self.check(fake(case))
                self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "axiom_audit_failed"))
                self.assertEqual(report.theorems, ())

    def test_forged_audit_is_ignored(self):
        report = self.check(fake("forged"))
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "axiom_audit_failed"))
        self.assertEqual(len(report.messages), 1)  # The forged message is the source's own: it is reported as is.
        self.assertEqual(report.messages[0].line, 4)

    def test_inconsistent_audits_are_not_proved(self):
        """Another nonce on the footer's line, the right nonce before the footer, and a duplicated, miscounted,
        malformed or unprefixed audit."""
        for case in ("wrong_nonce", "early", "duplicate", "miscount", "malformed", "unprefixed", "axiom_twice"):
            with self.subTest(case=case):
                report = self.check(fake(case))
                self.assertEqual((report.proved, report.reason), (False, "axiom_audit_failed"))
                self.assertEqual(report.theorems, ())
                nonce = fake_lean.NONCE.search(self.compiled(self.calls()[-1]).decode("utf-8")).group(1)
                for message in report.messages:
                    self.assertNotIn(nonce, message.text)  # The call's nonce never shows.

    def test_internal_theorems_are_audited_but_not_listed(self):
        report = self.check(fake("internal"))
        self.assertTrue(report.proved)
        self.assertEqual([theorem.name for theorem in report.theorems], ["t"])
        report = self.check(fake("hidden"))  # An internal theorem that depends on another axiom.
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "nonstandard_axiom:cheat"))
        self.assertEqual(report.theorems, (TheoremAudit(name="t", axioms=("propext",), proved=True),))

    def test_private_axioms_are_named_without_the_file(self):
        report = self.check(fake("private_axiom"))
        self.assertEqual((report.status, report.proved, report.reason),
                         ("ok", False, "nonstandard_axiom:_private.<source>.0.cheat"))
        self.assertEqual(report.theorem("t").axioms, ("_private.<source>.0.cheat",))

    def test_nonzero_exit_is_an_error(self):
        report = self.check(fake("exit"))
        self.assertEqual((report.status, report.proved, report.reason), ("error", False, "compile_error"))
        self.assertEqual(report.messages[0].text, "The compiler exited with status 3.")
        self.assertTrue(report.theorem("t").proved)  # The audit is still read; the file is not proved.


class OutputTests(FakeCompilerCase):
    def test_garbage_output_is_an_error(self):
        report = self.check(fake("garbage"))
        self.assertEqual((report.status, report.proved, report.reason), ("error", False, "compile_error"))
        first = report.messages[0]
        self.assertEqual((first.severity, first.line, first.column, first.end_line), ("error", 1, 0, None))
        self.assertIn("this is not JSON", first.text)
        self.assertIn('{"truncated": ', first.text)
        self.assertIn("INTERNAL PANIC: out of memory", first.text)

    def test_end_position_may_be_null_or_missing(self):
        report = self.check(fake("endpos"))
        self.assertEqual([(message.severity, message.line, message.end_line, message.end_column)
                          for message in report.messages], [("error", 4, None, None), ("warning", 4, None, None)])
        self.assertTrue(report.theorem("t").proved)

    def test_messages_are_bounded_and_redacted(self):
        report = self.check(fake("flood"))
        self.assertEqual(len(report.messages), MAX_MESSAGES)
        ranks = [("error", "warning", "information").index(message.severity) for message in report.messages]
        self.assertEqual(ranks, sorted(ranks))  # Errors first: the 100 errors fill the report.
        self.assertEqual({message.severity for message in report.messages}, {"error"})
        workspace = str(self.workspace.resolve())
        source = self.calls()[0]["path"]
        for message in report.messages:
            self.assertLessEqual(len(message.text), MAX_MESSAGE_CHARS + 5)
            self.assertNotIn(workspace, message.text)
            self.assertNotIn(workspace.lower(), message.text.lower())
            self.assertNotIn(Path(source).name, message.text)
        long = report.messages[0]
        self.assertTrue(long.text.startswith("<workspace> and <source> xxx"), long.text[:80])
        self.assertTrue(long.text.endswith(" […]"))
        self.assertEqual(len(long.text), MAX_MESSAGE_CHARS + len(" […]"))

    def test_output_is_capped(self):
        started = time.monotonic()
        report = self.check(fake("overflow"), timeout=60.0)
        self.assertLess(time.monotonic() - started, 30.0)  # Stopped at the cap, long before its 60 seconds of sleep.
        self.assertEqual((report.status, report.proved, report.reason), ("error", False, "compile_error"))
        self.assertIn("8 MiB", report.messages[0].text)
        self.assertTrue(wait_gone(self.calls()[0]["pid"]))
        self.assertEqual(self.leftovers(), [])

    def test_source_is_written_as_utf8_without_bom(self):
        source = "-- fake: ok\nimport Mathlib\n\ntheorem t : (1 / 2 : ℚ) + 1 / 2 = 1 := by norm_num\n"
        self.assertTrue(self.check(source).proved)
        data = self.compiled(self.calls()[0])
        self.assertNotEqual(data[:3], BOM)
        self.assertTrue(data.startswith(source.encode("utf-8")))
        self.assertNotIn(b"\r", data)

    def test_a_leading_byte_order_mark_is_dropped(self):
        """Lean does not take a byte order mark, and with one the Mathlib import was not seen either."""
        report = self.check("\ufeff" + fake("error"))
        self.assertEqual((report.messages[0].line, report.messages[0].column), (4, 31))
        data = self.compiled(self.calls()[0])
        self.assertTrue(data.startswith(fake("error").encode("utf-8")), data[:40])  # No footer import line either
        self.assertNotIn(BOM, data)
        self.assertTrue(self.check("\ufeff" + fake("ok", imports="import Std\n")).proved)
        self.assertEqual(self.compiled(self.calls()[1]).partition(b"\n")[0], runner.FOOTER_IMPORT.encode("utf-8"))

    def test_line_ends_and_the_footer_import(self):
        report = self.check(fake("error", imports="import Std\n").replace("\n", "\r\n"))
        self.assertEqual((report.messages[0].line, report.messages[0].column), (4, 31))
        data = self.compiled(self.calls()[0])
        self.assertNotIn(b"\r", data)
        first, _, rest = data.partition(b"\n")
        self.assertEqual(first, runner.FOOTER_IMPORT.encode("utf-8"))  # Before the source, on a line of its own,
        self.assertTrue(rest.startswith(fake("error", imports="import Std\n").encode("utf-8")))
        self.assertTrue(self.check(fake("ok").rstrip("\n")).proved)  # A source without a final line end.

    def test_positions_in_the_footer_move_to_the_end_of_the_source(self):
        layout = runner._prepare("import Mathlib\n\ntheorem t : True := trivial", "0" * 16)[1]
        self.assertEqual((layout.offset, layout.end), (0, (3, 27)))
        self.assertEqual(layout.place(layout.footer_line, 0), (3, 27))
        self.assertEqual(layout.place(layout.footer_line + 5, 9), (3, 27))
        self.assertEqual(layout.place(4, 0), (3, 27))  # The blank line between the source and the footer
        self.assertEqual(layout.place(3, 8), (3, 8))
        layout = runner._prepare("theorem t : True := trivial\n", "0" * 16)[1]
        self.assertEqual((layout.offset, layout.end), (1, (2, 0)))
        self.assertEqual(layout.place(1, 0), (1, 0))  # The footer's import line
        self.assertEqual(layout.place(2, 8), (1, 8))

    def test_temporary_file_is_unique_and_removed(self):
        reports = []
        threads = [threading.Thread(target=lambda: reports.append(self.check(fake("slow")))) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual([report.proved for report in reports], [True, True])
        paths = [Path(call["path"]) for call in self.calls()]
        self.assertEqual(len(set(paths)), 2)
        for path in paths:
            self.assertEqual(path.parent, (self.workspace / runner.CHECK_DIRECTORY).absolute())
            self.assertFalse(path.exists())
        self.assertEqual(self.leftovers(), [])
        self.assertEqual({Path(call["cwd"]).resolve() for call in self.calls()}, {self.workspace.resolve()})

    def test_relative_workspace(self):
        try:
            relative = Path(os.path.relpath(self.workspace))
        except ValueError:
            self.skipTest("the workspace is on another drive")
        self.assertTrue(self.check(fake("ok"), workspace=relative).proved)  # The file's path stays right in the
        self.assertTrue(self.check(fake("ok"), workspace=str(self.workspace)).proved)  # compiler's directory.
        self.assertEqual(self.leftovers(), [])


class StaleSourceTests(FakeCompilerCase):
    """A process killed during a compile leaves its source in .mathforge-check; a later compile removes it once it is
    more than a day old, and touches nothing else."""

    def setUp(self):
        super().setUp()
        self.folder = self.workspace / runner.CHECK_DIRECTORY
        self.folder.mkdir()

    def place(self, name, age, directory=False):
        """A file (or a directory) in the folder whose modification time is age seconds ago."""
        path = self.folder / name
        if directory:
            path.mkdir()
            inner = path / "mf_inner.lean"
            inner.write_text("theorem left : True := trivial\n", encoding="utf-8")
            os.utime(inner, (time.time() - age, time.time() - age))
        else:
            path.write_text("theorem left : True := trivial\n", encoding="utf-8")
        os.utime(path, (time.time() - age, time.time() - age))
        return path

    def test_a_day_is_the_limit(self):
        self.assertEqual(runner.STALE_SECONDS, 86_400)

    def test_an_old_source_is_removed(self):
        old = self.place("mf_k1lled00.lean", runner.STALE_SECONDS + 60)
        self.assertTrue(self.check(fake("ok")).proved)
        self.assertFalse(old.exists())
        self.assertEqual(self.leftovers(), [])

    def test_a_fresh_source_stays(self):
        fresh = self.place("mf_running.lean", runner.STALE_SECONDS - 3600)  # Another compile may be using it.
        self.assertTrue(self.check(fake("ok")).proved)
        self.assertTrue(fresh.exists())
        self.assertEqual(self.leftovers(), [fresh])

    def test_files_with_other_names_stay(self):
        others = [self.place(name, 3 * runner.STALE_SECONDS)
                  for name in ("notes.lean", "mf_old.txt", "old_mf_x.lean", "mf_old.lean.orig", "mf_old.olean")]
        self.assertTrue(self.check(fake("ok")).proved)
        self.assertEqual([path.exists() for path in others], [True] * len(others))

    def test_an_old_directory_named_like_a_source_stays(self):
        directory = self.place("mf_folder.lean", 3 * runner.STALE_SECONDS, directory=True)
        report = self.check(fake("ok"))
        self.assertTrue(report.proved, report)
        self.assertTrue(directory.is_dir())
        self.assertTrue((directory / "mf_inner.lean").is_file())  # The folder is not searched below its top.

    def test_errors_while_cleaning_are_ignored(self):
        locked = self.place("mf_locked.lean", runner.STALE_SECONDS + 60)
        old = self.place("mf_k1lled00.lean", runner.STALE_SECONDS + 60)
        unlink = os.unlink

        def refuse(path, *arguments, **options):
            if os.path.basename(os.fspath(path)) == locked.name:
                raise PermissionError(errno.EACCES, "Access is denied", os.fspath(path))
            return unlink(path, *arguments, **options)

        with patch.object(runner.os, "unlink", refuse):
            self.assertTrue(self.check(fake("ok")).proved)
        self.assertTrue(locked.exists())
        self.assertFalse(old.exists())  # One file that cannot be removed does not keep the others.
        with patch.object(runner.os, "scandir", side_effect=OSError(errno.EACCES, "Access is denied")):
            self.assertTrue(self.check(fake("ok")).proved)
        self.assertEqual(len(self.calls()), 2)


class ProcessTests(FakeCompilerCase):
    def test_no_toolchain_is_unavailable(self):
        report = check_lean(fake("ok"), workspace=self.workspace)
        self.assertEqual(report, LeanReport(status="unavailable", proved=False, reason="no_toolchain", messages=(),
                                            theorems=(), seconds=None, toolchain=""))
        self.assertIsNone(find_toolchain(self.workspace))
        self.assertIsNone(find_toolchain(self.root / "missing"))

    def test_missing_compiler_is_unavailable(self):
        report = self.check(fake("ok"), command=[str(self.root / "no-such-compiler.exe")])
        self.assertEqual((report.status, report.proved, report.reason), ("unavailable", False, "no_toolchain"))
        self.assertIn("could not be started", report.messages[0].text)
        self.assertEqual(self.leftovers(), [])

    def test_timeout_kills_compiler(self):
        for case in ("hang", "tree"):  # tree: the compiler started a process of its own.
            with self.subTest(case=case):
                started = time.monotonic()
                report = self.check(fake(case), timeout=1.0)
                self.assertLess(time.monotonic() - started, 10.0)
                self.assertEqual((report.status, report.proved, report.reason, report.theorems),
                                 ("timeout", False, "timeout", ()))
                self.assertGreaterEqual(report.seconds, 1.0)
                self.assertIn("did not finish within 1 seconds", report.messages[0].text)
                for call in self.calls():
                    for key in ("pid", "grandchild"):
                        if key in call:
                            self.assertTrue(wait_gone(call[key]), (case, key))
                self.assertEqual(self.leftovers(), [])
        self.assertIn("grandchild", self.calls()[-1])


    def test_an_interrupt_stops_the_compiler(self):
        """A KeyboardInterrupt while waiting for the compiler stops its process tree before it propagates."""
        started = []
        wait = subprocess.Popen.wait

        def interrupted(process, timeout=None):
            if started:
                return wait(process, timeout)
            started.append(process.pid)  # The first wait is the one for the compiler: interrupt it once the
            deadline = time.monotonic() + 30.0  # compiler has read its file and started a process of its own.
            while not any("grandchild" in call for call in self.calls()) and time.monotonic() < deadline:
                time.sleep(0.05)
            raise KeyboardInterrupt

        with patch.object(subprocess.Popen, "wait", interrupted), self.assertRaises(KeyboardInterrupt):
            self.check(fake("tree"), timeout=60.0)
        self.assertEqual(len(started), 1)
        self.assertEqual(self.calls()[0]["pid"], started[0])
        self.assertTrue(wait_gone(started[0]))
        self.assertTrue(wait_gone(self.calls()[1]["grandchild"]))
        self.assertEqual(self.leftovers(), [])

    def test_a_long_timeout_does_not_wrap_around(self):
        """Windows waits at most 2**32 - 1 milliseconds at once; a longer wait used to wrap to a short one."""
        report = self.check(fake("slow"), timeout=4_294_968.0)  # 4294968000 ms is 704 ms after the wrap.
        self.assertEqual((report.status, report.proved, report.reason), ("ok", True, ""))

    def test_no_home_directory_is_unavailable(self):
        """Without a home directory default_workspace() raises RuntimeError; the runner reports no toolchain."""
        with patch.object(runner, "default_workspace", side_effect=RuntimeError("Could not determine home directory.")):
            self.assertIsNone(find_toolchain())
            for options in ({}, {"command": COMMAND}):
                with self.subTest(options=options):
                    report = check_lean(fake("ok"), **options)
                    self.assertEqual((report.status, report.proved, report.reason), ("unavailable", False,
                                                                                     "no_toolchain"))
            self.assertIn("home directory", report.messages[0].text)
            self.assertEqual(report.toolchain, "custom command")
        self.assertEqual(self.calls(), [])

    def test_a_source_that_cannot_be_written_is_unavailable(self):
        fdopen = os.fdopen

        class Full:
            """A file on a full disk."""

            def __init__(self, handle, mode):
                self.stream = fdopen(handle, mode)

            def __enter__(self):
                return self

            def __exit__(self, *details):
                self.stream.close()

            def write(self, data):
                raise OSError(errno.ENOSPC, "No space left on device")

        with patch.object(runner.os, "fdopen", Full):
            report = self.check(fake("ok"))
        self.assertEqual((report.status, report.proved, report.reason), ("unavailable", False, "no_toolchain"))
        self.assertEqual(report.messages[0].text, "The source could not be written to the workspace: "
                                                  "No space left on device")
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.leftovers(), [])


class ToolchainTests(FakeCompilerCase):
    """find_toolchain and check_lean's own compile path, with a fake lake whose lean is the fake compiler."""

    def setUp(self):
        super().setUp()
        runner._TOOLCHAINS.clear()
        self.addCleanup(runner._TOOLCHAINS.clear)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.lake_log = self.bin / "lake.log"
        script = self.bin / "fake_lake.py"
        script.write_text(
            "import os, sys\nfrom pathlib import Path\nhere = Path(__file__).parent\n"
            "with open(here / 'lake.log', 'a') as log:\n"
            "    log.write(os.getcwd() + ' ' + ' '.join(sys.argv[1:]) + '\\n')\n"
            "mode = (here / 'mode').read_text().strip() if (here / 'mode').exists() else 'ok'\n"
            "if mode == 'fail':\n    sys.exit(1)\n"
            "if mode == 'hang':\n    (here / 'lake.pid').write_text(str(os.getpid()))\n"
            "    import time\n    time.sleep(60)\n"
            "print('ELAN_TOOLCHAIN=leanprover/lean4:v4.36.0')\n"
            "if mode != 'nolean':\n"
            "    print('LEAN=' + str(here / ('lean.cmd' if os.name == 'nt' else 'lean')))\n"
            "print('LEAN_PATH=' + str(here / 'lib'))\nprint('LEAN_SYSROOT=' + str(here / 'sysroot'))\n"
            "print('LEAN_SRC_PATH=ignored')\n", encoding="utf-8")
        self.wrap("lake", script)
        self.wrap("lean", FAKE)
        environment = patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ.get("PATH", "")})
        environment.start()
        self.addCleanup(environment.stop)
        self.lean_workspace = install_workspace(self.root / "lean")
        (self.lean_workspace / ".lake" / "packages" / "mathlib").mkdir(parents=True)

    def wrap(self, name, script):
        if os.name == "nt":
            wrapper = self.bin / f"{name}.cmd"
            wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        else:
            wrapper = self.bin / name
            wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
            wrapper.chmod(0o755)

    def lake_calls(self):
        return self.lake_log.read_text().splitlines() if self.lake_log.exists() else []

    def test_toolchain_from_lake_env(self):
        toolchain = find_toolchain(self.lean_workspace)
        self.assertIsInstance(toolchain, Toolchain)
        lean = self.bin / ("lean.cmd" if os.name == "nt" else "lean")
        self.assertEqual(toolchain.workspace, self.lean_workspace.resolve())
        self.assertEqual(toolchain.command, (str(lean), "--json", "-DautoImplicit=false", "-DmaxSynthPendingDepth=3",
                                             "-DmaxErrors=0"))
        self.assertEqual(toolchain.environment, (("LEAN_PATH", str(self.bin / "lib")),
                                                 ("LEAN_SYSROOT", str(self.bin / "sysroot"))))
        self.assertEqual(toolchain.description, "Lean 4.36.0, Mathlib v4.36.0")
        self.assertIs(find_toolchain(str(self.lean_workspace)), toolchain)  # Kept: lake env ran once.
        self.assertEqual(len(self.lake_calls()), 1)
        self.assertTrue(self.lake_calls()[0].endswith(" env"))
        self.assertEqual(Path(self.lake_calls()[0][:-len(" env")]).resolve(), self.lean_workspace.resolve())

    def test_check_lean_compiles_with_the_toolchain(self):
        report = check_lean(fake("ok"), workspace=self.lean_workspace, memory_mb=1024)
        self.assertTrue(report.proved, report)
        self.assertEqual(report.toolchain, "Lean 4.36.0, Mathlib v4.36.0")
        call = self.calls()[0]
        self.assertEqual(call["argv"][:-1], ["--json", "-DautoImplicit=false", "-DmaxSynthPendingDepth=3",
                                             "-DmaxErrors=0", "--memory=1024"])
        self.assertEqual(call["lean_path"], str(self.bin / "lib"))
        self.assertEqual(Path(call["cwd"]).resolve(), self.lean_workspace.resolve())
        self.assertEqual(Path(call["path"]).parent, self.lean_workspace.resolve() / runner.CHECK_DIRECTORY)
        report = check_lean(fake("error"), workspace=self.lean_workspace)
        self.assertEqual(report.messages[0].line, 4)
        self.assertEqual(self.calls()[1]["argv"][4], "--memory=8192")
        self.assertEqual(len(self.lake_calls()), 1)

    def test_lean_reports_every_error(self):
        """Lean exits at its 101st error, before the audit footer runs, unless maxErrors is 0 (no limit)."""
        self.assertIn("-DmaxErrors=0", runner.COMPILER_FLAGS)
        report = check_lean(fake("ok"), workspace=self.lean_workspace)
        self.assertTrue(report.proved, report)
        argv = self.calls()[0]["argv"]
        self.assertIn("-DmaxErrors=0", argv)
        self.assertLess(argv.index("-DmaxErrors=0"), len(argv) - 1)  # A flag, before the source file

    def test_concurrent_first_calls_run_lake_once(self):
        found = []
        threads = [threading.Thread(target=lambda: found.append(find_toolchain(self.lean_workspace)))
                   for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len({id(toolchain) for toolchain in found}), 1)
        self.assertIsNotNone(found[0])
        self.assertEqual(len(self.lake_calls()), 1)

    def test_a_failing_lake_gives_none_and_is_not_kept(self):
        (self.bin / "mode").write_text("fail")
        self.assertIsNone(find_toolchain(self.lean_workspace))
        (self.bin / "mode").write_text("nolean")
        self.assertIsNone(find_toolchain(self.lean_workspace))
        report = check_lean(fake("ok"), workspace=self.lean_workspace)
        self.assertEqual((report.status, report.reason), ("unavailable", "no_toolchain"))
        (self.bin / "mode").write_text("ok")
        self.assertIsNotNone(find_toolchain(self.lean_workspace))
        self.assertEqual(len(self.lake_calls()), 4)

    def test_a_hanging_lake_is_stopped(self):
        """lake env has a time limit; the wrapper (lake.cmd on Windows) must not keep the call waiting for its child."""
        (self.bin / "mode").write_text("hang")
        started = time.monotonic()
        with patch.object(runner, "_LAKE_TIMEOUT", 2.0):
            self.assertIsNone(find_toolchain(self.lean_workspace))
        self.assertLess(time.monotonic() - started, 20.0)  # The fake lake sleeps for 60 seconds.
        self.assertTrue(wait_gone(int((self.bin / "lake.pid").read_text())))
        (self.bin / "mode").write_text("ok")
        self.assertIsNotNone(find_toolchain(self.lean_workspace))  # A time-out is not kept.

    def test_the_workspace_and_lake_must_exist(self):
        (self.lean_workspace / ".lake" / "packages" / "mathlib").rmdir()
        self.assertIsNone(find_toolchain(self.lean_workspace))
        (self.lean_workspace / ".lake" / "packages" / "mathlib").mkdir()
        (self.lean_workspace / "lakefile.toml").unlink()
        self.assertIsNone(find_toolchain(self.lean_workspace))
        self.assertEqual(self.lake_calls(), [])  # lake is not run for an incomplete workspace.
        install_workspace(self.lean_workspace)
        empty = self.root / "empty"
        empty.mkdir()
        nowhere = {"PATH": str(empty), "ELAN_HOME": str(empty), "USERPROFILE": str(empty), "HOME": str(empty)}
        with patch.dict(os.environ, nowhere):
            self.assertIsNone(find_toolchain(self.lean_workspace))
        self.assertEqual(self.lake_calls(), [])
        elan = self.root / "elan"
        (elan / "bin").mkdir(parents=True)
        for wrapper in self.bin.iterdir():
            if wrapper.name.startswith("lake"):
                (elan / "bin" / wrapper.name).write_bytes(wrapper.read_bytes())
                if os.name != "nt":
                    (elan / "bin" / wrapper.name).chmod(0o755)
        with patch.dict(os.environ, dict(nowhere, ELAN_HOME=str(elan))):  # lake from $ELAN_HOME/bin
            self.assertIsNotNone(find_toolchain(self.lean_workspace))


if __name__ == "__main__":
    unittest.main()
