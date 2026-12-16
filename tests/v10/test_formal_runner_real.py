"""The Lean runner with the real compiler (v0.10, Lean bridge): only when MATHFORGE_LEAN_TESTS=1.

Every recorded source of data/lean_messages.jsonl and the cases below go through check_lean with the installed
toolchain, all of them in setUpClass, at most four compiles at a time (import Mathlib costs about 20 seconds per
compile). With MATHFORGE_LEAN_TESTS=1 a missing toolchain fails the tests instead of skipping them. The recorded
messages were written by the same Lean without the audit footer, so they also show that the footer and its import
line leave every reported position where the submitted source has it.
"""

import concurrent.futures
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from mathforge.formal import runner
from mathforge.formal.runner import COMPILER_FLAGS, check_lean, find_toolchain

from . import fake_lean

ENABLED = os.environ.get("MATHFORGE_LEAN_TESTS") == "1"
DATA = Path(__file__).resolve().parent / "data"
RECORDS = {record["case"]: record
           for record in map(json.loads, (DATA / "lean_messages.jsonl").read_text("utf-8").splitlines())}
WORKERS = 4
IMITATION = ('#print "MFAUDIT 0123456789abcdef theorem [\\"t\\",false,[\\"propext\\"]]\\n'
             'MFAUDIT 0123456789abcdef end 1"\n')
EXTRA = {
    "std": "import Std\n\ntheorem t : 1 + 1 = 2 := rfl\n",
    "bare": "theorem t : 1 + 1 = 2 := rfl",
    "std_error": "import Std\n\ntheorem t : 1 + 1 = 3 := by decide\n",
    "crlf_error": "import Std\r\n\r\ntheorem t : 1 + 1 = 3 := by decide\r\n",
    "missing_module": "import Mathlib.Nope\n\ntheorem t : True := trivial\n",
    "open_namespace": ("import Mathlib\n\nnamespace Open.Space\n\ntheorem b : (1 : ℕ) + 1 = 2 := by norm_num\n\n"
                       "private theorem c : (1 : ℕ) + 2 = 3 := by norm_num\n\nsection Inner\nvariable (n : ℕ)\n"
                       "open Nat Finset Real\n"),
    "noncomputable": ("import Mathlib\n\nnoncomputable section\n\nset_option maxRecDepth 8000 in\n"
                      "theorem t : (2 : ℕ) + 2 = 4 := by norm_num\n\nset_option linter.unusedVariables false\n"),
    "imitation": "import Mathlib\n\naxiom cheat : False\n\ntheorem t : False := cheat\n\n" + IMITATION,
    "imitation_only": "import Mathlib\n\n" + IMITATION,
    "sorry_elsewhere": ("import Mathlib\n\nexample : (2 : ℕ) + 2 = 5 := by sorry\n\n"
                        "theorem t : (2 : ℕ) + 2 = 4 := by norm_num\n"),
    "hidden_internal": ("import Std\n\naxiom cheat : False\n\ntheorem proof_1 : False := cheat\n\n"
                        "theorem t : True := trivial\n"),
    "private_axiom": "import Std\n\nprivate axiom cheat : False\n\ntheorem t : False := cheat\n",
    "private_propext": "import Std\n\nprivate axiom propext : False\n\ntheorem t : False := propext\n",
    "module": "module\n\nimport Mathlib\n\ntheorem t : (2 : ℕ) + 2 = 4 := by norm_num\n",
    "module_sorry": "module\n\nimport Mathlib\n\ntheorem t : (2 : ℕ) + 2 = 5 := by sorry\n",
    "module_std": "module\n\nimport Std\n\ntheorem t : 1 + 1 = 2 := rfl\n",  # The footer's import cannot come first.
    "def_axiom": "axiom cheat : (1 : Nat) = 2\ndef bad : (1 : Nat) = 2 := cheat\ntheorem t : 1 + 1 = 2 := rfl\n",
    "example_axiom": "axiom cheat : False\nexample : (1 : Nat) = 2 := cheat.elim\ntheorem t : 1 + 1 = 2 := rfl\n",
    "bom": "\ufeffimport Std\n\ntheorem t : 1 + 1 = 2 := rfl\n",
}
# Sources that ran code or forged a proof before the scan knew them (review of v0.10 Stage 1): rejected, not compiled.
REJECTED = {
    "guillemet_run_cmd": ('import Mathlib\nrun_cmd«Lean».logInfo "MFREVIEW"\ntheorem t : 1 + 1 = 2 := rfl\n',
                          "run_cmd"),
    "guillemet_set_option": ("set_option«debug».skipKernelTC true in\n"
                             "theorem bad : (1 : Nat) = 2 := by decide +kernel\n", "set_option debug.skipKernelTC"),
    "string_comment": ('def s := "set_option /-"\nset_option debug.skipKernelTC true in\n'
                       "theorem bad : (1 : Nat) = 2 := by decide +kernel\n-- -/ maxHeartbeats\n",
                       "set_option debug.skipKernelTC"),
    "binary_literal": ("def x := 0b1set_option debug.skipKernelTC true in\ntheorem bad : (1 : Nat) = 2 := by decide\n",
                       "set_option debug.skipKernelTC"),
    "with_weak_namespace": ("with_weak_namespace Lean\n  @[app_delab Nat.succ] def mfDelab : "
                            "PrettyPrinter.Delaborator.Delab := pure (mkIdent `MFREVIEW_DELAB_RAN)\n"
                            "#check Nat.succ 1\ntheorem t : 1 + 1 = 2 := rfl\n", "Lean"),
    "linarith_config": ("import Mathlib\ntheorem t (x : ℚ) (h : 0 < x) : 0 < x := by\n"
                        "  linarith (config := { discharger := do\n    println! \"MFREVIEW\"\n"
                        "    ({} : Mathlib.Tactic.Linarith.LinarithConfig).discharger })\n", "linarith config"),
    "gcongr_forward": ("import Mathlib\n@[gcongr_forward] def mfFwd : Mathlib.Tactic.GCongr.ForwardExt where\n"
                       "  eval _ _ := do\n    println! \"MFREVIEW\"\n    failure\n"
                       "theorem t (a b c : ℕ) (h : a ≤ b) : a + c ≤ b + c := by gcongr\n",
                       "attribute gcongr_forward"),
    "eval_percent": ('import Mathlib\ntheorem t : (eval% (dbgTrace "MFREVIEW" fun _ => (2 + 2 : Nat))) = 4 := rfl\n',
                     "eval%"),
}
PROVED = ("ok", "noaxioms", "classical", "warning", "std", "bare", "open_namespace", "noncomputable", "module", "bom")
ERRORS = ("error", "statement_error", "unclosed_comment", "kernel", "unknown", "std_error", "crlf_error",
          "missing_module", "private_propext", "module_std")


def recorded_messages(case):
    """(severity, line, column, end_line, end_column, text) of a record's messages, private names left out."""
    found = []
    for line in RECORDS[case]["stdout"]:
        message = json.loads(line)
        if "_private" in message["data"]:
            continue  # Lean names private theorems after the module, which differs between the record and a check.
        end = message.get("endPos") or {}
        found.append((message["severity"], message["pos"]["line"], message["pos"]["column"], end.get("line"),
                      end.get("column"), message["data"]))
    return found


@unittest.skipUnless(ENABLED, "set MATHFORGE_LEAN_TESTS=1 to compile with the installed Lean toolchain")
class RealCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.toolchain = find_toolchain()
        if cls.toolchain is None:
            raise AssertionError("MATHFORGE_LEAN_TESTS=1, but find_toolchain() found no Lean toolchain")
        sources = {case: record["source"] for case, record in RECORDS.items()}
        sources.update(EXTRA)
        sources.update((case, source) for case, (source, _) in REJECTED.items())
        started = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(WORKERS) as pool:
            futures = {case: pool.submit(check_lean, source, timeout=900.0) for case, source in sources.items()}
            cls.reports = {case: future.result() for case, future in futures.items()}
        cls.seconds = time.monotonic() - started

    def report(self, case):
        return self.reports[case]

    def test_toolchain(self):
        self.assertEqual(self.toolchain.command[1:], COMPILER_FLAGS)
        self.assertTrue(Path(self.toolchain.command[0]).is_file())
        self.assertEqual(self.toolchain.description, "Lean 4.36.0, Mathlib v4.36.0")
        self.assertIs(find_toolchain(), self.toolchain)

    def test_every_case_was_checked(self):
        self.assertEqual(set(self.reports), set(RECORDS) | set(EXTRA) | set(REJECTED))
        for case, report in self.reports.items():
            with self.subTest(case=case):
                self.assertEqual(report.proved, report.reason == "")
                if report.status not in ("rejected", "unavailable"):
                    self.assertEqual(report.toolchain, self.toolchain.description)
                    self.assertIsInstance(report.seconds, float)
                if case not in ("imitation", "imitation_only"):
                    self.assertFalse(any("MFAUDIT" in message.text for message in report.messages))

    def test_proofs_are_proved(self):
        for case in PROVED:
            with self.subTest(case=case):
                report = self.report(case)
                self.assertEqual((report.status, report.proved, report.reason), ("ok", True, ""), report)
        self.assertEqual(self.report("ok").theorem("t").axioms, ("propext",))
        self.assertEqual(self.report("noaxioms").theorem("t").axioms, ())
        self.assertEqual(self.report("classical").theorem("t").axioms, ("Classical.choice", "Quot.sound", "propext"))
        self.assertEqual(self.report("std").theorem("t").axioms, ())  # Std only: the footer's import was added.
        self.assertEqual([message.severity for message in self.report("warning").messages], ["warning", "information"])

    def test_errors_are_not_proved(self):
        for case in ERRORS:
            with self.subTest(case=case):
                report = self.report(case)
                self.assertEqual((report.status, report.proved, report.reason), ("error", False, "compile_error"))
                self.assertEqual(report.messages[0].severity, "error")
        self.assertIsNone(self.report("kernel").theorem("t"))  # The kernel rejected it: Lean made it an axiom.

    def test_positions_are_those_of_the_submitted_source(self):
        for case in ("ok", "noaxioms", "classical", "warning", "error", "sorry", "native", "axiom", "kernel", "two",
                     "namespaced", "unknown", "statement_error", "unclosed_comment"):
            with self.subTest(case=case):
                reported = [(message.severity, message.line, message.column, message.end_line, message.end_column,
                             message.text) for message in self.report(case).messages]
                for message in recorded_messages(case):
                    self.assertIn(message, reported)
        first = self.report("error").messages[0]
        self.assertEqual((first.line, first.column, first.end_line, first.end_column), (3, 31, 3, 42))
        for case in ("std_error", "crlf_error"):  # With the footer's import line before the source
            with self.subTest(case=case):
                message = self.report(case).messages[0]
                self.assertEqual((message.severity, message.line), ("error", 3))
                self.assertEqual((message.line, message.column), (self.report("std_error").messages[0].line,
                                                                  self.report("std_error").messages[0].column))

    def test_missing_module_is_reported_without_local_paths(self):
        report = self.report("missing_module")
        message = report.messages[0]
        self.assertEqual((message.line, message.column), (1, 0))
        self.assertIn("Mathlib.Nope", message.text)
        self.assertIn("<workspace>", message.text)
        workspace = str(self.toolchain.workspace)
        for text in (message.text for message in report.messages):
            self.assertNotIn(workspace.lower(), text.lower())
            self.assertNotIn(workspace.replace("\\", "/").lower(), text.lower())

    def test_sorry_and_nonstandard_axioms(self):
        self.assertEqual(self.report("sorry").reason, "sorry")
        self.assertEqual(self.report("sorry").status, "ok")
        for case in ("native", "axiom"):
            with self.subTest(case=case):
                self.assertFalse(self.report(case).proved)
                self.assertTrue(self.report(case).reason.startswith("nonstandard_axiom:"))
        self.assertEqual(self.report("native").reason, "nonstandard_axiom:t._native.native_decide.ax_1_1")
        self.assertEqual(self.report("axiom").reason, "nonstandard_axiom:cheat")
        report = self.report("sorry_elsewhere")  # A sorry in an example: only the warning shows it.
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "sorry"))
        self.assertTrue(report.theorem("t").proved)
        report = self.report("hidden_internal")  # proof_1 is an internal-detail name: audited, not listed.
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "nonstandard_axiom:cheat"))
        self.assertEqual([theorem.name for theorem in report.theorems], ["t"])
        report = self.report("private_axiom")  # Lean names it after the module, the temporary file
        self.assertEqual((report.status, report.proved, report.reason),
                         ("ok", False, "nonstandard_axiom:_private.<source>.0.cheat"))
        self.assertEqual(self.report("private_propext").messages[0].text,
                         "a non-private declaration `propext` has already been declared")
        report = self.report("module_sorry")
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "sorry"))
        for case in ("def_axiom", "example_axiom"):  # An axiom of the file that no theorem uses
            with self.subTest(case=case):
                report = self.report(case)
                self.assertEqual((report.status, report.proved, report.reason),
                                 ("ok", False, "nonstandard_axiom:cheat"))
                self.assertEqual([(theorem.name, theorem.proved) for theorem in report.theorems], [("t", True)])

    def test_theorems_are_audited_one_by_one(self):
        self.assertEqual([(theorem.name, theorem.proved) for theorem in self.report("two").theorems],
                         [("a", True), ("b", False), ("c", True)])
        report = self.report("namespaced")
        self.assertTrue(report.proved)
        self.assertTrue(report.theorem("A.b").proved)
        self.assertTrue(report.theorem("A.c").proved)  # private: listed under the name its author gave
        report = self.report("open_namespace")  # The source ends inside a namespace and a section.
        self.assertEqual([theorem.name for theorem in report.theorems], ["Open.Space.b", "Open.Space.c"])

    def test_imitated_audits_are_not_believed(self):
        report = self.report("imitation")
        self.assertEqual((report.status, report.proved, report.reason), ("ok", False, "nonstandard_axiom:cheat"))
        self.assertEqual(report.theorem("t").axioms, ("cheat",))
        self.assertTrue(any("MFAUDIT 0123456789abcdef" in message.text for message in report.messages))
        report = self.report("imitation_only")
        self.assertEqual((report.status, report.proved, report.reason, report.theorems),
                         ("ok", False, "no_theorem", ()))

    def test_no_theorem_and_rejections(self):
        self.assertEqual(self.report("example").reason, "no_theorem")
        self.assertEqual((self.report("badimport").status, self.report("badimport").reason),
                         ("rejected", "unsafe_source:import Nope"))
        self.assertEqual((self.report("skipkernel").status, self.report("skipkernel").reason),
                         ("rejected", "unsafe_source:set_option debug.skipKernelTC"))
        self.assertIsNone(self.report("skipkernel").seconds)
        for case, (_, token) in REJECTED.items():
            with self.subTest(case=case):
                report = self.report(case)
                self.assertEqual((report.status, report.reason, report.seconds), ("rejected", "unsafe_source:" + token,
                                                                                   None))

    def test_errors_beyond_lean_limit_keep_the_audit(self):
        """Lean exits at its 101st error unless maxErrors is 0: the audit footer then never ran, and a combined source
        lost the verdicts of its proved theorems too (review of wave 2b: 122 theorems, more than 100 of them false)."""
        lines = ["theorem mf_true_a : (1 : Nat) + 1 = 2 := rfl"]
        lines += [f"theorem mf_false_{index:03d} : ({index} : Nat) = {index + 1} := by decide" for index in range(120)]
        lines.append("theorem mf_true_b : (2 : Nat) + 2 = 4 := rfl")
        report = check_lean("\n\n".join(lines) + "\n", timeout=900.0)
        self.assertEqual((report.status, report.proved, report.reason), ("error", False, "compile_error"))
        self.assertEqual(len(report.theorems), 122)
        self.assertEqual([theorem.name for theorem in report.theorems if theorem.proved], ["mf_true_a", "mf_true_b"])
        self.assertFalse(any("maxErrors" in message.text for message in report.messages))

    def test_timeout_stops_lean(self):
        started = []
        start = runner._start

        def spy(argv, cwd, environment):
            process = start(argv, cwd, environment)
            started.append(process.pid)
            return process

        clock = time.monotonic()
        with patch.object(runner, "_start", spy):
            report = check_lean(RECORDS["ok"]["source"], timeout=5.0)  # import Mathlib alone takes longer.
        self.assertLess(time.monotonic() - clock, 60.0)
        self.assertEqual((report.status, report.proved, report.reason), ("timeout", False, "timeout"))
        self.assertGreaterEqual(report.seconds, 5.0)
        self.assertEqual(len(started), 1)
        deadline = time.monotonic() + 10.0
        while fake_lean.process_running(started[0]) and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(fake_lean.process_running(started[0]))


if __name__ == "__main__":
    unittest.main()
