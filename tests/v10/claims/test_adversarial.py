"""The adversarial claims of tests/v10/data/claims_adversarial.json through the public API, each answer verified.

The file holds claims written to catch a wrong engine: readings of precedence and of the language, exact arithmetic,
bounded quantifiers, integer and real questions, identities, undefined terms and open problems. Each claim has a
truth (true, false, or null where no verdict is right: the claim is undefined, or open) and a level, "decide":

- "wave1": claims over finite integer ranges and closed claims, which the engine decides by evaluation, exhaustion,
  counterexample or witness. A verdict must equal the truth, and mf.verify must accept the Result; a claim of truth
  null must fail (an undefined term is invalid input). Neither NO_CONCLUSION nor an exceeded budget passes.
- "wave2": claims over N, Z, Q and R and ranges too long to scan, which the engine decides by polynomial_identity,
  real_cells, integer_cells, or a counterexample or witness that one of them or the search finds. The same rules: a
  claim with a truth gets that verdict, verified; NO_CONCLUSION, a failure or an exceeded budget there fails. A
  claim of truth null gets no verdict: NO_CONCLUSION or invalid input.
- "never": no version need decide it (an open problem, or a claim beyond every method). NO_CONCLUSION passes, and so
  does any failure; a verdict must still equal the truth and verify.

WAVE says which levels this version must decide: those of "wave1" and "wave2". A verdict that contradicts the truth
fails at every level, which is the point of the file, and so does a verdict on a claim of truth null. The scans of
the file give bounded_search a limit and the expected counts of points and of holding points, and the Result must
verify.

The file is the orchestrator's fixture: an entry that fails is reported, never edited or skipped here.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import mathforge as mf
from mathforge.contracts import ExecutionStatus, Outcome

DATA = Path(__file__).resolve().parents[1] / "data" / "claims_adversarial.json"
WAVE = 2  # Claims of "wave1" and "wave2" are decided by this version; "never" may answer NO_CONCLUSION.
LEVELS = {"wave1": 1, "wave2": 2, "never": None}
VERDICTS = {True: "proved", False: "refuted"}


def load() -> dict | None:
    if not DATA.exists():
        return None
    return json.loads(DATA.read_text(encoding="utf-8"))


def required(decide: str) -> bool:
    """Whether this version must decide a claim of that level."""
    level = LEVELS[decide]
    return level is not None and level <= WAVE


class AdversarialClaimsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.data = load()
        if cls.data is None:
            raise unittest.SkipTest(f"{DATA} is missing: the adversarial claims are not in this tree")

    def test_the_file(self):
        self.assertEqual((self.data["format"], self.data["version"]), ("mathforge-claims-adversarial", 1))
        ids = [entry["id"] for entry in self.data["claims"] + self.data["scans"]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(entry["decide"] in LEVELS for entry in self.data["claims"] + self.data["scans"]))
        self.assertTrue(all(entry["truth"] in (True, False, None) for entry in self.data["claims"]))

    def test_claims(self):
        for entry in self.data["claims"]:
            with self.subTest(entry["id"], text=entry["text"]):
                self.check(entry)

    def check(self, entry: dict) -> None:
        claim = mf.parse_claim(entry["text"])
        result = mf.operations.check_claim(claim)
        truth, must_decide = entry["truth"], required(entry["decide"])
        if result.outcome is Outcome.VALUE:
            self.assertIsNotNone(truth, f"a verdict on a claim without one: {result.value.status}")
            self.assertEqual(result.value.status, VERDICTS[truth], entry["why"])
            self.assertEqual(result.value.claim, claim)
            report = mf.verify(result)
            self.assertTrue(report.verified, [(check.claim, check.status) for check in report.checks])
            # The verdict and its evidence survive the JSON text, and the loaded Result verifies on its own.
            decoded = mf.loads(mf.dumps(result))
            self.assertEqual(decoded, result)
            self.assertTrue(mf.verify(decoded).verified)
            return
        if result.outcome is Outcome.NO_CONCLUSION:
            self.assertFalse(must_decide and truth is not None, "NO_CONCLUSION on a claim this version decides")
            self.assertEqual(result.deferred.kind, "claim")
            return
        # A failure: right only for a claim without a truth, or one this version need not decide.
        self.assertIsNotNone(result.error)
        if must_decide:
            self.assertIsNone(truth, f"a failure on a claim this version decides: {result.error}")
            self.assertIs(result.execution_status, ExecutionStatus.INVALID_INPUT, result.error)

    def test_scans(self):
        for entry in self.data["scans"]:
            with self.subTest(entry["id"], text=entry["text"]):
                result = mf.operations.bounded_search(mf.parse_claim(entry["text"]), entry["limit"])
                if not required(entry["decide"]) and result.outcome is not Outcome.VALUE:
                    continue
                self.assertIsNone(result.error)
                scan = result.value
                self.assertEqual((scan.points, scan.holding), (entry["points"], entry["holding"]), entry["why"])
                self.assertEqual(scan.failing, entry["points"] - entry["holding"])
                self.assertEqual(len(scan.first_holding), min(entry["limit"], entry["holding"]))
                self.assertEqual(len(scan.first_failing), min(entry["limit"], scan.failing))
                self.assertTrue(mf.verify(result).verified)


if __name__ == "__main__":
    unittest.main()
