"""The MCP tool mathforge.logic: check_claim and bounded_search through mathforge.mcp.boundary.call_tool.

A claim argument has the kind "claim": claim text (at most boundary.MAX_TEXT_CHARACTERS characters, read by
mf.parse_claim), the canonical envelope of a Claim, or a handle that names a stored one. Claims bind their own names,
so the request's symbol_ids play no part. The response is the house response of every computation tool: its text
shows the verdict, its method and witness and the canonical claim text, its result is the verified Result document,
and every error object has the house keys with a reason and next actions. Claims over N, Z, Q and R get the verdicts
of polynomial_identity, real_cells and integer_cells, whose witness may be a Rational or a RealAlgebraicRoot and
whose evidence travels in the Result document. A NO_CONCLUSION answers as those of the other v6 operations do, no
response exceeds boundary.MAX_RESPONSE_BYTES, and the largest claims and scans that the language admits answer in
full, their text included.
"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

try:
    from jsonschema import Draft202012Validator
except ImportError:  # Development-only (requirements-dev.txt); the isolated distribution harness has none.
    Draft202012Validator = None

import mathforge as mf
from mathforge.areas.logic.claims import ClaimScan, ClaimVerdict
from mathforge.contracts import Outcome
from mathforge.mcp import handles
from mathforge.mcp.boundary import MAX_RESPONSE_BYTES, MAX_TEXT_CHARACTERS, call_tool
from mathforge.mcp.kinds import KINDS
from mathforge.mcp.schemas import _error_schema, output_schema

TOOL = "mathforge.logic"
KEYS = ["stage", "code", "message", "field", "start", "end", "reason", "next_actions"]
DATA = Path(__file__).resolve().parents[1] / "data" / "claims_adversarial.json"
EULER = "forall n in 0..40: is_prime(n^2 + n + 41)"
PYTHAGORAS = "exists x in 1..10, y in 1..10: x^2 + y^2 = 25"
X_ID = "00000000-0000-4000-8000-000000000911"
CATALOG = 'call mathforge.catalog with query "{0}" to see the arguments of {0} and their kinds'
DOMAIN = 'the inputs are outside what {0} accepts, as "message" says; change them and call again'
SPAN = ['correct the mathematical text of the field that "field" names, at the characters from "start" to "end", '
        'and call again']


def logic(operation: str, *, limits: dict | None = None, symbol_ids: dict | None = None, **arguments: object):
    request: dict = {"operation": operation, "arguments": arguments}
    if limits is not None:
        request["limits"] = limits
    if symbol_ids is not None:
        request["symbol_ids"] = symbol_ids
    return call_tool(TOOL, request)


def size(payload: dict) -> int:
    """The bytes of a payload as the boundary measures them."""
    return len(json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8"))


def balanced_sum(leaves: list[str]) -> str:
    """A sum of the leaves as a balanced tree of parenthesized pairs, so that its depth grows as a logarithm."""
    while len(leaves) > 1:
        leaves = [f"({leaves[i]} + {leaves[i + 1]})" if i + 1 < len(leaves) else leaves[i]
                  for i in range(0, len(leaves), 2)]
    return leaves[0]


class LogicToolTests(unittest.TestCase):
    def setUp(self):
        handles.clear()
        self.addCleanup(handles.clear)

    def ok(self, response) -> dict:
        """The payload of a response without an error, checked against the output schema and the byte limit."""
        self.assertFalse(response.is_error, response.payload.get("error"))
        payload = response.payload
        self.assertIsNone(payload["error"])
        self.assertLessEqual(size(payload), MAX_RESPONSE_BYTES)
        if Draft202012Validator is not None:
            self.assertEqual(list(Draft202012Validator(output_schema()).iter_errors(payload)), [])
        self.assertEqual(payload["handle"], handles.handle_of(payload["result"]))
        self.assertEqual(payload["symbols"], [])
        return payload

    def error(self, response, stage: str, code: str, reason: str, field: str | None = None) -> dict:
        """The error object of a response, in the house shape."""
        self.assertTrue(response.is_error, response.payload)
        payload = response.payload
        self.assertLessEqual(size(payload), MAX_RESPONSE_BYTES)
        if Draft202012Validator is not None:
            self.assertEqual(list(Draft202012Validator(output_schema()).iter_errors(payload)), [])
        error = payload["error"]
        self.assertEqual(list(error), KEYS)
        if Draft202012Validator is not None:
            self.assertEqual(list(Draft202012Validator(_error_schema()).iter_errors(error)), [])
        self.assertEqual((error["stage"], error["code"], error["reason"], error["field"]), (stage, code, reason, field))
        self.assertRegex(error["reason"], r"\A[a-z][a-z0-9_]*\Z")
        self.assertTrue(error["next_actions"])
        self.assertTrue(all(type(action) is str and action for action in error["next_actions"]))
        self.assertIn(error["message"], payload["text"])
        if error["stage"] == "computation":  # The failure Result is the result, and its text the response's.
            self.assertEqual(mf.from_data(payload["result"]).error.message, error["message"])
        return error

    def result(self, payload: dict) -> mf.Result:
        result = mf.from_data(payload["result"])
        self.assertTrue(mf.verify(result).verified)
        return result

    # -----------------------------------------------------------------------------------------------------------
    # The three forms of a claim

    def test_text_envelope_and_handle_give_the_same_answer(self):
        for operation, arguments in (("check_claim", {}), ("bounded_search", {"limit": 4})):
            for text in (EULER, PYTHAGORAS, "1/3 + 1/6 = 1/2"):
                if operation == "bounded_search" and not text.startswith(("forall", "exists")):
                    continue
                claim = mf.parse_claim(text)
                with self.subTest(operation=operation, claim=text):
                    by_text = self.ok(logic(operation, claim=text, **arguments))
                    by_envelope = self.ok(logic(operation, claim=mf.to_data(claim), **arguments))
                    handle = handles.remember(mf.to_data(claim))
                    self.assertTrue(handles.is_handle(handle))
                    by_handle = self.ok(logic(operation, claim=handle, **arguments))
                    self.assertEqual(by_text, by_envelope)  # The same request, so the same response.
                    self.assertEqual(by_text, by_handle)
                    result = self.result(by_text)
                    self.assertEqual(result.request.arguments[0], ("claim", claim))
                    expected = getattr(mf.operations, operation)(claim, *arguments.values())
                    self.assertEqual(result, expected)

    def test_the_encoder_gives_the_canonical_text(self):
        claim = mf.parse_claim("forall n in 0..40:is_prime(n^2+n+41)")
        self.assertEqual(KINDS["claim"].encode(claim), EULER)
        self.assertEqual(KINDS["claim"].encode(mf.parse_claim("forall a in 1..3, b in 1..3: a = b")),
                         "forall a, b in 1..3: a = b")
        self.assertEqual(KINDS["claim"].encode(claim.body), mf.to_data(claim.body))  # Not a Claim: its envelope.

    def test_the_answer_shows_the_canonical_claim_status_method_and_witness(self):
        payload = self.ok(logic("check_claim", claim="forall n in 0..40:is_prime(n^2+n+41)"))
        self.assertEqual(payload["text"], "completed / value [exact; complete]: refuted by counterexample n = 40: "
                                          + EULER)
        self.assertIn(r"\text{refuted by counterexample n = 40: forall n in 0..40: is\_prime(", payload["latex"])
        value = payload["result"]["data"]["value"]
        self.assertEqual(value["type"], "v6_claim_verdict")
        self.assertEqual((value["status"]["value"], value["method"]["value"]), ("refuted", "counterexample"))
        verdict = self.result(payload).value
        self.assertEqual(verdict, ClaimVerdict(mf.parse_claim(EULER), "refuted", "counterexample", (("n", 40),)))
        payload = self.ok(logic("check_claim", claim=PYTHAGORAS))
        self.assertEqual(payload["text"], "completed / value [exact; complete]: proved by witness x = 3, y = 4: "
                                          "exists x, y in 1..10: x^2 + y^2 = 25")
        payload = self.ok(logic("check_claim", claim="forall n in 0..39: is_prime(n^2 + n + 41)"))
        self.assertEqual(payload["text"], "completed / value [exact; complete]: proved by exhaustion: "
                                          "forall n in 0..39: is_prime(n^2 + n + 41)")
        payload = self.ok(logic("bounded_search", claim="forall a in 1..6, b in 1..6: gcd(a, b) = 1", limit=3))
        self.assertEqual(payload["text"], "completed / value [exact; complete]: 36 points, 23 holding (first a = 1, "
                                          "b = 1), 13 failing (first a = 2, b = 2): forall a, b in 1..6: gcd(a, b) = 1")
        scan = self.result(payload).value
        self.assertIs(type(scan), ClaimScan)
        self.assertEqual(scan.first_failing, ((("a", 2), ("b", 2)), (("a", 2), ("b", 4)), (("a", 2), ("b", 6))))
        default = self.result(self.ok(logic("bounded_search", claim="forall n in 1..30: is_prime(n)"))).value
        self.assertEqual((len(default.first_holding), len(default.first_failing)), (10, 10))

    def test_claims_over_infinite_domains(self):
        """Claims over R, Q and Z and identities in several variables get the new verdicts. The answer's text shows
        the canonical claim that the engine read, the method and the witness, a Rational and a RealAlgebraicRoot
        included, and its result is the Result of mf.operations.check_claim, evidence and all, which verifies; the
        claim's envelope and its handle give the same response as its text."""
        cases = (
            ("exists x in R: x^2 = 2",
             "proved by real_cells x = RootOf(t^2 - 2; real_index=0): exists x in R: x^2 = 2"),
            ("forall x in R: (x^2 - 2) * (x^2 - 3) != 0", "refuted by real_cells x = RootOf(t^2 - 3; real_index=0): "
                                                          "forall x in R: (x^2 - 2) * (x^2 - 3) != 0"),
            ("forall x in R: x^2 >= x", "refuted by counterexample x = 1/2: forall x in R: x^2 >= x"),
            ("forall x in R: x^2 - 2*x + 1 >= 0", "proved by real_cells: forall x in R: x^2 - 2 * x + 1 >= 0"),
            ("exists x in Q: x^2 = 2.25", "proved by witness x = -3/2: exists x in Q: x^2 = 9 / 4"),
            ("forall x in Q: 4*x^2 != 9", "refuted by counterexample x = -3/2: forall x in Q: 4 * x^2 != 9"),
            ("exists x in Q: x^2 = 2", "refuted by real_cells: exists x in Q: x^2 = 2"),
            ("forall n in Z: (n - 5) * (n - 6) >= 0", "proved by integer_cells: forall n in Z: (n - 5) * (n - 6) >= 0"),
            ("forall n in Z: n^2 != 1000006000009",
             "refuted by counterexample n = 1000003: forall n in Z: n^2 != 1000006000009"),
            ("exists n in Z: n^2 = 2", "refuted by integer_cells: exists n in Z: n^2 = 2"),
            ("forall n in 0..10^30: n^2 != 49",
             f"refuted by integer_cells n = 7: forall n in 0..{10 ** 30}: n^2 != 49"),
            ("(a + b)^2 = a^2 + 2*a*b + b^2",
             "proved by polynomial_identity: forall a, b in R: (a + b)^2 = a^2 + 2 * a * b + b^2"),
            ("∀ x, y ∈ ℝ: (x + y)·(x − y) = x^2 − y^2",
             "proved by polynomial_identity: forall x, y in R: (x + y) * (x - y) = x^2 - y^2"),
            ("forall a in R, b in R: (a + b)^2 = a^2 + b^2",
             "refuted by counterexample a = 1, b = 1: forall a, b in R: (a + b)^2 = a^2 + b^2"),
        )
        for text, shown in cases:
            claim = mf.parse_claim(text)
            with self.subTest(claim=text):
                payload = self.ok(logic("check_claim", claim=text))
                self.assertEqual(payload["text"], "completed / value [exact; complete]: " + shown)
                result = self.result(payload)
                self.assertEqual(result, mf.operations.check_claim(claim))
                self.assertEqual(result.request.arguments, (("claim", claim),))
                self.assertEqual(payload["result"]["data"]["value"]["type"], "v6_claim_verdict")
                self.assertEqual(payload["result"]["data"]["value"]["method"]["value"], result.value.method)
                self.assertEqual(self.ok(logic("check_claim", claim=mf.to_data(claim))), payload)
                self.assertEqual(self.ok(logic("check_claim", claim=handles.remember(mf.to_data(claim)))), payload)
        # The witness's own LaTeX: a fraction, and the RootOf operator.
        payload = self.ok(logic("check_claim", claim="forall x in R: x^2 >= x"))
        self.assertIn(r"\text{refuted by counterexample x = }\frac{1}{2}\text{: forall x in R: ", payload["latex"])
        payload = self.ok(logic("check_claim", claim="exists x in R: x^2 = 2"))
        self.assertIn(r"\text{proved by real\_cells x = }\operatorname{RootOf}_{\mathbb{R}}\left(t^{2} - 2; 0\right)"
                      r"\text{: exists x in R: x\textasciicircum{}2 = 2}", payload["latex"])
        # The evidence of a cell method is in the document: (cuts, samples) of Rationals, and (breakpoints,).
        evidence = self.result(payload).steps[0].outputs[1]
        self.assertEqual(evidence, ((), (mf.Rational(-2), mf.Rational(0), mf.Rational(2))))
        payload = self.ok(logic("check_claim", claim="forall n in Z: (n - 5) * (n - 6) >= 0"))
        self.assertEqual(self.result(payload).steps[0].outputs[1], ((5, 6),))

    def test_claims_ignore_the_symbol_table(self):
        """A claim binds its own names: symbol_ids may name x, and the answer is the one without them."""
        without = self.ok(logic("check_claim", claim="forall x in 1..5: x^2 >= x"))
        with_ids = self.ok(logic("check_claim", claim="forall x in 1..5: x^2 >= x", symbol_ids={"x": X_ID}))
        self.assertEqual(with_ids, without)
        self.assertEqual(with_ids["symbols"], [])

    # -----------------------------------------------------------------------------------------------------------
    # Handles and claim text

    def test_claim_text_is_never_a_handle(self):
        """A handle matches mf:sha256: and 64 hex digits exactly, which no claim text does: the only colon of claim
        text follows a binder (forall n in 1..9: ...), never a bare name such as mf. So a handle-shaped string never
        parses as a claim, every claim text fails is_handle, and a handle argument goes to the store, never to the
        parser."""
        texts = [EULER, PYTHAGORAS, "1 = 1", "forall n in 1..3: exists m in 1..3: m = n"]
        if DATA.exists():
            texts += [entry["text"] for entry in json.loads(DATA.read_text(encoding="utf-8"))["claims"]]
        for text in texts:
            canonical = mf.claim_text(mf.parse_claim(text))
            self.assertFalse(handles.is_handle(text), text)
            self.assertFalse(handles.is_handle(canonical), canonical)
            if ":" in canonical:  # Canonical text is ASCII; the text as sent may use the symbols, such as ∀ and ∈.
                before = canonical[:canonical.index(":")].lstrip("( ")
                self.assertTrue(before.startswith(("forall ", "exists ", "not ")) and " in " in before, canonical)
        unknown = "mf:sha256:" + "0" * 64
        for candidate in (unknown, "mf:sha256:" + "a" * 64, "mf: 1 = 1", "mf:sha256:1 = 1"):
            with self.subTest(candidate=candidate), self.assertRaises(mf.ParseError):
                mf.parse_claim(candidate)
        self.error(logic("check_claim", claim=unknown), "input", "unknown_handle", "unknown_handle",
                   "arguments.claim")
        # Not quite a handle: claim text, which does not parse.
        error = self.error(logic("check_claim", claim=unknown + " "), "decoding", "parse_syntax", "parse_syntax",
                           "arguments.claim")
        self.assertEqual(error["next_actions"], SPAN)

    def test_a_handle_of_another_value_is_no_claim(self):
        verdict = self.ok(logic("check_claim", claim="1 = 1"))
        error = self.error(logic("check_claim", claim=verdict["handle"]), "computation", "invalid_input",
                           "invalid_input")
        self.assertIn("parse_claim", error["message"])
        error = self.error(logic("bounded_search", claim=mf.to_data(mf.logic.check_claim(mf.parse_claim("1 = 1")))),
                           "computation", "invalid_input", "invalid_input")
        self.assertEqual(error["next_actions"], [CATALOG.format("bounded_search"), DOMAIN.format("bounded_search")])

    # -----------------------------------------------------------------------------------------------------------
    # Errors

    def test_parse_errors_point_at_the_text(self):
        for text, start, end in (("forall n in 1..3 n > 0", 17, 18), ("", 0, 0), ("1 = = 1", 4, 5)):
            with self.subTest(text=text):
                error = self.error(logic("check_claim", claim=text), "decoding", "parse_syntax", "parse_syntax",
                                   "arguments.claim")
                self.assertEqual((error["start"], error["end"]), (start, end))
                self.assertEqual(error["next_actions"], SPAN)
        error = self.error(logic("bounded_search", claim="forall n in 1..k: n > 0"), "decoding", "parse_syntax",
                           "parse_syntax", "arguments.claim")
        self.assertIn("integer constants", error["message"])

    def test_input_errors(self):
        for bad in (0.5, True, None, 3, ["1 = 1"], {"text": "1 = 1"}):
            with self.subTest(claim=bad):
                self.error(logic("check_claim", claim=bad), "decoding", "invalid_input", "invalid_input",
                           "arguments.claim")
        self.error(logic("check_claim"), "decoding", "invalid_input", "invalid_input", "arguments.claim")
        self.error(logic("check_claim", claim="1 = 1", limit=3), "decoding", "invalid_input", "invalid_input",
                   "arguments.limit")
        envelope = {"format": "mathforge", "version": 6, "kind": "object", "data": {"type": "v6_claim", "body": 3}}
        self.error(logic("check_claim", claim=envelope), "decoding", "invalid_serialization", "invalid_document",
                   "arguments.claim")
        for limit in (0.5, True, "three", [3], -1, 101):
            with self.subTest(limit=limit):
                response = logic("bounded_search", claim="forall n in 1..3: n > 0", limit=limit)
                self.assertTrue(response.is_error)
                error = response.payload["error"]
                self.assertEqual(list(error), KEYS)
                self.assertEqual(error["code"], "invalid_input")
                self.assertIn(error["field"], ("arguments.limit", None))

    def test_computation_errors(self):
        error = self.error(logic("check_claim", claim="forall n in 0..3: n / n = 1"), "computation", "invalid_input",
                           "invalid_input")
        self.assertEqual(error["message"], "undefined at n = 0: division by zero in n / n")
        self.assertEqual(error["next_actions"], [CATALOG.format("check_claim"), DOMAIN.format("check_claim")])
        error = self.error(logic("bounded_search", claim="forall n in Z: n >= 0"), "computation", "invalid_input",
                           "invalid_input")
        self.assertIn("integer ranges", error["message"])
        error = self.error(logic("check_claim", claim="forall n in 1..1000: n > 0", limits={"max_work": 10}),
                           "computation", "resource_limit_exceeded", "resource_limit_exceeded")
        self.assertEqual(error["next_actions"],
                         ["retry with larger limits (each field at most its default maximum) or a smaller input"])
        for operation in ("check_claim", "bounded_search"):
            with self.subTest(operation=operation):
                self.error(logic(operation, claim="forall a in 1..1000000, b in 1..1000000: a + b > 1"),
                           "computation", "resource_limit_exceeded", "resource_limit_exceeded")
        # The budget also binds the parser: a claim too large for the request's work is no syntax error.
        error = self.error(logic("check_claim", claim="forall n in 1..5: n + n + n + n > 0 and n*n >= 0",
                                 limits={"max_work": 2}),
                           "decoding", "resource_limit_exceeded", "resource_limit_exceeded", "arguments.claim")
        self.assertNotIn("syntax", error["message"])

    # -----------------------------------------------------------------------------------------------------------
    # NO_CONCLUSION and the byte limits

    def test_no_conclusion_answers_as_the_other_v6_operations(self):
        other = call_tool("mathforge.analysis", {"operation": "function_integrate",
                                                 "arguments": {"expression": {"text": "exp(x^2)", "variables": ["x"]},
                                                               "variable": "x", "lower": 0, "upper": 1}})
        self.assertFalse(other.is_error)
        prefix = "completed / no_conclusion [not_applicable; unknown]: "
        self.assertTrue(other.payload["text"].startswith(prefix))
        # No method decides these and the search does not either: an inequality in two variables, a claim undefined
        # at one point and true elsewhere, and a free name under abs.
        for text in ("forall a, b in R: a^2 + b^2 >= 2*a*b", "forall x in R: x / x = 1", "abs(x) >= 0"):
            with self.subTest(claim=text):
                response = logic("check_claim", claim=text)
                payload = self.ok(response)
                self.assertEqual(list(payload), list(other.payload))
                self.assertTrue(payload["text"].startswith(prefix + "Unevaluated(claim, check_claim, "
                                                           "Reason(outside_decidable_class, "), payload["text"])
                result = mf.from_data(payload["result"])
                self.assertIs(result.outcome, Outcome.NO_CONCLUSION)
                self.assertEqual(result.deferred.kind, "claim")
                self.assertEqual(result.deferred.request, result.request)
                self.assertIsNone(result.value)
                self.assertFalse(mf.verify(result).verified)  # Its mathematics stays UNKNOWN.
                self.assertIn(payload["handle"], handles.STORE)

    def test_responses_respect_the_byte_limits(self):
        # The largest scan of the gates, with the most examples.
        payload = self.ok(logic("bounded_search", claim="forall a in 1..1000, b in 1..1000: gcd(a, b) = 1",
                                limit=100))
        self.assertEqual(self.result(payload).value.holding, 608383)
        # Long claims: 16 binders, a hundred examples of 16 values, and a body of 512 or 1,024 leaves. A claim, a
        # verdict and a scan render as one line from the claim's text, never walked node by node, so both answer in
        # full under the 10,000 nodes of the default RenderLimits, their text included.
        names = [f"v{index}" for index in range(16)]
        binders = ", ".join(f"{name} in 1..1" for name in names[:-1]) + f", {names[-1]} in 1..101"
        for leaves in (512, 1024):
            text = f"forall {binders}: {balanced_sum([names[i % 16] for i in range(leaves)])} >= 0"
            with self.subTest(leaves=leaves):
                payload = self.ok(logic("bounded_search", claim=text, limit=100))
                self.assertTrue(payload["text"].startswith("completed / value [exact; complete]: 101 points, "
                                                           "101 holding (first v0 = 1, "), payload["text"])
                self.assertTrue(payload["text"].endswith(": " + mf.claim_text(mf.parse_claim(text))))
                scan = self.result(payload).value
                self.assertEqual((scan.points, len(scan.first_holding)), (101, 100))
                payload = self.ok(logic("check_claim", claim=text))
                self.assertTrue(payload["text"].startswith("completed / value [exact; complete]: proved by exhaustion: "
                                                           "forall v0, v1, "), payload["text"])
                self.assertEqual(self.result(payload).value.method, "exhaustion")
        # A claim at the node limit, 4,096 nodes, that polynomial_identity proves: the full answer too.
        for count in (2045, 2046):
            text = f"forall x in R: {balanced_sum(['x'] * count)} = {count} * x"
            if count == 2046:  # One leaf more: past the node limit.
                with self.assertRaisesRegex(mf.ParseError, "4096 nodes"):
                    mf.parse_claim(text)
                continue
            payload = self.ok(logic("check_claim", claim=text))
            self.assertTrue(payload["text"].startswith("completed / value [exact; complete]: proved by "
                                                       "polynomial_identity: forall x in R: x + x + (x + x)"),
                            payload["text"][:200])
            self.assertTrue(payload["text"].endswith(" = 2045 * x"))
            self.assertEqual(self.result(payload).value.method, "polynomial_identity")
        # A claim at the text limit, of long literals, and one character beyond it.
        literal = "9" * 1000
        body = " and ".join([f"n < {literal}"] * 16)
        text = f"forall n in 1..101: {body}"
        self.assertLessEqual(len(text), MAX_TEXT_CHARACTERS)
        payload = self.ok(logic("bounded_search", claim=text, limit=100))
        self.assertEqual(self.result(payload).value.holding, 101)
        error = self.error(logic("check_claim", claim="1 = 1" + " " * (MAX_TEXT_CHARACTERS - 4)), "decoding",
                           "resource_limit_exceeded", "resource_limit_exceeded", "arguments.claim")
        self.assertEqual(error["next_actions"],
                         ["retry with a smaller or simpler input; no limits field can raise this limit further"])


if __name__ == "__main__":
    unittest.main()
