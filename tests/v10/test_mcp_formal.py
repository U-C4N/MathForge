"""The two MCP tools of the Lean bridge, mathforge.lean_export and mathforge.lean_check (v0.10, Lean bridge).

Every call goes through mathforge.mcp.boundary.call_tool, which needs no MCP SDK, except in TwoStepTests, which call
the two steps that the server runs apart; the SDK's own tests of the two tools (the stdio round trip, and a compile
that holds up neither the protocol loop, nor the computation tools, nor a Lean tool's call that does not compile) are
in tests/mcp/test_stdio.py. Compiles are faked with unittest.mock.patch("mathforge.mcp.formal.check_lean"), except where
a test says otherwise: the scan of an unsafe source, a machine without Lean and a hanging compiler need no Lean, and
RealCompileTests runs the installed Lean only when MATHFORGE_LEAN_TESTS=1 (then a missing toolchain fails instead of
skipping). lean_check compiles only when the server's environment sets MATHFORGE_LEAN_SOURCES to "1"; the tests of
its enabled path set the variable for their own duration.
"""

import concurrent.futures
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import call, patch

try:
    from jsonschema import Draft202012Validator
except ImportError:  # Development-only (requirements-dev.txt)
    Draft202012Validator = None

import mathforge as mf
from mathforge.capabilities import CATALOG_TOOL, FORMAL_TOOLS, area_tools, formal_tools
import mathforge.formal
from mathforge.formal import runner
from mathforge.formal.runner import LeanMessage, LeanReport, TheoremAudit, Toolchain
from mathforge.mcp import boundary, formal, handles
from mathforge.mcp.boundary import _FIELDS, call_tool
from mathforge.mcp.schemas import input_schemas, lean_check_schema, lean_export_schema, output_schema

from . import fake_lean

EXPORT, CHECK = FORMAL_TOOLS
SOURCES = "MATHFORGE_LEAN_SOURCES"
UNKNOWN = "mf:sha256:" + "0" * 64
TRIVIAL = "theorem t : True := trivial"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "v8"
FAKE = Path(fake_lean.__file__).resolve()
SRC = Path(mf.__file__).resolve().parent.parent
LEAN_TESTS = os.environ.get("MATHFORGE_LEAN_TESTS") == "1"
REPORT = LeanReport(status="ok", proved=True, reason="",
                    messages=(LeanMessage("warning", 3, 8, 3, 9, "unused variable `n`"),),
                    theorems=(TheoremAudit("t", ("propext",), True),), seconds=21.5,
                    toolchain="Lean 4.36.0, Mathlib v4.36.0")
FAILED = LeanReport(status="error", proved=False, reason="compile_error",
                    messages=(LeanMessage("error", 1, 22, 1, 29, "unknown identifier 'trivia'"),),
                    theorems=(), seconds=19.0, toolchain="Lean 4.36.0, Mathlib v4.36.0")
REPORT_KEYS = {"status", "proved", "reason", "messages", "theorems", "seconds", "toolchain"}
SCHEMA_ACTIONS_EXPORT = ["check the arguments against this tool's input schema: result is the handle of an earlier "
                         "response or its whole Result document, check is true or false, and timeout_seconds is an "
                         "integer from 1 through 300"]
SCHEMA_ACTIONS_CHECK = ["check the arguments against this tool's input schema: source is a Lean 4 source of at most "
                        "262144 bytes in UTF-8, and timeout_seconds is an integer from 1 through 300"]


@contextlib.contextmanager
def sources(value):
    """MATHFORGE_LEAN_SOURCES set to value, or unset for None, for the duration."""
    with patch.dict(os.environ):
        os.environ.pop(SOURCES, None)
        if value is not None:
            os.environ[SOURCES] = value
        yield


def as_payload(report):
    """The JSON form of a LeanReport, as a response carries it."""
    return {"status": report.status, "proved": report.proved, "reason": report.reason,
            "messages": [{"severity": message.severity, "line": message.line, "column": message.column,
                          "end_line": message.end_line, "end_column": message.end_column, "text": message.text}
                         for message in report.messages],
            "theorems": [{"name": audit.name, "axioms": list(audit.axioms), "proved": audit.proved}
                         for audit in report.theorems],
            "seconds": report.seconds, "toolchain": report.toolchain}


def size(payload):
    """The size that boundary._response measures."""
    return len(json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8"))


def schema_keywords(schema):
    """(keyword, value) for each keyword of a schema and its subschemas, as tests/v08/test_mcp_areas.py reads them."""
    maps, single, lists = ("properties", "$defs"), ("items", "additionalProperties", "not", "propertyNames"), ("anyOf",)
    found, pending = [], [schema]
    while pending:
        node = pending.pop()
        if type(node) is not dict:
            continue
        for key, value in node.items():
            found.append((key, value))
            if key in maps:
                pending.extend(value.values())
            elif key in single:
                pending.append(value)
            elif key in lists:
                pending.extend(value)
    return found


class FormalCase(unittest.TestCase):
    """Calls of the two tools; every payload is checked against the tool's output schema."""

    validators = {}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if Draft202012Validator is not None:
            cls.validators = {EXPORT: Draft202012Validator(lean_export_schema()),
                              CHECK: Draft202012Validator(lean_check_schema())}

    def call(self, tool, arguments):
        response = call_tool(tool, arguments)
        validator = self.validators.get(tool)
        if validator is not None:
            self.assertEqual(sorted(validator.iter_errors(response.payload), key=str), [])
        keys = {"api_version", "lean", "report", "error"} if tool == EXPORT else {"api_version", "report", "error"}
        self.assertEqual(set(response.payload), keys)
        self.assertEqual(response.payload["api_version"], 1)
        self.assertEqual(response.is_error, response.payload["error"] is not None)
        return response

    def failure(self, tool, arguments, code, reason, field=None, stage="input"):
        response = self.call(tool, arguments)
        self.assertTrue(response.is_error)
        error = response.payload["error"]
        self.assertEqual((error["code"], error["reason"], error["field"], error["stage"]), (code, reason, field, stage),
                         error)
        self.assertEqual(set(error), {"stage", "code", "message", "field", "start", "end", "reason", "next_actions"})
        self.assertIsNone(response.payload["report"])
        if tool == EXPORT:
            self.assertIsNone(response.payload["lean"])
        return error

    def gcd(self):
        response = call_tool("mathforge.ntheory", {"operation": "integer_gcd", "arguments": {"a": 12, "b": 18}})
        self.assertFalse(response.is_error, response.payload)
        return response.payload


class ToolListTests(unittest.TestCase):
    def test_tool_list(self):
        names = [tool["name"] for tool in mf.capabilities()["tools"]]
        frozen = json.loads((FIXTURES / "capabilities_v07.json").read_text(encoding="utf-8"))
        self.assertEqual(names[-2:], ["mathforge.lean_export", "mathforge.lean_check"])
        self.assertEqual(names[-3], "mathforge.catalog")
        self.assertEqual(len(names), 43)
        self.assertEqual(names[:30], [tool["name"] for tool in frozen["tools"]])
        self.assertEqual(names, ["mathforge." + name for name in _FIELDS] + area_tools() + [CATALOG_TOOL]
                         + formal_tools())
        self.assertEqual(formal_tools(), list(FORMAL_TOOLS))
        self.assertIsNot(formal_tools(), formal_tools())  # A fresh list each time
        self.assertEqual(list(input_schemas()), names)

    def test_capabilities_describe_the_tools(self):
        current = mf.capabilities()
        tools = {tool["name"]: tool for tool in current["tools"]}
        self.assertEqual(tools[EXPORT]["sdk"], "formal.to_lean")
        self.assertEqual(tools[CHECK]["sdk"], "formal.check_lean")
        export, check = tools[EXPORT]["description"], tools[CHECK]["description"]
        for phrase in ("handle", "Result document", "verifies", "check: true", "unavailable"):
            self.assertIn(phrase, export)
        for phrase in ("named theorems", "not run in a sandbox", "rejected", "MATHFORGE_LEAN_SOURCES=1",
                       "mathforge.lean_export"):
            self.assertIn(phrase, check)
        # The tools are no operations, and the frozen descriptive keys stay as they were.
        self.assertFalse([entry for entry in current["operations"] if entry["mcp_tool"] in FORMAL_TOOLS])
        frozen = json.loads((FIXTURES / "capabilities_v07.json").read_text(encoding="utf-8"))
        for key in ("input", "output", "limits", "excluded", "transports"):
            self.assertEqual(current[key], frozen[key], key)

    def test_schemas_are_portable(self):
        schemas = input_schemas()
        frozen = json.loads((FIXTURES / "mcp_v7_input_schemas.json").read_text(encoding="utf-8"))
        allowed = {key for schema in frozen.values() for key, _ in schema_keywords(schema)} - {"not"}
        self.assertEqual(schemas[EXPORT]["required"], ["result"])
        self.assertEqual(set(schemas[EXPORT]["properties"]), {"result", "check", "timeout_seconds"})
        self.assertEqual(schemas[CHECK]["required"], ["source"])
        self.assertEqual(set(schemas[CHECK]["properties"]), {"source", "timeout_seconds"})
        for tool in FORMAL_TOOLS:
            with self.subTest(tool=tool):
                schema = schemas[tool]
                self.assertEqual(schema["type"], "object")
                self.assertFalse(schema["additionalProperties"])
                self.assertFalse({"anyOf", "oneOf", "allOf", "not", "if", "then", "else", "$ref"} & set(schema))
                used = schema_keywords(schema)
                self.assertLessEqual({key for key, _ in used}, allowed)
                self.assertTrue(all(type(value) is str for key, value in used if key == "type"))
                timeout = schema["properties"]["timeout_seconds"]
                self.assertEqual((timeout["type"], timeout["minimum"], timeout["maximum"], timeout["default"]),
                                 ("integer", 1, 300, 120))
                self.assertLessEqual(len(json.dumps(schema, separators=(",", ":")).encode("utf-8")), 2048)
        self.assertEqual(schemas[EXPORT]["properties"]["check"], {"type": "boolean", "default": False,
                                                                 "description": schemas[EXPORT]["properties"]["check"]
                                                                 ["description"]})
        self.assertIn({"type": "string", "pattern": handles.PATTERN}, schemas[EXPORT]["properties"]["result"]["anyOf"])
        self.assertEqual(schemas[CHECK]["properties"]["source"]["maxLength"], formal.MAX_SOURCE_BYTES)
        # Their own output schemas, not the wrapper of the computation tools
        for schema in (lean_export_schema(), lean_check_schema()):
            self.assertNotEqual(schema, output_schema())
            self.assertEqual(schema["type"], "object")
            self.assertFalse(schema["additionalProperties"])
        self.assertEqual(lean_export_schema()["required"], ["api_version", "lean", "report", "error"])
        self.assertEqual(lean_check_schema()["required"], ["api_version", "report", "error"])
        if Draft202012Validator is not None:
            for schema in (schemas[EXPORT], schemas[CHECK], lean_export_schema(), lean_check_schema()):
                Draft202012Validator.check_schema(schema)
            validator = Draft202012Validator(schemas[EXPORT])
            self.assertTrue(validator.is_valid({"result": UNKNOWN, "check": True, "timeout_seconds": 30}))
            self.assertTrue(validator.is_valid({"result": {"format": "mathforge"}}))
            for invalid in ({}, {"result": UNKNOWN.upper()}, {"result": UNKNOWN, "check": "yes"},
                            {"result": UNKNOWN, "timeout_seconds": 0}, {"result": UNKNOWN, "limits": {}}):
                self.assertFalse(validator.is_valid(invalid), invalid)

    def test_constants_match_the_bridge(self):
        self.assertEqual(formal.MAX_SOURCE_BYTES, runner.MAX_SOURCE_BYTES)
        self.assertEqual(formal.STATUSES, runner.STATUSES)
        self.assertEqual(lean_check_schema()["properties"]["report"]["anyOf"][0]["properties"]["status"]["enum"],
                         list(runner.STATUSES))

    def test_importing_and_serving_does_not_load_the_bridge(self):
        code = "\n".join([
            "import json, sys",
            "import mathforge",
            "from mathforge.mcp.boundary import call_tool",
            "from mathforge.mcp.schemas import input_schemas, lean_check_schema, lean_export_schema",
            "input_schemas(), lean_export_schema(), lean_check_schema()",
            "tools = [tool['name'] for tool in mathforge.capabilities()['tools']]",
            "assert tools[-2:] == ['mathforge.lean_export', 'mathforge.lean_check'], tools",
            "reply = call_tool('mathforge.lean_check', {'source': 'theorem t : True := trivial'})",
            "assert reply.payload['error']['code'] == 'disabled', reply.payload",
            "reply = call_tool('mathforge.lean_export', {'result': 'mf:sha256:' + '0' * 64})",
            "assert reply.payload['error']['code'] == 'unknown_handle', reply.payload",
            "try:",
            "    from mathforge.mcp.server import create_server",
            "    create_server()",
            "except RuntimeError:",
            "    pass  # The optional SDK is not installed.",
            "print(json.dumps(sorted(name for name in sys.modules if name.split('.')[:2] == ['mathforge', 'formal'])))",
        ])
        environment = dict(os.environ, PYTHONPATH=str(SRC))
        environment.pop(SOURCES, None)
        process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment,
                                 timeout=120)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(json.loads(process.stdout), [])


class ExportTests(FormalCase):
    def test_export_by_handle(self):
        gcd = self.gcd()
        with patch("mathforge.mcp.formal.check_lean") as compile_source:
            response = self.call(EXPORT, {"result": gcd["handle"]})
        compile_source.assert_not_called()
        self.assertFalse(response.is_error, response.payload)
        lean = response.payload["lean"]
        self.assertIn("Int.gcd 12 18 = 6", lean["source"])
        self.assertIsNone(response.payload["report"])
        self.assertIsNone(response.payload["error"])
        document = mathforge.formal.to_lean(mf.from_data(gcd["result"]))
        self.assertEqual(lean, {"source": document.source(), "operation": "integer_gcd", "imports": ["Mathlib"],
                                "theorems": [{"name": item.name, "proves": item.proves,
                                              "not_proved": list(item.not_proved)} for item in document.theorems]})
        self.assertEqual(lean["theorems"][0]["proves"], "gcd(12, 18) = 6")

    def test_export_by_envelope(self):
        gcd = self.gcd()
        by_handle = self.call(EXPORT, {"result": gcd["handle"]})
        by_envelope = self.call(EXPORT, {"result": gcd["result"], "check": False, "timeout_seconds": 5})
        self.assertFalse(by_envelope.is_error, by_envelope.payload)
        self.assertEqual(by_envelope.payload, by_handle.payload)

    def test_export_with_check(self):
        gcd = self.gcd()
        with patch("mathforge.mcp.formal.check_lean", return_value=REPORT) as compile_source:
            response = self.call(EXPORT, {"result": gcd["handle"], "check": True})
        self.assertFalse(response.is_error, response.payload)
        compile_source.assert_called_once()
        self.assertEqual(compile_source.call_args, call(response.payload["lean"]["source"], timeout=120.0))
        self.assertEqual(response.payload["report"], as_payload(REPORT))
        self.assertTrue(response.payload["report"]["proved"])
        with patch("mathforge.mcp.formal.check_lean", return_value=REPORT) as compile_source:
            self.call(EXPORT, {"result": gcd["handle"], "check": True, "timeout_seconds": 7})
        self.assertEqual(compile_source.call_args.kwargs, {"timeout": 7.0})

    def test_export_report_that_does_not_prove_is_no_error(self):
        with patch("mathforge.mcp.formal.check_lean", return_value=FAILED):
            response = self.call(EXPORT, {"result": self.gcd()["handle"], "check": True})
        self.assertFalse(response.is_error)
        self.assertEqual(response.payload["report"], as_payload(FAILED))
        self.assertIn("Int.gcd 12 18 = 6", response.payload["lean"]["source"])

    def test_export_without_lean_is_unavailable(self):
        """The real check_lean of mathforge.formal, on a machine where it finds no toolchain."""
        with patch("mathforge.formal.runner.find_toolchain", return_value=None) as lookup:
            response = self.call(EXPORT, {"result": self.gcd()["handle"], "check": True})
        lookup.assert_called_once()
        self.assertFalse(response.is_error, response.payload)
        report = response.payload["report"]
        self.assertEqual((report["status"], report["proved"], report["reason"]), ("unavailable", False, "no_toolchain"))
        self.assertEqual((report["theorems"], report["seconds"], report["toolchain"]), ([], None, ""))

    def test_export_unsupported_operation(self):
        mean = call_tool("mathforge.stats", {"operation": "mean", "arguments": {"data": [1, 2]}}).payload
        with patch("mathforge.mcp.formal.check_lean") as compile_source:
            error = self.failure(EXPORT, {"result": mean["handle"], "check": True}, "not_exportable",
                                 "unsupported_operation", "result", "export")
        compile_source.assert_not_called()
        self.assertIn("integer_gcd", error["next_actions"][0])
        operations = mathforge.formal.exportable_operations()
        self.assertEqual(error["next_actions"][0], "export a result of an operation that has a Lean exporter: "
                         + ", ".join(operations))
        self.assertEqual(len(error["next_actions"]), 2)
        self.assertIn("mean", error["message"])

    def test_export_unknown_handle(self):
        error = self.failure(EXPORT, {"result": UNKNOWN}, "unknown_handle", "unknown_handle", "result")
        self.assertEqual(error["next_actions"], [
            "repeat the call that returned this handle and pass the handle of its new response instead",
            "or send the \"result\" of that response in full, exactly as it was returned"])

    def test_export_refusals_name_their_reason(self):
        gcd = self.gcd()
        forged = dict(gcd["result"], data=dict(gcd["result"]["data"], value={"type": "integer", "value": "7"}))
        failed = call_tool("mathforge.ntheory", {"operation": "mod_inverse", "arguments": {"a": 2, "modulus": 4}})
        self.assertTrue(failed.is_error)
        function = call_tool("mathforge.parse_function", {"text": "log(x)", "variables": ["x"]}).payload
        for argument, reason in ((forged, "not_verified"), (failed.payload["handle"], "no_value"),
                                 (failed.payload["result"], "no_value"), (function["handle"], "not_a_result"),
                                 (mf.to_data(mf.Rational(1, 2)), "not_a_result")):
            with self.subTest(reason=reason):
                error = self.failure(EXPORT, {"result": argument}, "not_exportable", reason, "result", "export")
                self.assertTrue(error["next_actions"])
                self.assertTrue(error["message"].startswith("The result cannot be written as Lean theorems: "
                                                            + reason))

    def test_export_out_of_scope_and_too_large(self):
        refusals = (mathforge.formal.NotExportable("out_of_scope", "an irrational root"),
                    mathforge.formal.NotExportable("too_large", "a number with 3000 digits"))
        for refusal in refusals:
            with self.subTest(reason=refusal.reason), patch("mathforge.mcp.formal.to_lean", side_effect=refusal):
                error = self.failure(EXPORT, {"result": self.gcd()["handle"]}, "not_exportable", refusal.reason,
                                     "result", "export")
                self.assertIn(refusal.detail, error["message"])
                self.assertEqual(len(error["next_actions"]), 1)

    def test_export_input_errors(self):
        handle = self.gcd()["handle"]
        for arguments, field in (({}, None), ({"result": handle, "limits": {}}, None), ([handle], None),
                                 ({"result": 5}, "result"), ({"result": "mf:sha256:" + "A" * 64}, "result"),
                                 ({"result": None}, "result"),
                                 ({"result": handle, "check": "yes"}, "check"),
                                 ({"result": handle, "check": 1}, "check"),
                                 ({"result": handle, "timeout_seconds": 0}, "timeout_seconds"),
                                 ({"result": handle, "timeout_seconds": 301}, "timeout_seconds"),
                                 ({"result": handle, "timeout_seconds": 1.5}, "timeout_seconds"),
                                 ({"result": handle, "timeout_seconds": True}, "timeout_seconds"),
                                 ({"result": handle, "timeout_seconds": "60"}, "timeout_seconds")):
            with self.subTest(arguments=arguments):
                error = self.failure(EXPORT, arguments, "invalid_input", "invalid_input", field)
                self.assertEqual(error["next_actions"], SCHEMA_ACTIONS_EXPORT)
        error = self.failure(EXPORT, {"result": {"format": "mathforge", "version": 5, "kind": "object", "data": 5}},
                             "invalid_serialization", "invalid_document", "result", "decoding")
        self.assertEqual(error["next_actions"],
                         ["send the \"result\" of an earlier response exactly as it was returned, or that response's "
                          "handle"])

    def test_a_handle_counts_as_its_document_against_the_request_limit(self):
        handle = self.gcd()["handle"]
        with patch("mathforge.mcp.boundary.MAX_REQUEST_BYTES", 300):
            error = self.failure(EXPORT, {"result": handle}, "resource_limit_exceeded", "resource_limit_exceeded",
                                 "result")
        self.assertEqual(error["next_actions"],
                         ["retry with a smaller or simpler input; no limits field can raise this limit further"])

    def test_an_unexpected_failure_is_an_execution_error(self):
        with patch("mathforge.mcp.formal.to_lean", side_effect=RuntimeError("an exporter broke")):
            error = self.failure(EXPORT, {"result": self.gcd()["handle"]}, "execution_error", "execution_error",
                                 None, "export")
        self.assertIn("RuntimeError: an exporter broke", error["message"])
        self.assertEqual(error["next_actions"], [])
        with patch("mathforge.mcp.formal.check_lean", side_effect=OSError("no memory")):
            error = self.failure(EXPORT, {"result": self.gcd()["handle"], "check": True}, "execution_error",
                                 "execution_error", None, "compilation")
        self.assertIn("OSError: no memory", error["message"])

    def test_a_long_report_is_cut_with_a_note(self):
        messages = tuple(LeanMessage("error", line, 0, None, None, f"error {line}: " + "ℤ" * 300)
                         for line in range(1, 41))
        report = LeanReport("error", False, "compile_error", messages, (), 30.0, "Lean 4.36.0, Mathlib v4.36.0")
        with patch("mathforge.mcp.formal.check_lean", return_value=report), \
                patch("mathforge.mcp.boundary.MAX_RESPONSE_BYTES", 30_000):
            response = self.call(EXPORT, {"result": self.gcd()["handle"], "check": True})
        self.assertFalse(response.is_error, response.payload["error"])
        self.assertLessEqual(size(response.payload), 30_000)
        listed = response.payload["report"]["messages"]
        kept = len(listed) - 1
        self.assertTrue(0 < kept < len(messages))
        self.assertEqual(listed[:-1], as_payload(report)["messages"][:kept])
        self.assertEqual(listed[-1], {"severity": "information", "line": 1, "column": 0, "end_line": None,
                                      "end_column": None,
                                      "text": f"{len(messages) - kept} more messages were left out to keep the "
                                              "response within 30000 bytes."})
        self.assertIn("Int.gcd 12 18 = 6", response.payload["lean"]["source"])  # The source is never cut.

    def test_a_response_that_cannot_fit_is_response_too_large(self):
        handle = self.gcd()["handle"]
        with patch("mathforge.mcp.boundary.MAX_RESPONSE_BYTES", 200):
            error = self.failure(EXPORT, {"result": handle}, "response_too_large",
                                 "response_too_large", None, "encoding")
        self.assertEqual(error["next_actions"], ["export a result with smaller numbers or fewer terms"])


class CheckTests(FormalCase):
    def test_check_is_disabled_by_default(self):
        with sources(None), patch("mathforge.mcp.formal.check_lean") as compile_source, \
                patch("mathforge.formal.runner.scan_source") as scan:
            error = self.failure(CHECK, {"source": TRIVIAL}, "disabled", "lean_sources_disabled")
        compile_source.assert_not_called()
        scan.assert_not_called()
        self.assertEqual(len(error["next_actions"]), 2)
        enable, export = error["next_actions"]
        self.assertIn("MATHFORGE_LEAN_SOURCES=1", enable)
        self.assertIn("run code", enable)
        self.assertIn("not a sandbox", enable)
        self.assertIn("mathforge.lean_export", export)
        self.assertIn("check: true", export)
        self.assertIn("MATHFORGE_LEAN_SOURCES", error["message"])

    def test_check_is_disabled_unless_the_variable_is_exactly_1(self):
        for value in (None, "", "0", "true", "yes", " 1", "1 ", "01", "on"):
            with self.subTest(value=value), sources(value), patch("mathforge.mcp.formal.check_lean") as compile_source:
                for arguments in ({"source": TRIVIAL}, {}, {"source": 5, "timeout_seconds": 0}, [], None):
                    self.failure(CHECK, arguments, "disabled", "lean_sources_disabled")
                compile_source.assert_not_called()

    def test_the_variable_is_read_on_every_call(self):
        with patch("mathforge.mcp.formal.check_lean", return_value=REPORT) as compile_source:
            with sources("1"):
                self.assertFalse(self.call(CHECK, {"source": TRIVIAL}).is_error)
            with sources(None):
                self.failure(CHECK, {"source": TRIVIAL}, "disabled", "lean_sources_disabled")
            with sources("1"):
                self.assertFalse(self.call(CHECK, {"source": TRIVIAL}).is_error)
        self.assertEqual(compile_source.call_count, 2)

    def test_check_runs_when_enabled(self):
        with sources("1"), patch("mathforge.mcp.formal.check_lean", return_value=REPORT) as compile_source:
            response = self.call(CHECK, {"source": TRIVIAL})
            self.call(CHECK, {"source": TRIVIAL, "timeout_seconds": 300})
        self.assertFalse(response.is_error, response.payload)
        self.assertEqual(compile_source.call_args_list, [call(TRIVIAL, timeout=120.0), call(TRIVIAL, timeout=300.0)])
        self.assertEqual(response.payload["report"], as_payload(REPORT))
        self.assertEqual(set(response.payload["report"]), REPORT_KEYS)
        self.assertIsNone(response.payload["error"])

    def test_check_reports_without_error_flag(self):
        with sources("1"), patch("mathforge.mcp.formal.check_lean", return_value=FAILED):
            response = self.call(CHECK, {"source": "theorem t : True := trivia"})
        self.assertFalse(response.is_error)
        self.assertEqual(response.payload["report"]["status"], "error")
        self.assertEqual(response.payload["report"]["reason"], "compile_error")
        self.assertFalse(response.payload["report"]["proved"])

    def test_check_rejects_unsafe_source_for_real(self):
        """The real check_lean: the scan rejects the source before any toolchain is looked up."""
        with sources("1"), patch("mathforge.formal.runner.find_toolchain",
                                 side_effect=AssertionError("no toolchain lookup")):
            for source, token in (("#eval 1", "#eval"), ("run_cmd pure ()", "run_cmd"),
                                  ("open Lean in\ntheorem t : True := trivial", "Lean")):
                with self.subTest(source=source):
                    response = self.call(CHECK, {"source": source})
                    self.assertFalse(response.is_error, response.payload)
                    report = response.payload["report"]
                    self.assertEqual((report["status"], report["proved"]), ("rejected", False))
                    self.assertEqual(report["reason"], "unsafe_source:" + token)
                    self.assertEqual((report["messages"], report["theorems"], report["seconds"]), ([], [], None))

    def test_check_without_lean_is_unavailable(self):
        with sources("1"), patch("mathforge.formal.runner.find_toolchain", return_value=None):
            response = self.call(CHECK, {"source": TRIVIAL})
        self.assertFalse(response.is_error)
        self.assertEqual(response.payload["report"]["status"], "unavailable")
        self.assertEqual(response.payload["report"]["reason"], "no_toolchain")

    def test_check_input_limits(self):
        limit = formal.MAX_SOURCE_BYTES
        with sources("1"), patch("mathforge.mcp.formal.check_lean", return_value=REPORT) as compile_source:
            for arguments, field in (({"source": "a" * (limit + 1)}, "source"),
                                     ({"source": "ℤ" * (limit // 3 + 1)}, "source"),  # 3 bytes each in UTF-8
                                     ({"source": TRIVIAL, "timeout_seconds": 0}, "timeout_seconds"),
                                     ({"source": TRIVIAL, "timeout_seconds": 301}, "timeout_seconds"),
                                     ({"source": TRIVIAL, "timeout_seconds": 2.5}, "timeout_seconds"),
                                     ({"source": TRIVIAL, "timeout_seconds": False}, "timeout_seconds"),
                                     ({"source": 5}, "source"), ({"source": None}, "source"),
                                     ({}, None), ({"source": TRIVIAL, "check": True}, None), ("source", None)):
                with self.subTest(arguments=str(arguments)[:60]):
                    error = self.failure(CHECK, arguments, "invalid_input", "invalid_input", field)
                    self.assertEqual(error["next_actions"], SCHEMA_ACTIONS_CHECK)
            compile_source.assert_not_called()
            at_limit = "a" * limit
            self.assertFalse(self.call(CHECK, {"source": at_limit, "timeout_seconds": 1}).is_error)
            self.assertFalse(self.call(CHECK, {"source": "ℤ" * (limit // 3)}).is_error)
        self.assertEqual(compile_source.call_args_list, [call(at_limit, timeout=1.0),
                                                         call("ℤ" * (limit // 3), timeout=120.0)])

    def test_a_hanging_compiler_is_stopped_at_timeout_seconds(self):
        """The real check_lean with the fake compiler as the toolchain: the call returns soon after its time-out."""
        with tempfile.TemporaryDirectory(prefix="mathforge-mcp-lean-") as directory:
            toolchain = Toolchain(Path(directory), (sys.executable, str(FAKE)), (), "fake Lean")
            with sources("1"), patch("mathforge.formal.runner.find_toolchain", return_value=toolchain):
                started = time.monotonic()
                response = self.call(CHECK, {"source": "-- fake: hang\n" + TRIVIAL, "timeout_seconds": 1})
                elapsed = time.monotonic() - started
            self.assertEqual(list((Path(directory) / runner.CHECK_DIRECTORY).iterdir()), [])
        self.assertFalse(response.is_error, response.payload)
        report = response.payload["report"]
        self.assertEqual((report["status"], report["proved"], report["reason"]), ("timeout", False, "timeout"))
        self.assertGreaterEqual(report["seconds"], 1.0)
        self.assertLess(elapsed, 20.0)
        self.assertIn("did not finish within 1 seconds", report["messages"][0]["text"])

    def test_a_long_message_list_is_cut_with_a_note(self):
        messages = tuple(LeanMessage("warning", line, 2, line, 5, f"warning {line}: " + "x" * 200)
                         for line in range(1, 31))
        report = LeanReport("ok", True, "", messages, (TheoremAudit("t", (), True),), 20.0, "Lean")
        with sources("1"), patch("mathforge.mcp.formal.check_lean", return_value=report), \
                patch("mathforge.mcp.boundary.MAX_RESPONSE_BYTES", 4000):
            response = self.call(CHECK, {"source": TRIVIAL})
        self.assertFalse(response.is_error)
        self.assertLessEqual(size(response.payload), 4000)
        listed = response.payload["report"]["messages"]
        kept = len(listed) - 1
        self.assertTrue(0 < kept < 30)
        self.assertEqual(listed[:-1], as_payload(report)["messages"][:kept])
        self.assertEqual(listed[-1]["text"], f"{30 - kept} more messages were left out to keep the response within "
                                             "4000 bytes.")
        self.assertEqual(listed[-1]["severity"], "information")
        # Each message that was left out would not have fitted.
        longer = dict(response.payload, report=dict(response.payload["report"],
                                                     messages=as_payload(report)["messages"][:kept + 1] + listed[-1:]))
        self.assertGreater(size(longer), 4000)
        self.assertEqual({key: value for key, value in response.payload["report"].items() if key != "messages"},
                         {key: value for key, value in as_payload(report).items() if key != "messages"})
        two = LeanReport("ok", True, "", messages[:2], (), 20.0, "Lean")
        limit = size({"api_version": 1, "report": as_payload(two), "error": None}) - 1  # One byte too many
        with sources("1"), patch("mathforge.mcp.formal.check_lean", return_value=two), \
                patch("mathforge.mcp.boundary.MAX_RESPONSE_BYTES", limit):
            listed = self.call(CHECK, {"source": TRIVIAL}).payload["report"]["messages"]
        self.assertEqual(listed[0], as_payload(two)["messages"][0])
        self.assertEqual(listed[-1]["text"], f"1 more message was left out to keep the response within {limit} bytes.")

    def test_a_theorem_list_that_cannot_fit_is_response_too_large(self):
        theorems = tuple(TheoremAudit(f"theorem_{index}", ("propext",), True) for index in range(200))
        report = LeanReport("ok", True, "", (LeanMessage("information", 1, 0, None, None, "note"),), theorems, 20.0,
                            "Lean")
        with sources("1"), patch("mathforge.mcp.formal.check_lean", return_value=report), \
                patch("mathforge.mcp.boundary.MAX_RESPONSE_BYTES", 2000):
            error = self.failure(CHECK, {"source": TRIVIAL}, "response_too_large", "response_too_large", None,
                                 "encoding")
        self.assertEqual(error["next_actions"], ["check a smaller source, or split it into several sources"])

    def test_the_largest_report_fits_the_response_limit(self):
        """A report as large as the runner writes one: MAX_MESSAGES messages of MAX_MESSAGE_CHARS characters."""
        text = "ℤ" * runner.MAX_MESSAGE_CHARS + " […]"
        messages = tuple(LeanMessage("error", line, 0, line, 9, text) for line in range(1, runner.MAX_MESSAGES + 1))
        report = LeanReport("error", False, "compile_error", messages, (), 300.0, "Lean")
        with sources("1"), patch("mathforge.mcp.formal.check_lean", return_value=report):
            response = self.call(CHECK, {"source": TRIVIAL})
        self.assertFalse(response.is_error)
        self.assertEqual(response.payload["report"], as_payload(report))
        self.assertLessEqual(size(response.payload), boundary.MAX_RESPONSE_BYTES)


class TwoStepTests(FormalCase):
    """prepare_formal_call does everything of a call but its compile, which PendingCompile.run() does; the server
    runs the two steps under different limiters (tests/mcp/test_stdio.py, LeanToolServerTests)."""

    def test_a_call_that_does_not_compile_is_answered_by_the_first_step(self):
        gcd = self.gcd()
        mean = call_tool("mathforge.stats", {"operation": "mean", "arguments": {"data": [1, 2]}}).payload
        cases = ((None, CHECK, {"source": TRIVIAL}, "disabled"), (None, CHECK, {}, "disabled"),
                 ("1", CHECK, {"source": TRIVIAL, "timeout_seconds": 0}, "invalid_input"),
                 ("1", CHECK, {"source": 5}, "invalid_input"),
                 ("1", CHECK, {"source": "a" * (formal.MAX_SOURCE_BYTES + 1)}, "invalid_input"),
                 (None, EXPORT, {"result": UNKNOWN, "check": True}, "unknown_handle"),
                 (None, EXPORT, {"result": gcd["handle"], "check": True, "timeout_seconds": 0}, "invalid_input"),
                 (None, EXPORT, {"result": gcd["handle"], "check": "yes"}, "invalid_input"),
                 (None, EXPORT, {"result": mean["handle"], "check": True}, "not_exportable"),
                 (None, EXPORT, {"result": gcd["handle"]}, None),
                 (None, EXPORT, {"result": gcd["handle"], "check": False}, None))
        with patch("mathforge.mcp.formal.check_lean") as compile_source:
            for value, tool, arguments, code in cases:
                with self.subTest(tool=tool, arguments=str(arguments)[:80]), sources(value):
                    step = formal.prepare_formal_call(tool, arguments)
                    self.assertIsInstance(step, boundary.ToolResponse)
                    self.assertEqual(step.payload, self.call(tool, arguments).payload)
                    self.assertEqual(None if step.payload["error"] is None else step.payload["error"]["code"], code)
        compile_source.assert_not_called()

    def test_a_call_that_compiles_compiles_in_the_second_step(self):
        gcd = self.gcd()
        cases = ((CHECK, {"source": TRIVIAL, "timeout_seconds": 9}),
                 (EXPORT, {"result": gcd["handle"], "check": True, "timeout_seconds": 9}),
                 (EXPORT, {"result": gcd["result"], "check": True}))
        for tool, arguments in cases:
            with self.subTest(tool=tool, arguments=str(arguments)[:80]), sources("1"), \
                    patch("mathforge.mcp.formal.check_lean", return_value=REPORT) as compile_source:
                step = formal.prepare_formal_call(tool, arguments)
                self.assertIsInstance(step, formal.PendingCompile)
                compile_source.assert_not_called()
                timeout = arguments.get("timeout_seconds", 120)
                self.assertEqual((step.tool, step.timeout), (tool, timeout))
                response = step.run()
                compile_source.assert_called_once_with(step.source, timeout=float(timeout))
                self.assertFalse(response.is_error, response.payload)
                self.assertEqual(response.payload["report"], as_payload(REPORT))
                if tool == EXPORT:
                    self.assertEqual(step.source, response.payload["lean"]["source"])
                else:
                    self.assertEqual(step.source, TRIVIAL)
                self.assertEqual(response.payload, self.call(tool, arguments).payload)

    def test_a_compile_that_crashes_in_the_second_step_is_an_execution_error(self):
        with sources("1"), patch("mathforge.mcp.formal.check_lean", side_effect=OSError("no memory")):
            step = formal.prepare_formal_call(CHECK, {"source": TRIVIAL})
            self.assertIsInstance(step, formal.PendingCompile)
            response = step.run()
        self.assertTrue(response.is_error)
        self.assertEqual(set(response.payload), {"api_version", "report", "error"})
        self.assertIsNone(response.payload["report"])
        error = response.payload["error"]
        self.assertEqual((error["code"], error["stage"], error["field"]), ("execution_error", "compilation", None))
        self.assertIn("OSError: no memory", error["message"])


@unittest.skipUnless(LEAN_TESTS, "set MATHFORGE_LEAN_TESTS=1 to compile with the installed Lean toolchain")
class RealCompileTests(FormalCase):
    """Both tools with the installed Lean: two compiles, at the same time."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if mathforge.formal.find_toolchain() is None:
            raise AssertionError("MATHFORGE_LEAN_TESTS=1, but find_toolchain() found no Lean toolchain")
        gcd = call_tool("mathforge.ntheory", {"operation": "integer_gcd", "arguments": {"a": -12, "b": 18}})
        cls.source = "import Mathlib\n\ntheorem two_and_two : (2 : ℕ) + 2 = 4 := by norm_num\n"
        with sources("1"), concurrent.futures.ThreadPoolExecutor(2) as pool:
            exported = pool.submit(call_tool, EXPORT, {"result": gcd.payload["handle"], "check": True,
                                                       "timeout_seconds": 300})
            checked = pool.submit(call_tool, CHECK, {"source": cls.source, "timeout_seconds": 300})
            cls.exported, cls.checked = exported.result(), checked.result()

    def test_export_with_check_is_proved(self):
        self.assertFalse(self.exported.is_error, self.exported.payload)
        report = self.exported.payload["report"]
        self.assertEqual((report["status"], report["proved"], report["reason"]), ("ok", True, ""), report)
        self.assertEqual(report["toolchain"], "Lean 4.36.0, Mathlib v4.36.0")
        names = [item["name"] for item in self.exported.payload["lean"]["theorems"]]
        self.assertEqual([audit["name"] for audit in report["theorems"]], sorted(names))
        self.assertTrue(all(audit["proved"] for audit in report["theorems"]))
        self.assertIn("Int.gcd (-12) 18 = 6", self.exported.payload["lean"]["source"])

    def test_check_of_a_source_is_proved(self):
        self.assertFalse(self.checked.is_error, self.checked.payload)
        report = self.checked.payload["report"]
        self.assertEqual((report["status"], report["proved"], report["reason"]), ("ok", True, ""), report)
        self.assertEqual([audit["name"] for audit in report["theorems"]], ["two_and_two"])
        self.assertIsInstance(report["seconds"], float)


if __name__ == "__main__":
    unittest.main()
