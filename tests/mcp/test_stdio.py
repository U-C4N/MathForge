"""Exercise the actual official SDK against a spawned MathForge stdio server, and against one in this process.

The in-process server (LeanToolServerTests) fakes the Lean compile, so that the tests can hold a compile open and see
what the server does meanwhile; everything else talks to a real subprocess over stdio.
"""

import asyncio
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest
from unittest.mock import patch

import mathforge as mf
from mathforge.capabilities import area_tools, formal_tools
from mathforge.mcp.boundary import _FIELDS
from mathforge.mcp.schemas import (capabilities_schema, catalog_schema, input_schemas, lean_check_schema,
                                   lean_export_schema, output_schema)


try:
    MCP_AVAILABLE = metadata.version("mcp").split(".")[0] == "2"
except metadata.PackageNotFoundError:
    MCP_AVAILABLE = False


@unittest.skipUnless(MCP_AVAILABLE, "Optional MCP SDK v2 is not installed")
class StdioTests(unittest.TestCase):
    def test_real_stdio_round_trip(self):
        asyncio.run(self._round_trip())

    async def _round_trip(self):
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters

        env = dict(os.environ, PYTHONPATH=str(Path(mf.__file__).resolve().parent.parent))
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "mathforge.mcp"], env=env)
        async with Client(parameters, read_timeout_seconds=30) as client:
            listed = await client.list_tools()
            tools = {tool.name: tool for tool in listed.tools}
            # The 30 v0.7 tools lead, unchanged; the area tools with operations, the catalog and the two Lean tools
            # follow.
            areas = area_tools()
            self.assertEqual(list(tools), ["mathforge." + name for name in _FIELDS] + areas + ["mathforge.catalog"]
                             + formal_tools())
            self.assertTrue({"mathforge.limit", "mathforge.analyze_function"} <= set(tools))
            self.assertTrue({"mathforge.parse_function", "mathforge.compute"} <= set(tools))
            self.assertTrue(all(tool.output_schema is not None for tool in listed.tools))
            schemas = input_schemas()
            for name, tool in tools.items():
                self.assertEqual(tool.input_schema, schemas[name])
                self.assertEqual(tool.output_schema, {"mathforge.capabilities": capabilities_schema(),
                                                      "mathforge.catalog": catalog_schema(),
                                                      "mathforge.lean_export": lean_export_schema(),
                                                      "mathforge.lean_check": lean_check_schema()}.get(name, output_schema()))
            capabilities = await client.call_tool("mathforge.capabilities", {})
            self.assertFalse(capabilities.is_error)
            self.assertEqual(capabilities.structured_content["transports"], ["stdio"])
            invalid_capabilities = await client.call_tool("mathforge.capabilities", {"unexpected": True})
            self.assertTrue(invalid_capabilities.is_error)
            uid = "72f494cc-f9cd-4f81-abfa-748d75509f6e"
            solved = await client.call_tool("mathforge.solve", {"problem": "x^2-2=0", "symbol_ids": {"x": uid}})
            self.assertFalse(solved.is_error)
            payload = solved.structured_content
            self.assertEqual(json.loads(solved.content[0].text), payload)
            x = mf.Symbol("x", uid=uid)
            self.assertEqual(payload["result"], mf.to_data(mf.solve(mf.Eq(x**2-2, 0), for_=x)))
            checked = await client.call_tool("mathforge.verify", {"result": payload["result"]})
            self.assertFalse(checked.is_error)
            self.assertTrue(mf.from_data(checked.structured_content["result"]).verified)
            cases = {
                "solve_system": {"equations": ["x+y=3", "x-y=1"], "variables": ["x", "y"]},
                "real_roots": {"expression": "x^3-x"},
                "differentiate": {"expression": "x^3", "order": 2},
                "expand_multivariate": {"expression": "(x+y)^3", "variables": ["x", "y"]},
                "partial_diff": {"expression": "x^3*y", "variables": ["x", "y"], "variable": "x", "order": 2},
                "gradient": {"expression": "x^2*y", "variables": ["y", "x"]},
                "jacobian": {"expressions": ["x*y", "x^2+y^2"], "variables": ["y", "x"]},
                "hessian": {"expression": "x^2*y", "variables": ["x", "y"]},
                "integrate": {"expression": "x^2", "lower": "0", "upper": "1"},
                "limit": {"expression": "(x^2-1)/(x-1)", "point": "1"},
                "analyze_function": {"expression": "x^2"},
                "det": {"rows": [["1", "2"], ["3", "4"]]},
                "rref": {"rows": [], "ncols": 3},
                "factor": {"expression": "x^4-1"},
                "resultant": {"f": "x^2-2", "g": "x-1"},
                "discriminant": {"expression": "x^2-2"},
                "algebraic": {"expression": "sqrt(2)+sqrt(3)"},
                "algebraic_div": {"left": "1", "right": "sqrt(2)"},
                "algebraic_pow": {"base": "sqrt(2)", "n": -2},
                "minimal_polynomial": {"expression": "sqrt(2)"},
                "evaluate_algebraic": {"expression": "x^2", "variables": ["x"], "bindings": {"x": "sqrt(2)"}},
                "apart": {"expression": "(2*x+3)/(x+1)^2"},
                "extrema_values": {"expression": "x^2"},
                "charpoly": {"rows": [["1", "2"], ["3", "4"]]},
                "real_eigenvalues": {"rows": [["0", "2"], ["1", "0"]]},
            }
            for tool, arguments in cases.items():
                response = await client.call_tool("mathforge." + tool, arguments)
                self.assertFalse(response.is_error, response)
                self.assertTrue(mf.verify(mf.from_data(response.structured_content["result"])).verified)
                if tool in ("limit", "analyze_function"):
                    self.assertEqual(response.structured_content["result"]["version"], 3)
                    self.assertTrue(response.structured_content["text"])
                    self.assertTrue(response.structured_content["latex"])
                    checked_new = await client.call_tool("mathforge.verify", {"result": response.structured_content["result"]})
                    self.assertFalse(checked_new.is_error)
                    self.assertTrue(mf.from_data(checked_new.structured_content["result"]).verified)
            parsed = await client.call_tool("mathforge.parse_function", {
                "text": "log(x)+sin(x)", "variables": ["x"], "symbol_ids": {"x": uid}})
            self.assertFalse(parsed.is_error, parsed)
            function = mf.from_data(parsed.structured_content["result"])
            self.assertEqual(function.variables, (x,))
            self.assertIs(function.contains({x: -1}), mf.Truth.FALSE)
            self.assertEqual(parsed.structured_content["result"]["version"], 5)
            computed = await client.call_tool("mathforge.compute", {
                "operation": "function_differentiate", "arguments": {
                    "expression": mf.to_data(function), "variable": mf.to_data(x), "n": mf.to_data(1)}})
            self.assertFalse(computed.is_error, computed)
            self.assertEqual(json.loads(computed.content[0].text), computed.structured_content)
            computed_result = mf.from_data(computed.structured_content["result"])
            self.assertTrue(mf.verify(computed_result).verified)
            checked_v5 = await client.call_tool("mathforge.verify", {"result": computed.structured_content["result"]})
            self.assertFalse(checked_v5.is_error)
            self.assertTrue(mf.from_data(checked_v5.structured_content["result"]).verified)
            probability = await client.call_tool("mathforge.compute", {
                "operation": "bernoulli", "arguments": {"p": mf.to_data(mf.Rational(1, 3))}})
            self.assertFalse(probability.is_error, probability)
            distribution = mf.from_data(probability.structured_content["result"]).value
            expectation = await client.call_tool("mathforge.compute", {
                "operation": "expectation", "arguments": {"distribution": mf.to_data(distribution)}})
            self.assertFalse(expectation.is_error, expectation)
            self.assertEqual(mf.from_data(expectation.structured_content["result"]).value, mf.Rational(1, 3))
            unresolved = await client.call_tool("mathforge.compute", {
                "operation": "function_antiderivative", "arguments": {
                    "expression": mf.to_data(mf.parse_function("exp(x*x)", symbols={"x": x})),
                    "variable": mf.to_data(x)}})
            self.assertFalse(unresolved.is_error, unresolved)
            deferred = mf.from_data(unresolved.structured_content["result"])
            self.assertIs(deferred.outcome, mf.Outcome.NO_CONCLUSION)
            self.assertIsNone(deferred.value)
            self.assertIsInstance(deferred.deferred, mf.UnevaluatedIntegral)
            checked_deferred = await client.call_tool("mathforge.verify", {"result": unresolved.structured_content["result"]})
            self.assertFalse(checked_deferred.is_error)
            deferred_report = mf.from_data(checked_deferred.structured_content["result"])
            self.assertFalse(deferred_report.verified)
            self.assertFalse(any(check.status is mf.CheckStatus.FAILED for check in deferred_report.checks))
            bad_operation = await client.call_tool("mathforge.compute", {"operation": "__import__", "arguments": {}})
            self.assertTrue(bad_operation.is_error)
            # An area tool runs the v6 pilot from friendly JSON; the client checks each payload's output schema.
            fraction = await client.call_tool("mathforge.ntheory", {
                "operation": "continued_fraction", "arguments": {"value": "415/93"}})
            self.assertFalse(fraction.is_error, fraction)
            self.assertEqual(json.loads(fraction.content[0].text), fraction.structured_content)
            self.assertEqual(fraction.structured_content["result"]["version"], 6)
            self.assertIn("[4; 2, 6, 7]", fraction.structured_content["text"])
            self.assertEqual(mf.from_data(fraction.structured_content["result"]).value.terms, (4, 2, 6, 7))
            checked_v6 = await client.call_tool("mathforge.verify", {"result": fraction.structured_content["result"]})
            self.assertFalse(checked_v6.is_error)
            self.assertTrue(mf.from_data(checked_v6.structured_content["result"]).verified)
            typed = await client.call_tool("mathforge.analysis", {
                "operation": "function_differentiate", "symbol_ids": {"x": uid},
                "arguments": {"expression": {"text": "log(x)+sin(x)", "variables": ["x"]}, "variable": "x"}})
            self.assertFalse(typed.is_error, typed)
            self.assertEqual(typed.structured_content["result"], computed.structured_content["result"])
            inexact = await client.call_tool("mathforge.ntheory", {
                "operation": "integer_gcd", "arguments": {"a": 0.5, "b": 2}})
            self.assertTrue(inexact.is_error)
            self.assertEqual(inexact.structured_content["error"]["field"], "arguments.a")
            catalog = await client.call_tool("mathforge.catalog", {"query": "continued"})
            self.assertFalse(catalog.is_error, catalog)
            entry, = (entry for entry in catalog.structured_content["operations"] if entry["name"] == "continued_fraction")
            self.assertEqual(entry["tool"], "mathforge.ntheory")
            absent_limit = await client.call_tool("mathforge.limit", {"expression": "1/x", "point": "0"})
            self.assertFalse(absent_limit.is_error)
            absent_result = mf.from_data(absent_limit.structured_content["result"])
            self.assertEqual(absent_result.outcome, mf.Outcome.VALUE)
            self.assertEqual(absent_result.value.kind, "does_not_exist")
            directed = await client.call_tool("mathforge.limit", {"expression": "1/x", "point": "0", "side": "left"})
            self.assertFalse(directed.is_error)
            self.assertEqual(mf.from_data(directed.structured_content["result"]).value.kind, "negative_infinity")
            infinite = await client.call_tool("mathforge.limit", {"expression": "x", "point": "+inf"})
            self.assertFalse(infinite.is_error)
            self.assertEqual(mf.from_data(infinite.structured_content["result"]).value.kind, "positive_infinity")
            invalid_direction = await client.call_tool("mathforge.limit", {"expression": "x", "point": "+inf", "side": "left"})
            self.assertTrue(invalid_direction.is_error)
            self.assertEqual(invalid_direction.structured_content["error"]["code"], "invalid_input")
            invalid_point = await client.call_tool("mathforge.limit", {"expression": "x", "point": 0.1})
            self.assertTrue(invalid_point.is_error)
            empty = await client.call_tool("mathforge.solve", {"problem": "(x^2-1)/(x-1)=2"})
            self.assertFalse(empty.is_error)
            self.assertEqual(mf.from_data(empty.structured_content["result"]).outcome, mf.Outcome.NO_SOLUTION)
            bad = await client.call_tool("mathforge.solve", {"problem": "x + = 0"})
            self.assertTrue(bad.is_error)
            self.assertEqual(bad.structured_content["error"]["stage"], "parsing")
            invalid = await client.call_tool("mathforge.det", {"rows": [[0.1]]})
            self.assertTrue(invalid.is_error)
            # Decode a returned root and pass its canonical scalar envelope to
            # subsequent calls; displayed RootOf text is never executable input.
            roots = await client.call_tool("mathforge.real_roots", {"expression": "x^3-2"})
            root = mf.from_data(roots.structured_content["result"]).value[0].root
            root_envelope = mf.to_data(root)
            cubed = await client.call_tool("mathforge.algebraic_pow", {"base": root_envelope, "n": 3})
            self.assertFalse(cubed.is_error, cubed)
            self.assertEqual(mf.from_data(cubed.structured_content["result"]).value, mf.Rational(2))
            exact_limit = await client.call_tool("mathforge.limit", {"expression": "x^3", "point": root_envelope})
            self.assertFalse(exact_limit.is_error, exact_limit)
            self.assertEqual(mf.from_data(exact_limit.structured_content["result"]).value.value, mf.Rational(2))
            exact_integral = await client.call_tool("mathforge.integrate", {"expression": "x", "lower": "0", "upper": "sqrt(2)"})
            self.assertFalse(exact_integral.is_error, exact_integral)
            self.assertEqual(mf.from_data(exact_integral.structured_content["result"]).value, mf.Rational(1))
            invalid_operand = await client.call_tool("mathforge.algebraic", {"expression": roots.structured_content["result"]})
            self.assertTrue(invalid_operand.is_error)
            exhausted = await client.call_tool("mathforge.factor", {"expression": "x^4-1", "limits": {"max_work": 1}})
            self.assertTrue(exhausted.is_error)
            self.assertEqual(exhausted.structured_content["error"]["code"], "resource_limit_exceeded")
            # A rejected call must not poison the long-lived subprocess.
            again = await client.call_tool("mathforge.det", {"rows": []})
            self.assertFalse(again.is_error)

    def test_lean_tools_over_stdio(self):
        asyncio.run(self._lean_tools())

    async def _lean_tools(self):
        from mcp import Client
        from mcp.client.stdio import StdioServerParameters

        env = dict(os.environ, PYTHONPATH=str(Path(mf.__file__).resolve().parent.parent))
        env.pop("MATHFORGE_LEAN_SOURCES", None)  # lean_check is off unless the server's environment turns it on.
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "mathforge.mcp"], env=env)
        async with Client(parameters, read_timeout_seconds=60) as client:
            await client.list_tools()  # The client validates structured content against the output schemas.
            gcd = await client.call_tool("mathforge.ntheory", {"operation": "integer_gcd",
                                                               "arguments": {"a": 12, "b": 18}})
            exported = await client.call_tool("mathforge.lean_export", {"result": gcd.structured_content["handle"]})
            self.assertFalse(exported.is_error, exported)
            self.assertEqual(json.loads(exported.content[0].text), exported.structured_content)
            self.assertIn("Int.gcd 12 18 = 6", exported.structured_content["lean"]["source"])
            self.assertIsNone(exported.structured_content["report"])
            mean = await client.call_tool("mathforge.stats", {"operation": "mean", "arguments": {"data": [1, 2]}})
            refused = await client.call_tool("mathforge.lean_export", {"result": mean.structured_content["handle"]})
            self.assertTrue(refused.is_error)
            error = refused.structured_content["error"]
            self.assertEqual((error["code"], error["reason"]), ("not_exportable", "unsupported_operation"))
            disabled = await client.call_tool("mathforge.lean_check", {"source": "theorem t : True := trivial"})
            self.assertTrue(disabled.is_error)
            error = disabled.structured_content["error"]
            self.assertEqual((error["code"], error["reason"]), ("disabled", "lean_sources_disabled"))
        parameters = StdioServerParameters(command=sys.executable, args=["-m", "mathforge.mcp"],
                                           env=dict(env, MATHFORGE_LEAN_SOURCES="1"))
        async with Client(parameters, read_timeout_seconds=60) as client:
            await client.list_tools()
            rejected = await client.call_tool("mathforge.lean_check", {"source": "#eval 1"})
            self.assertFalse(rejected.is_error, rejected)  # A rejected source is a report, not an error.
            report = rejected.structured_content["report"]
            self.assertEqual((report["status"], report["proved"], report["reason"]),
                             ("rejected", False, "unsafe_source:#eval"))

    def test_no_http_or_other_command_line_modes(self):
        env = dict(os.environ, PYTHONPATH=str(Path(mf.__file__).resolve().parent.parent))
        process = subprocess.run([sys.executable, "-m", "mathforge.mcp", "--http"],
                                 env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(process.returncode, 2)
        self.assertEqual(process.stdout, "")
        self.assertIn("stdio only", process.stderr)


@unittest.skipUnless(MCP_AVAILABLE, "Optional MCP SDK v2 is not installed")
class LeanToolServerTests(unittest.TestCase):
    def setUp(self):
        from mathforge.formal.runner import LeanReport

        self.report = LeanReport("ok", True, "", (), (), 1.0, "fake Lean")
        self.lock, self.entered, self.release = threading.Lock(), threading.Semaphore(0), threading.Event()
        self.active, self.most, self.compiled = [0], [0], []

    def compile_source(self, source, *, timeout):
        """The fake check_lean: it counts the compiles that are open and holds each until self.release is set."""
        with self.lock:
            self.active[0] += 1
            self.most[0] = max(self.most[0], self.active[0])
            self.compiled.append(source)
        self.entered.release()
        try:
            self.release.wait(60)
            return self.report
        finally:
            with self.lock:
                self.active[0] -= 1

    def test_a_compile_holds_up_neither_the_protocol_loop_nor_the_computation_tools(self):
        """While a compile is open, the server answers a computation tool and an export that does not compile, and
        a second compile waits its turn."""
        asyncio.run(self._compile_meanwhile())

    def test_a_call_that_does_not_compile_never_waits_for_a_compile(self):
        """While a compile is open, a Lean tool's call that is disabled, invalid or refused answers at once: only the
        compile itself waits for the worker of the compiles."""
        asyncio.run(self._no_compile_meanwhile())

    async def _compile_meanwhile(self):
        from mcp import Client
        from mathforge.mcp.server import create_server

        gcd = {"operation": "integer_gcd", "arguments": {"a": 12, "b": 18}}
        with patch("mathforge.mcp.formal.check_lean", side_effect=self.compile_source):
            async with Client(create_server(), mode="legacy", read_timeout_seconds=60) as client:
                await client.list_tools()
                first = await client.call_tool("mathforge.ntheory", gcd)
                arguments = {"result": first.structured_content["handle"], "check": True}
                compiles = [asyncio.create_task(client.call_tool("mathforge.lean_export", arguments))
                            for _ in range(2)]
                try:
                    self.assertTrue(await asyncio.to_thread(self.entered.acquire, timeout=60))  # A compile is open.
                    again = await asyncio.wait_for(client.call_tool("mathforge.ntheory", gcd), 30)
                    self.assertFalse(again.is_error, again)
                    self.assertEqual(again.structured_content["result"], first.structured_content["result"])
                    export = await asyncio.wait_for(client.call_tool(
                        "mathforge.lean_export", {"result": first.structured_content["handle"]}), 30)
                    self.assertFalse(export.is_error, export)
                    self.assertIsNone(export.structured_content["report"])
                    self.assertFalse(any(task.done() for task in compiles))
                    # The second one waits.
                    self.assertFalse(await asyncio.to_thread(self.entered.acquire, timeout=0.5))
                finally:
                    self.release.set()
                results = await asyncio.wait_for(asyncio.gather(*compiles), 60)
        self.assertEqual(self.most[0], 1)
        for result in results:
            self.assertFalse(result.is_error, result)
            self.assertTrue(result.structured_content["report"]["proved"])

    async def _no_compile_meanwhile(self):
        from mcp import Client
        from mathforge.mcp.server import create_server

        gcd = {"operation": "integer_gcd", "arguments": {"a": 12, "b": 18}}
        mean = {"operation": "mean", "arguments": {"data": [1, 2]}}
        unknown = "mf:sha256:" + "0" * 64
        with patch("mathforge.mcp.formal.check_lean", side_effect=self.compile_source), patch.dict(os.environ):
            os.environ.pop("MATHFORGE_LEAN_SOURCES", None)
            async with Client(create_server(), mode="legacy", read_timeout_seconds=60) as client:
                await client.list_tools()
                first = await client.call_tool("mathforge.ntheory", gcd)
                handle = first.structured_content["handle"]
                refused = (await client.call_tool("mathforge.stats", mean)).structured_content["handle"]
                held = asyncio.create_task(client.call_tool("mathforge.lean_export", {"result": handle, "check": True}))
                try:
                    self.assertTrue(await asyncio.to_thread(self.entered.acquire, timeout=60))  # A compile is open.
                    calls = [
                        ("mathforge.lean_check", {"source": "theorem t : True := trivial"}, "disabled"),
                        ("mathforge.lean_export", {"result": unknown, "check": True}, "unknown_handle"),
                        ("mathforge.lean_export", {"result": handle, "check": True, "timeout_seconds": 0},
                         "invalid_input"),
                        ("mathforge.lean_export", {"result": refused, "check": True}, "not_exportable")]
                    for tool, arguments, code in calls:
                        with self.subTest(tool=tool, code=code):
                            reply = await asyncio.wait_for(client.call_tool(tool, arguments), 30)
                            self.assertTrue(reply.is_error, reply)
                            self.assertEqual(reply.structured_content["error"]["code"], code)
                    os.environ["MATHFORGE_LEAN_SOURCES"] = "1"
                    for arguments in ({"source": "x", "timeout_seconds": 0}, {"source": 5}, {}):
                        with self.subTest(arguments=arguments):
                            reply = await asyncio.wait_for(client.call_tool("mathforge.lean_check", arguments), 30)
                            self.assertTrue(reply.is_error, reply)
                            self.assertEqual(reply.structured_content["error"]["code"], "invalid_input")
                    self.assertFalse(held.done())
                    # A call that does compile still waits for the open one.
                    waiting = asyncio.create_task(client.call_tool("mathforge.lean_check", {"source": "theorem u"}))
                    self.assertFalse(await asyncio.to_thread(self.entered.acquire, timeout=0.5))
                    self.assertFalse(waiting.done())
                finally:
                    self.release.set()
                results = await asyncio.wait_for(asyncio.gather(held, waiting), 60)
        self.assertEqual(self.most[0], 1)
        self.assertEqual(len(self.compiled), 2)
        self.assertEqual(self.compiled[1], "theorem u")
        for result in results:
            self.assertFalse(result.is_error, result)
            self.assertTrue(result.structured_content["report"]["proved"])


if __name__ == "__main__":
    unittest.main()
