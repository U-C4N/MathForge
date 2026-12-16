"""The two MCP tools of the Lean bridge (new in v0.10): mathforge.lean_export and mathforge.lean_check.

mathforge.lean_export takes a result, as the handle of an earlier response or as its whole Result document, and writes
it as Lean theorems with mathforge.formal.to_lean, which verifies the result again on the server first; with check:
true it also compiles the document with mathforge.formal.check_lean. A handle resolves as in mcp.boundary: it names a
document of this process's store (or the call fails with unknown_handle), and the request, with the handle replaced by
that document, stays within the request byte limit. Unlike an area tool argument, the handle of a Result stands for
the whole Result here, since its request is what the theorems state. lean_export is always enabled: MathForge's own
exporters write its source, and the only text of the caller that reaches it is the names of symbols, which
lean_variable_names filters.

mathforge.lean_check compiles a Lean source that the client wrote, but only when the server's environment sets
MATHFORGE_LEAN_SOURCES to exactly "1", read on every call. Compiling Lean runs code at compile time, and the runner's
word scan rejects the routes that are known but is no sandbox; so otherwise the call neither scans nor compiles and
answers with the error "disabled", reason lean_sources_disabled, whose next actions say how to enable it, what that
risks, and that mathforge.lean_export with check: true covers MathForge results.

A response is {"api_version": 1, "lean": ..., "report": ..., "error": ...} for lean_export and {"api_version": 1,
"report": ..., "error": ...} for lean_check. "lean" holds the document: its source, operation and imports and, for
each theorem, its name, what it proves and what the result claims beyond it (not_proved). "report" holds the compile
report, or null when nothing was compiled. A compile that does not prove, a rejected source, a time-out and a machine
without Lean are reports, not errors, as a FAILED report of mathforge.verify is. An error object has the eight keys of
mcp.boundary, and the other keys are null; a result that to_lean refuses is the error not_exportable, stage export,
whose reason is the NotExportable reason (for unsupported_operation, its first next action lists the operations that
have an exporter).

mathforge.formal is imported by the first call that needs it, through check_lean, to_lean and exportable_operations
below, which the tests patch: importing mathforge, describing or listing the tools and starting the server never load
it.

Responses stay within boundary.MAX_RESPONSE_BYTES, measured as boundary._response measures them. A document's source
is at most 262144 bytes of UTF-8 and is never cut. When a report's messages would exceed the limit, the last ones are
left out (the runner lists errors first, then warnings, then information) and a final information message says how
many; a response that exceeds the limit without any message is the error response_too_large, as for every other tool.

A compile blocks its caller for at most timeout_seconds, after which the runner stops the compiler's process tree; the
first compile of a process also asks lake for the toolchain once, which the runner bounds at 120 seconds. So that
neither the protocol loop nor a call that does not compile waits for a compile, the server runs a call of these tools
in two steps: prepare_formal_call does everything but the compile (the enable check, the arguments, the handle, the
decoding and the export) as the server runs every other tool's call, and when the call compiles it returns a
PendingCompile, whose run() the server calls in a worker thread of the compiles, one compile at a time.
call_formal_tool does both steps in its caller's thread.
"""

from __future__ import annotations

import json
import os
from typing import Any

from ..capabilities import FORMAL_TOOLS
from ..errors import MathForgeError
from ..limits import ComputationLimits, DecodeLimits, computation
from ..serialization import from_data
from . import boundary, handles
from .boundary import InputError, ToolResponse, _error

EXPORT_TOOL, CHECK_TOOL = FORMAL_TOOLS
SOURCES_VARIABLE = "MATHFORGE_LEAN_SOURCES"
MAX_SOURCE_BYTES = 262_144  # mathforge.formal.runner.MAX_SOURCE_BYTES, which this module does not import
MIN_TIMEOUT, MAX_TIMEOUT, DEFAULT_TIMEOUT = 1, 300, 120  # timeout_seconds
STATUSES = ("ok", "error", "rejected", "unavailable", "timeout")  # mathforge.formal.runner.STATUSES
SEVERITIES = ("error", "warning", "information")
_FIELDS = {EXPORT_TOOL: ({"result"}, {"result", "check", "timeout_seconds"}),
           CHECK_TOOL: ({"source"}, {"source", "timeout_seconds"})}
_DISABLED = ("mathforge.lean_check is disabled: compiling a Lean source runs code on the server's machine while Lean "
             "compiles, so it runs only when the server's environment sets MATHFORGE_LEAN_SOURCES=1")

# What an agent may try next, for each reason of these tools; a reason absent here keeps mcp.boundary's suggestions.
_TIMEOUT = "timeout_seconds is an integer from 1 through 300"
NEXT_ACTIONS: dict[str, dict[str, tuple[str, ...]]] = {
    EXPORT_TOOL: {
        "invalid_input": ("check the arguments against this tool's input schema: result is the handle of an earlier "
                          "response or its whole Result document, check is true or false, and " + _TIMEOUT,),
        "unknown_handle": ("repeat the call that returned this handle and pass the handle of its new response instead",
                           "or send the \"result\" of that response in full, exactly as it was returned"),
        "invalid_document": ("send the \"result\" of an earlier response exactly as it was returned, or that "
                             "response's handle",),
        "response_too_large": ("export a result with smaller numbers or fewer terms",),
        "not_verified": ("send the \"result\" of an earlier response exactly as it was returned, or its handle: "
                         "mathforge.verify does not verify this Result, so it states nothing to prove",
                         "call mathforge.verify with this Result to see which check fails"),
        "no_value": ("export a Result that has a value: a failed or deferred Result states nothing to prove",),
        "no_request": ("export a Result that an operation returned: its request names the operation and its "
                       "arguments",),
        "not_a_result": ("pass the handle of a response whose result is a Result, or that Result document in full; "
                         "mathforge.parse_function and mathforge.verify return no Result",),
        "out_of_scope": ("the Lean statement of this operation does not cover this input or value, as \"message\" "
                         "says; the result itself stays verified by MathForge's own checker",),
        "too_large": ("export a result with smaller numbers or fewer terms: the size limits of the Lean export are "
                      "fixed",),
    },
    CHECK_TOOL: {
        "invalid_input": ("check the arguments against this tool's input schema: source is a Lean 4 source of at most "
                          f"{MAX_SOURCE_BYTES} bytes in UTF-8, and " + _TIMEOUT,),
        "response_too_large": ("check a smaller source, or split it into several sources",),
        "lean_sources_disabled": (
            "to compile Lean sources that a client writes, restart the server with the environment variable "
            "MATHFORGE_LEAN_SOURCES=1, for example in the env of its MCP client configuration; this lets every client "
            "of the server compile sources, and Lean can run code on that machine while it compiles: the security scan "
            "rejects the known ways, but it is not a sandbox",
            "to have Lean check a MathForge result, call mathforge.lean_export with the result's handle and check: "
            "true; it is always enabled, since MathForge writes that Lean source itself"),
    },
}


def sources_enabled() -> bool:
    """Whether lean_check may compile: MATHFORGE_LEAN_SOURCES is exactly "1" now."""
    return os.environ.get(SOURCES_VARIABLE) == "1"


def to_lean(result: Any) -> Any:
    """mathforge.formal.to_lean(result), verifying the result; mathforge.formal is imported here, on first use."""
    from ..formal import to_lean as export
    return export(result, verify=True)


def check_lean(source: str, *, timeout: float) -> Any:
    """mathforge.formal.check_lean(source, timeout=timeout) in the default workspace, imported on first use."""
    from ..formal import check_lean as compile_source
    return compile_source(source, timeout=timeout)


def exportable_operations() -> tuple[str, ...]:
    """mathforge.formal.exportable_operations(), imported on first use."""
    from ..formal import exportable_operations as operations
    return operations()


def _size(payload: Any) -> int:
    """The size of a JSON document as boundary._response measures a response."""
    return len(json.dumps(payload, ensure_ascii=True, allow_nan=False).encode("utf-8"))


def _failure(tool: str, exc: Exception, stage: str, field: str | None) -> dict[str, Any]:
    """The error object of mcp.boundary, with this tool's next actions where it has its own."""
    error = _error(exc, stage, field, tool=tool)
    reason = error["reason"]
    if reason == "unsupported_operation" and error["code"] == "not_exportable":
        actions: tuple[str, ...] | None = (
            "export a result of an operation that has a Lean exporter: " + ", ".join(exportable_operations()),
            "call mathforge.catalog with one of these names as query to find the tool that runs it")
    else:
        actions = NEXT_ACTIONS[tool].get(reason)
    if actions is not None:
        error["next_actions"] = list(actions)
    return error


def _error_response(tool: str, error: dict[str, Any]) -> ToolResponse:
    body: dict[str, Any] = {"api_version": 1}
    body.update(dict.fromkeys(("lean", "report") if tool == EXPORT_TOOL else ("report",)))
    body["error"] = error
    return ToolResponse(body, True)


def _document(document: Any) -> dict[str, Any]:
    """The JSON form of a LeanDocument."""
    return {"source": document.source(), "operation": document.operation, "imports": list(document.imports),
            "theorems": [{"name": item.name, "proves": item.proves, "not_proved": list(item.not_proved)}
                         for item in document.theorems]}


def _report(report: Any) -> dict[str, Any]:
    """The JSON form of a LeanReport."""
    return {"status": report.status, "proved": report.proved, "reason": report.reason,
            "messages": [{"severity": message.severity, "line": message.line, "column": message.column,
                          "end_line": message.end_line, "end_column": message.end_column, "text": message.text}
                         for message in report.messages],
            "theorems": [{"name": audit.name, "axioms": list(audit.axioms), "proved": audit.proved}
                         for audit in report.theorems],
            "seconds": report.seconds, "toolchain": report.toolchain}


def _omitted(count: int, limit: int) -> dict[str, Any]:
    """The message that stands for the messages left out; like the runner's own notes it stands at the start."""
    what = "1 more message was" if count == 1 else f"{count} more messages were"
    return {"severity": "information", "line": 1, "column": 0, "end_line": None, "end_column": None,
            "text": f"{what} left out to keep the response within {limit} bytes."}


def _respond(tool: str, body: dict[str, Any]) -> ToolResponse:
    """A successful response within the response byte limit; see the module's documentation."""
    payload = {"api_version": 1, **body, "error": None}
    limit = boundary.MAX_RESPONSE_BYTES
    if _size(payload) <= limit:
        return ToolResponse(payload)
    report = payload.get("report")
    if report is not None and report["messages"]:
        messages = report["messages"]
        report["messages"] = []
        base = _size(payload)  # With an empty list; each element adds its size and, after the first, ", ".
        sizes = [_size(message) for message in messages]
        kept, used = None, 0
        for count in range(len(messages)):  # count messages kept, then the note
            note = _omitted(len(messages) - count, limit)
            if base + used + _size(note) + 2 * count <= limit:
                kept = count
            used += sizes[count]
        if kept is not None:
            report["messages"] = messages[:kept] + [_omitted(len(messages) - kept, limit)]
            if _size(payload) <= limit:
                return ToolResponse(payload)
    error = _failure(tool, InputError("The full response exceeds the response byte limit; no truncated Lean source "
                                      "or theorem list was returned.", code="response_too_large"), "encoding", None)
    return _error_response(tool, error)


class PendingCompile:
    """A call of a Lean tool that has passed every check and needs only its compile.

    prepare_formal_call returns one in place of a response when the call compiles: the source, the timeout and the
    body of the response so far ({"lean": ...} for lean_export). run() compiles and returns the response, which is
    the one call_formal_tool returns for the same call.
    """

    __slots__ = ("tool", "source", "timeout", "body")

    def __init__(self, tool: str, source: str, timeout: int, body: dict[str, Any]) -> None:
        self.tool, self.source, self.timeout, self.body = tool, source, timeout, body

    def run(self) -> ToolResponse:
        """Compile the source and return the tool's response; a compile that crashes is an execution_error."""
        try:
            return _respond(self.tool, dict(self.body, report=_report(_compile(self.source, self.timeout))))
        except boundary._FAILURES as exc:
            return _error_response(self.tool, _failure(self.tool, exc, "compilation", None))


def call_formal_tool(name: str, arguments: Any) -> ToolResponse:
    """One call of mathforge.lean_export or mathforge.lean_check; an error keeps the tool's payload shape."""
    step = prepare_formal_call(name, arguments)
    return step.run() if isinstance(step, PendingCompile) else step


def prepare_formal_call(name: str, arguments: Any) -> ToolResponse | PendingCompile:
    """Everything of one call but its compile: the response, or the PendingCompile whose run() returns it.

    The checks of the arguments, the enable check of lean_check, the handle, the decoding and the export happen
    here, so a call that is disabled, invalid or refused, or that does not ask for a compile, returns its response
    without one; check_lean is called by PendingCompile.run() only.
    """
    stage, field = "input", None
    try:
        if name == CHECK_TOOL and not sources_enabled():  # Read on every call; nothing else is looked at.
            raise InputError(_DISABLED, code="disabled", reason="lean_sources_disabled")
        required, allowed = _FIELDS[name]
        if type(arguments) is not dict or not required <= set(arguments) or set(arguments) - allowed:
            raise InputError(f"Expected required fields {sorted(required)} and optional fields "
                             f"{sorted(allowed - required)}")
        request_bytes = _size(arguments)
        if request_bytes > boundary.MAX_REQUEST_BYTES:
            raise InputError("Request exceeds the byte limit", code="resource_limit_exceeded", fixed=True)
        timeout = arguments.get("timeout_seconds", DEFAULT_TIMEOUT)
        if type(timeout) is not int or not MIN_TIMEOUT <= timeout <= MAX_TIMEOUT:
            raise InputError(f"timeout_seconds must be an integer from {MIN_TIMEOUT} through {MAX_TIMEOUT}",
                             field="timeout_seconds")
        if name == CHECK_TOOL:
            source = arguments["source"]
            if type(source) is not str:
                raise InputError("source must be the text of a Lean source", field="source")
            size = len(source.encode("utf-8", "surrogatepass"))
            if size > MAX_SOURCE_BYTES:
                raise InputError(f"source has {size} bytes in UTF-8; lean_check takes at most {MAX_SOURCE_BYTES}",
                                 field="source")
            return PendingCompile(name, source, timeout, {})
        check = arguments.get("check", False)
        if type(check) is not bool:
            raise InputError("check must be true or false", field="check")
        field = "result"
        limits = ComputationLimits()
        with computation(limits, fresh=True):
            document = _resolve(arguments["result"], request_bytes)
            stage = "decoding"
            value = from_data(document, decode_limits=DecodeLimits(max_bytes=boundary.MAX_REQUEST_BYTES),
                              computation_limits=limits)
            stage, field = "export", None  # A refusal names the field itself; a defect of an exporter does not.
            lean = _export(value)
        body: dict[str, Any] = {"lean": _document(lean), "report": None}
        if check:
            return PendingCompile(name, body["lean"]["source"], timeout, body)
        return _respond(name, body)
    except boundary._FAILURES as exc:
        return _error_response(name, _failure(name, exc, stage, field))


def _resolve(value: Any, request_bytes: int) -> Any:
    """The JSON document that the result argument names: a handle's stored document, or the document sent."""
    if handles.is_handle(value):
        document = boundary.stored_document(value, "result")
        boundary.Resolver(request_bytes).account(document, value, "result")
        return document
    if type(value) is not dict:
        raise InputError("result must be the handle of an earlier response or its whole Result document",
                         field="result")
    return value


def _export(value: Any) -> Any:
    """to_lean(value); a refusal is the error not_exportable, any other failure of the export an execution_error."""
    from ..formal import NotExportable  # The first export loads the bridge, as to_lean would.
    try:
        return to_lean(value)
    except NotExportable as exc:
        raise InputError(f"The result cannot be written as Lean theorems: {exc}", code="not_exportable",
                         reason=exc.reason, field="result") from exc
    except MathForgeError:
        raise
    except Exception as exc:  # An exporter that breaks its contract: a defect, never the caller's input.
        raise MathForgeError(f"The Lean export failed: {type(exc).__name__}: {exc}", code="execution_error") from exc


def _compile(source: str, timeout: int) -> Any:
    """check_lean's report; the runner returns one for every outcome, so an exception is an execution_error."""
    try:
        return check_lean(source, timeout=float(timeout))
    except Exception as exc:
        raise MathForgeError(f"The compile failed: {type(exc).__name__}: {exc}", code="execution_error") from exc
