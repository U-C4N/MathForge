"""From a verified Result to a Lean document, and from there to Lean's verdict.

to_lean refuses, in this order and with these NotExportable reasons: anything that is not a Result (not_a_result); a
Result without an operation request (no_request); one without a value (no_value); an operation that no exporter
handles (unsupported_operation); and, unless verify is False, a Result that mathforge.verify does not verify
(not_verified, also when the verifier itself fails). Only then does it call export_value with the request's arguments
as a dict, the value, and the evidence: the second output of the single step of a one-step Result (its certificate),
or () when that output is missing or the Result has several steps (evidence_of).

export_value checks nothing about the value; it hands the operation's exporter (arguments, value, evidence) and makes
a document of the theorems it returns, so tests call it with wrong values to see that the statement changes. It
refuses what an exporter must not produce: no theorem (NotExportable("out_of_scope")), something other than a tuple
or list of LeanTheorem (TypeError), a theorem whose name is not lean_name(operation, statement) (ValueError), and a
source above runner.MAX_SOURCE_BYTES, which check_lean would never compile (NotExportable("too_large")). A source that
the runner's security scan rejects is refused with NotExportable("out_of_scope"), the detail naming the token: the
words a statement holds can come from the caller (a symbol named "oracle" or "extern"), so a refusal is the answer,
not an error; the shared tests report every case that is refused so, which keeps an exporter's own bad words
visible. Every document that to_lean returns therefore passes scan_source.

The exporters live in exporters/<area>.py, one module per area of AREAS, each with a dict EXPORTERS from operation
name to Exporter; mathforge.formal.exporters documents the contract. They are imported on first use, not when
mathforge.formal is, and their dicts are merged anew on every call (which lets tests patch them); an operation that
two modules register raises RuntimeError.

prove exports a Result with to_lean (verifying it) and compiles the document with check_lean.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
import re
from types import ModuleType
from typing import Any

from ..contracts import OperationRequest, Result
from ..verification import verify as verify_result
from .document import LeanDocument, LeanTheorem
from .runner import MAX_SOURCE_BYTES, LeanReport, check_lean, scan_source
from .syntax import NotExportable, lean_name

AREAS = ("ntheory", "primes", "discrete", "algebra", "linalg", "series")
Exporter = Callable[[Mapping[str, Any], Any, Any], tuple[LeanTheorem, ...]]   # (arguments, value, evidence)

_OPERATION = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _area_modules() -> dict[str, ModuleType]:
    """The exporter module of every area, imported on first use."""
    from .exporters import algebra, discrete, linalg, ntheory, primes, series

    modules = {"ntheory": ntheory, "primes": primes, "discrete": discrete, "algebra": algebra, "linalg": linalg,
               "series": series}
    return {area: modules[area] for area in AREAS}


def _registry() -> dict[str, tuple[str, Exporter]]:
    """Operation -> (area, exporter), merged from the areas' EXPORTERS as they are now."""
    found: dict[str, tuple[str, Exporter]] = {}
    for area, module in _area_modules().items():
        for operation, exporter in module.EXPORTERS.items():
            if type(operation) is not str:
                raise TypeError(f"exporters.{area}.EXPORTERS has a key that is not a str: {operation!r}")
            if not _OPERATION.fullmatch(operation):
                raise ValueError(f"exporters.{area}.EXPORTERS has a key that is not an operation name: {operation!r}")
            if not callable(exporter):
                raise TypeError(f"exporters.{area}.EXPORTERS[{operation!r}] is not callable")
            known = found.get(operation)
            if known is not None:
                raise RuntimeError(f"The operation {operation!r} has an exporter in both exporters.{known[0]} and "
                                   f"exporters.{area}")
            found[operation] = (area, exporter)
    return found


def exportable_operations() -> tuple[str, ...]:
    """The operations that have an exporter, sorted."""
    return tuple(sorted(_registry()))


def evidence_of(result: Result[Any]) -> Any:
    """The evidence that to_lean hands an exporter: the second output of a one-step Result's step, else ()."""
    steps = result.steps
    if len(steps) == 1 and len(steps[0].outputs) >= 2:
        return steps[0].outputs[1]
    return ()


def to_lean(result: Any, *, verify: bool = True) -> LeanDocument:
    """The Lean document of a Result; see the module's documentation for the refusals and their order."""
    if type(verify) is not bool:
        raise TypeError(f"verify must be a bool, not {type(verify).__name__}")
    if not isinstance(result, Result):
        raise NotExportable("not_a_result", f"a {type(result).__name__} is not a Result")
    request = result.request
    if not isinstance(request, OperationRequest):
        raise NotExportable("no_request", "the Result carries no operation request")
    if result.value is None:
        raise NotExportable("no_value", f"the {request.operation} Result has no value")
    if request.operation not in _registry():
        raise NotExportable("unsupported_operation", f"no exporter for {request.operation}")
    if verify:
        try:
            verified = verify_result(result).verified
        except Exception as error:  # A verifier that cannot decide does not verify.
            raise NotExportable("not_verified", f"the verifier failed: {type(error).__name__}: {error}") from error
        if not verified:
            raise NotExportable("not_verified", f"mathforge.verify does not verify the {request.operation} Result")
    return export_value(request.operation, dict(request.arguments), result.value, evidence_of(result))


def export_value(operation: str, arguments: Mapping[str, Any], value: Any, evidence: Any) -> LeanDocument:
    """The document of a value, without any check of the value; see the module's documentation."""
    if type(operation) is not str:
        raise TypeError(f"operation must be a str, not {type(operation).__name__}")
    entry = _registry().get(operation)
    if entry is None:
        raise NotExportable("unsupported_operation", f"no exporter for {operation}")
    returned = entry[1](dict(arguments), value, evidence)
    if not isinstance(returned, (tuple, list)):
        raise TypeError(f"The exporter of {operation} returned a {type(returned).__name__}, not a tuple of "
                        "LeanTheorem")
    if not returned:
        raise NotExportable("out_of_scope", f"the exporter of {operation} wrote no theorem")
    for item in returned:
        if type(item) is not LeanTheorem:
            raise TypeError(f"The exporter of {operation} returned a {type(item).__name__}, not a LeanTheorem")
        expected = lean_name(operation, item.statement)
        if item.name != expected:
            raise ValueError(f"The exporter of {operation} named a theorem {item.name}; its name must be "
                             f"lean_name({operation!r}, statement) = {expected}")
    document = LeanDocument(operation, ("Mathlib",), tuple(returned))
    source = document.source()
    size = len(source.encode("utf-8"))
    if size > MAX_SOURCE_BYTES:
        raise NotExportable("too_large", f"the {operation} document has {size} bytes; check_lean takes at most "
                                         f"{MAX_SOURCE_BYTES}")
    token = scan_source(source)
    if token is not None:
        raise NotExportable("out_of_scope", f"the {operation} document does not pass the security scan: {token}")
    return document


def prove(result: Any, *, workspace: Path | None = None, timeout: float = 120.0) -> tuple[LeanDocument, LeanReport]:
    """to_lean(result), verifying it, and check_lean's report on the document's source."""
    document = to_lean(result)
    return document, check_lean(document.source(), workspace=workspace, timeout=timeout)
