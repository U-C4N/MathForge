"""Lean 4 bridge: export verified results as Lean theorems and check Lean sources (new in v0.10).

to_lean(result) writes a verified Result as a LeanDocument of theorems that Mathlib can check, and refuses anything
else with NotExportable (its reason says why); prove(result) also compiles it. check_lean(source) compiles any Lean
source with the installed toolchain, after a security scan, and reports which theorems Lean proved with the standard
axioms only; without Lean the report's status is "unavailable" and nothing is called proved. MathForge computes with
its own engine; Lean only checks what MathForge exports. Importing mathforge does not import this package.
"""

from .document import LeanDocument, LeanTheorem, combined_source
from .export import export_value, exportable_operations, prove, to_lean
from .runner import LeanMessage, LeanReport, TheoremAudit, Toolchain, check_lean, find_toolchain, scan_source
from .syntax import NotExportable, lean_symbols

__all__ = ["LeanDocument", "LeanMessage", "LeanReport", "LeanTheorem", "NotExportable", "TheoremAudit", "Toolchain",
           "check_lean", "combined_source", "export_value", "exportable_operations", "find_toolchain", "lean_symbols",
           "prove", "scan_source", "to_lean"]
