"""Official MCP SDK v2 transport glue; all imports are lazy and stdio-only."""

import json
import sys
from importlib import metadata


def _sdk():
    try:
        version = metadata.version("mcp")
    except metadata.PackageNotFoundError as exc:
        raise RuntimeError('The MCP adapter requires the optional extra: pip install "mathforge[mcp]"') from exc
    parts = version.split(".")
    if len(parts) < 2 or parts[0] != "2" or not parts[1].isdigit() or int(parts[1]) < 3:
        raise RuntimeError('The MCP adapter requires mcp>=2.3,<3; install "mathforge[mcp]"')
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.shared.exceptions import MCPError
    return types, Server, MCPError


def create_server():
    """Build the curated tool server. No network transport is exposed by this API."""
    types, Server, MCPError = _sdk()
    from .. import __version__
    from ..capabilities import CATALOG_TOOL, FORMAL_TOOLS, capabilities
    from .boundary import call_tool
    from .formal import PendingCompile, prepare_formal_call
    from .schemas import (input_schemas, output_schema, capabilities_schema, catalog_schema, lean_check_schema,
                          lean_export_schema)
    import anyio

    schemas = input_schemas()
    descriptors = capabilities()["tools"]
    export, check = FORMAL_TOOLS
    outputs = {"mathforge.capabilities": capabilities_schema(), CATALOG_TOOL: catalog_schema(),
               export: lean_export_schema(), check: lean_check_schema()}
    # Serialize CPU-bound calls per server; the worker keeps the protocol loop responsive.
    limiter = anyio.CapacityLimiter(1)
    # A compile waits on a Lean process for up to its timeout_seconds, so the compiles have a worker of their own, one
    # at a time (each loads Mathlib). A Lean tool's call runs its checks, its handle and its export under limiter, as
    # every other call does, and only its compile under lean_limiter: a call that does not compile never waits for one.
    lean_limiter = anyio.CapacityLimiter(1)

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(
            name=item["name"], description=item["description"], inputSchema=schemas[item["name"]],
            outputSchema=outputs.get(item["name"]) or output_schema(),
            annotations=types.ToolAnnotations(readOnlyHint=True, openWorldHint=False),
        ) for item in descriptors])

    async def execute(ctx, params):
        if params.name not in schemas:
            raise MCPError(-32602, "Unknown MathForge tool")
        arguments = params.arguments or {}
        if params.name in FORMAL_TOOLS:
            response = await anyio.to_thread.run_sync(prepare_formal_call, params.name, arguments, limiter=limiter)
            if isinstance(response, PendingCompile):
                response = await anyio.to_thread.run_sync(response.run, limiter=lean_limiter)
        else:
            response = await anyio.to_thread.run_sync(call_tool, params.name, arguments, limiter=limiter)
        encoded = json.dumps(response.payload, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        return types.CallToolResult(content=[types.TextContent(type="text", text=encoded)],
                                    structuredContent=response.payload, isError=response.is_error)

    return Server("MathForge", version=__version__,
                  instructions="Exact, bounded mathematics. Find an operation with mathforge.catalog, then call the area tool it names (for example mathforge.ntheory) with the operation name and its typed arguments: friendly JSON such as integers, 'p/q' fractions, mathematical text and variable names, or canonical object envelopes from earlier results. Each response names its result with a handle (mf:sha256:...), which a later area tool or compute argument of this server process may send in place of the envelope. Pass symbol_ids to keep symbol identities across calls. An error carries a reason and next_actions to try. Use parse_function for domain-aware real functions; compute accepts only the published v0.7 operations, with canonical object operands. A deferred result makes no mathematical conclusion. Text/LaTeX presentation never replaces canonical results. mathforge.lean_export writes a verified result, named by its handle, as Lean 4 theorems, and with check: true the installed Lean checks them; mathforge.lean_check compiles a Lean source of your own only when the server runs with MATHFORGE_LEAN_SOURCES=1. No filesystem tools.",
                  get_tool_input_schema=schemas.get, on_list_tools=list_tools, on_call_tool=execute)


def main() -> None:
    """Run only stdio. Diagnostic messages never enter the protocol stdout."""
    if len(sys.argv) != 1:
        print("mathforge-mcp accepts no arguments and serves local stdio only.", file=sys.stderr)
        raise SystemExit(2)
    try:
        server = create_server()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2) from exc
    import anyio
    from mcp.server.stdio import stdio_server

    async def run():
        async with stdio_server() as (reader, writer):
            await server.run(reader, writer, server.create_initialization_options())

    anyio.run(run)
