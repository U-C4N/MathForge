# Connect a local MCP client

The adapter serves its tools over **stdio only**. It does not open a port,
require an API key, retain a server Workspace, or offer file-management tools.

The tool list has four parts, always in this order:

1. The thirty **curated tools** of v0.7. Their names, order and input schemas are unchanged.
2. The **area tools**. Each serves a group of mathematical areas, and the list contains only the tools whose
   areas hold at least one operation. Ten exist today: `mathforge.algebra`, `mathforge.analysis`,
   `mathforge.discrete`, `mathforge.equations`, `mathforge.geometry`, `mathforge.linalg`, `mathforge.logic`,
   `mathforge.ntheory`, `mathforge.numeric` and `mathforge.stats`.
3. `mathforge.catalog`, which finds operations by name, summary or area.
4. The two **Lean tools** of v0.10: `mathforge.lean_export`, which writes a verified result as Lean 4 theorems
   and can have Lean check them, and `mathforge.lean_check`, which compiles a Lean source and is off unless the
   server's environment turns it on (see [Check results with Lean](#check-results-with-lean)).

That makes 43 tools today. The list grows as areas gain operations; the protocol's tool listing and
`mathforge.capabilities` always show the current one. `api_version` stays 1.

```python
import mathforge as mf

names = [tool["name"] for tool in mf.capabilities()["tools"]]
assert names[0] == "mathforge.capabilities" and names[29] == "mathforge.compute"
assert names[30:-3] == ["mathforge.algebra", "mathforge.analysis", "mathforge.discrete",
                        "mathforge.equations", "mathforge.geometry", "mathforge.linalg",
                        "mathforge.logic", "mathforge.ntheory", "mathforge.numeric",
                        "mathforge.stats"]
assert names[-3:] == ["mathforge.catalog", "mathforge.lean_export", "mathforge.lean_check"] and len(names) == 43
```

## Install and start

Install in the Python environment your MCP client will launch:

```sh
python -m pip install -e ".[mcp]"
mathforge-mcp
```

The command waits for protocol messages on stdin; it is not a calculator prompt.
The equivalent module entrypoint is `python -m mathforge.mcp`. The base package
does not import the SDK. Starting the server without its extra gives an explicit
installation error on stderr and a nonzero exit status.

The adapter uses the official MCP Python SDK v2 (`mcp>=2.3,<3`); integration tests
pin `mcp==2.3.0`. Logs use stderr and stdout contains only protocol messages.

## Configure a client

For a client that uses an `mcpServers` configuration:

```json
{
  "mcpServers": {
    "mathforge": {
      "command": "mathforge-mcp",
      "args": []
    }
  }
}
```

If the client does not inherit your environment's PATH, set `command` to the
absolute path of that environment's `mathforge-mcp` executable. Alternatively,
set it to the absolute Python executable and use `args` equal to
`["-m", "mathforge.mcp"]`. Host-specific configuration locations vary.

## Call the curated tools

The thirty curated tools of v0.7 remain as they were. Their inputs are:

| Tool | Required arguments | Other arguments |
| --- | --- | --- |
| `mathforge.capabilities` | None | None |
| `mathforge.solve` | `problem` | `variable`, `symbol_ids`, `limits` |
| `mathforge.solve_system` | `equations`, `variables` | `symbol_ids`, `limits` |
| `mathforge.real_roots` | `expression` | `variable`, `symbol_ids`, `limits` |
| `mathforge.differentiate` | `expression` | `variable`, `order`, `symbol_ids`, `limits` |
| `mathforge.integrate` | `expression`, `lower`, `upper` | `variable`, `symbol_ids`, `limits` |
| `mathforge.limit` | `expression`, `point` | `variable`, `side`, `symbol_ids`, `limits` |
| `mathforge.analyze_function` | `expression` | `variable`, `symbol_ids`, `limits` |
| `mathforge.expand_multivariate` | `expression`, `variables` | `symbol_ids`, `limits` |
| `mathforge.partial_diff` | `expression`, `variables`, `variable` | `order`, `symbol_ids`, `limits` |
| `mathforge.gradient` | `expression`, `variables` | `symbol_ids`, `limits` |
| `mathforge.jacobian` | `expressions`, `variables` | `symbol_ids`, `limits` |
| `mathforge.hessian` | `expression`, `variables` | `symbol_ids`, `limits` |
| `mathforge.det` | `rows` | `limits` |
| `mathforge.rref` | `rows` | `ncols`, `limits` |
| `mathforge.verify` | `result` | `limits` |
| `mathforge.factor` | `expression` | `variable`, `symbol_ids`, `limits` |
| `mathforge.resultant` | `f`, `g` | `variable`, `symbol_ids`, `limits` |
| `mathforge.discriminant` | `expression` | `variable`, `symbol_ids`, `limits` |
| `mathforge.algebraic` | `expression` | `limits` |
| `mathforge.algebraic_div` | `left`, `right` | `limits` |
| `mathforge.algebraic_pow` | `base`, `n` | `limits` |
| `mathforge.minimal_polynomial` | `expression` | `variable`, `symbol_ids`, `limits` |
| `mathforge.evaluate_algebraic` | `expression`, `variables`, `bindings` | `symbol_ids`, `limits` |
| `mathforge.apart` | `expression` | `variable`, `symbol_ids`, `limits` |
| `mathforge.extrema_values` | `expression` | `variable`, `symbol_ids`, `limits` |
| `mathforge.charpoly` | `rows` | `variable`, `symbol_ids`, `limits` |
| `mathforge.real_eigenvalues` | `rows` | `limits` |
| `mathforge.parse_function` | `text`, `variables` | `symbol_ids`, `limits` |
| `mathforge.compute` | `operation`, `arguments` | `limits` |

The existing expression/problem tools use the [shared text grammar](parsing.md). The default
variable is `x`, the default derivative order is `1`, and orders range from
0 through 1024. Systems require an explicit ordered variable list and equations,
not inequalities. Matrix rows are arrays of arrays; entries are integer or
fraction **strings**, such as `"2"` and `"-3/4"`, never JSON
floats. `rref(rows=[], ncols=3)` preserves the 0-by-3 matrix shape.

Finite limit points and integral bounds accept closed exact text such as
`"-3/4"` or `"sqrt(2)"`, or canonical scalar envelopes described below. A limit
point also accepts exactly `"-inf"`/`"+inf"`. `side` defaults to `"both"`; finite points also
allow `"left"` or `"right"`. Infinity requires `"both"`. The dedicated
`mathforge.limit` and `mathforge.analyze_function` tools support real univariate
rational functions with rational coefficients. Elementary-function limits and
integrals use `mathforge.compute` with the v0.7 operation names below.

Multivariate tools require a nonempty ordered `variables` list; every symbol in
their polynomial text must be declared. `partial_diff.variable` must be in that
list. `jacobian.expressions` is a nonempty list of polynomial strings; rows follow
the functions and columns follow the variables. For example:

```json
{"expression": "x^2*y + y^3", "variables": ["x", "y"]}
```

These arguments work with `mathforge.gradient` and `mathforge.hessian`. See the
[multivariate guide](multivariate.md) for exact output shapes and scope.

Example `mathforge.limit` arguments for a removable hole:

```json
{
  "expression": "((x-1)*(x^2+2))/(x*(x-1))",
  "point": "1",
  "side": "both",
  "variable": "x"
}
```

Example `mathforge.solve` arguments:

```json
{
  "problem": "x^3 - 2 = 0",
  "variable": "x",
  "symbol_ids": {"x": "00000000-0000-4000-8000-000000000001"}
}
```

## Reuse an algebraic result

Scalar operands accept bounded closed expression text or a canonical mathematical
object envelope containing a `Rational`, `RealAlgebraicRoot` or supported scalar
expression. A complete Result or Workspace is not a scalar operand. The display
text `RootOf(...)` is deliberately not parser syntax: extract the value from the
returned result and send its canonical envelope to the next call.

```python
import mathforge as mf
from mathforge.mcp.boundary import call_tool

reply = call_tool("mathforge.real_roots", {"expression": "x^3-2"})
root_result = mf.from_data(reply.payload["result"])
alpha = root_result.unwrap()[0].root
powered = call_tool("mathforge.algebraic_pow", {"base": mf.to_data(alpha), "n": 3})
assert mf.from_data(powered.payload["result"]).unwrap() == mf.Rational(2)
assert powered.payload["api_version"] == 1
```

`algebraic_pow.n` is an integer from -1024 through 1024. For
`evaluate_algebraic`, `variables` is a nonempty declared variable list and
`bindings` must contain exactly those names. For example:

```json
{"expression": "x^2+y^2", "variables": ["x", "y"], "bindings": {"x": "sqrt(2)", "y": "sqrt(3)"}}
```

## Parse real functions and compute v0.7 operations

`mathforge.parse_function` requires an explicit ordered `variables` list and
returns a canonical `RealFunction`. Its grammar supports exact literals and the
documented elementary functions, including `sin`, `cos`, `exp` and `log`.
Domains are retained before simplification. An empty variable list represents a
closed function. Reuse the returned symbol UUIDs in subsequent operands.

`mathforge.compute.operation` is an enum of published v0.7 operations, available
through `mathforge.capabilities` and the tool's input schema. Every value in
`arguments` must be a canonical `to_data(...)` object envelope, including integers,
text and tuples. Include every required operation argument; Python convenience
defaults are not inserted by this tool. Result, Workspace and execution-metadata
objects are rejected as operands, even inside a tuple. All operands share one
symbol-identity decoding context.

```python
parsed = call_tool("mathforge.parse_function", {
    "text": "log(x)+sin(x)", "variables": ["x"],
    "symbol_ids": {"x": "00000000-0000-4000-8000-000000000007"},
})
function = mf.from_data(parsed.payload["result"])
axis, = function.variables
differentiated = call_tool("mathforge.compute", {
    "operation": "function_differentiate",
    "arguments": {"expression": mf.to_data(function),
                  "variable": mf.to_data(axis), "n": mf.to_data(1)},
})
result = mf.from_data(differentiated.payload["result"])
assert mf.verify(result).verified
assert differentiated.payload["result"]["version"] == 5
```

The fixed registry covers integer arithmetic, counting, finite probability,
statistics, complex algebraic values, linear algebra extensions and domain-aware
calculus. See the [v0.7 mathematics guide](v07-mathematics.md) for operation names
and supported mathematical scopes.

`mathforge.compute` still accepts only these v0.7 operations; its schema is frozen
with the rest of the curated tools. Operations added later run through the area
tools below, and so do the v0.7 operations, with typed arguments instead of
envelopes. An area tool runs a v0.7 operation exactly as `mathforge.compute` does
and returns a version 5 result.

## Run an operation through an area tool

An area tool runs one operation of its areas, named in the request. The areas are those of the
[area modules](areas.md). The ten tools serve:

| Tool | Areas |
| --- | --- |
| `mathforge.algebra` | `expr`, `algebra`, `sets` |
| `mathforge.analysis` | `analysis`, `series`, `integrals` |
| `mathforge.discrete` | `discrete` |
| `mathforge.equations` | `equations` |
| `mathforge.geometry` | `geometry`, `vector` |
| `mathforge.linalg` | `linalg` |
| `mathforge.logic` | `logic` |
| `mathforge.ntheory` | `ntheory`, `crypto` |
| `mathforge.numeric` | `numeric` |
| `mathforge.stats` | `stats` |

The input is an object:

```json
{
  "operation": "continued_fraction",
  "arguments": {"value": "415/93"},
  "symbol_ids": {},
  "limits": {}
}
```

- `operation` is required: one of the tool's operations. The tool's input schema enumerates them, and
  `mathforge.catalog` lists them with their arguments.
- `arguments` is required: the operation's named arguments, exactly those that the catalog lists. An argument
  with a default may be omitted, and the default applies, as in the Python API.
- `symbol_ids` is optional: variable names mapped to UUID strings, to keep symbol identities across calls. A name
  that the arguments use resolves through this table, and any other name gets a fresh identity. The v0.7 tools
  accept only the names a request declares; an area tool also accepts entries that a request does not use, so a
  client can keep one table for a whole session. The response's `symbols` lists the names that the request used.
- `limits` is optional and lowers the computation limits, as for every other tool.

```python
import mathforge as mf
from mathforge.mcp.boundary import call_tool

reply = call_tool("mathforge.ntheory", {
    "operation": "continued_fraction",
    "arguments": {"value": "415/93"},
})
assert not reply.is_error and reply.payload["api_version"] == 1
result = mf.from_data(reply.payload["result"])
assert result.value.terms == (4, 2, 6, 7)
assert "[4; 2, 6, 7]" in reply.payload["text"]
assert reply.payload["result"]["version"] == 6
assert mf.verify(result).verified
```

The response is the usual wrapper described under [Understand the result](#understand-the-result). Its `result`
is the unchanged `to_data(Result)` envelope: format version 6 for an operation added since v0.8, such as
`continued_fraction`, and version 5 for a v0.7 operation.

### Write the arguments

Each argument has a **kind**, which the catalog reports. An argument takes the friendly JSON form of its kind
below, or a canonical object envelope.

| Kind | Friendly JSON form | Example |
| --- | --- | --- |
| `int` | An integer, or a string of decimal digits with an optional sign | `12`, `"-7"` |
| `rational` | An integer, or a string `"p"` or `"p/q"` | `"-3/4"` |
| `scalar` | An integer, or closed exact mathematical text | `"sqrt(2)/3"` |
| `point` | A `scalar`, or the text `"-inf"` or `"+inf"` | `"+inf"` |
| `side` | `"both"`, `"left"` or `"right"` | `"left"` |
| `relation` | `"="`, `"<"`, `"<="`, `">"` or `">="` | `"<="` |
| `int_list` | An array of `int` | `[2, 3, "5"]` |
| `rational_list` | An array of `rational` | `[1, "3/2", 2]` |
| `int_pairs` | An array of pairs of `int` | `[[2, 3], [3, 5]]` |
| `complex` | `[real, imaginary]`: two `scalar` | `[1, "sqrt(2)"]` |
| `matrix` | An array of rows, each an array of `rational` | `[[1, 2], [3, 4]]` |
| `distribution` | `{"outcomes": [...], "probabilities": [...]}`: two arrays of `rational` | `{"outcomes": [0, 1], "probabilities": ["1/2", "1/2"]}` |
| `function` | `{"text": ..., "variables": [...]}`: a real elementary function and its ordered variables | `{"text": "log(x)+sin(x)", "variables": ["x"]}` |
| `function_list` | An array of `function` | `[{"text": "x*y", "variables": ["x", "y"]}]` |
| `rational_function` | `{"text": ..., "variable": ...}` | `{"text": "1/(x^2-1)", "variable": "x"}` |
| `polynomial` | `{"text": ..., "variable": ...}`: a polynomial in one variable with rational coefficients | `{"text": "x^3 - 2*x + 1/2", "variable": "x"}` |
| `interval_set` | An array of at most 32 intervals `{"lower": ..., "upper": ..., "left_closed": ..., "right_closed": ...}`: each end a `scalar` or `null`, each flag `true` or `false` | `[{"lower": null, "upper": "sqrt(2)", "left_closed": false, "right_closed": true}]` |
| `symbol` | A variable name | `"x"` |
| `symbols` | An array of variable names | `["x", "y"]` |
| `bindings` | An object from variable names to `scalar` | `{"x": "sqrt(2)"}` |
| `claim` | A claim of the claim language, at most 16384 characters; it binds its own names | `"forall n in 1..10: n^2 >= n"` |
| `object` | None: a canonical envelope only | |

JSON decimal numbers and `true`/`false` are never exact numbers: send `"1/2"`, not `0.5`. A string of digits has at
most 1024 characters, and the request's `limits`, such as `max_integer_bits`, apply to every number. `scalar` text
must be closed, without free variables, and follows the [shared text grammar](parsing.md), as does the text of a
`polynomial` or a `rational_function`; `function` text follows the grammar of `mathforge.parse_function`. The text
of a `polynomial` names no other variable and divides by rational constants only.

An `interval_set` is the union of its intervals, which may come in any order and may overlap. `left_closed` and
`right_closed` say whether an interval contains its lower and its upper end. An end is `null` when it is
infinite, and then open; the texts `"-inf"` and `"+inf"` belong to the `point` kind only. A finite end is a
rational number or a number of one quadratic field, written with square roots that are rational multiples of
each other, such as `"(1+sqrt(5))/2"` or `"sqrt(8)-sqrt(2)"`; send any other real algebraic end as the envelope
of the `RealAlgebraicRoot` that a result returned.

The array lists at most 32 intervals; a longer one is a decoding error. A result repeats a set in its request and
its step, and in its value when the operation returns one, and the value of an operation on two sets can be as large
as both. So that such a result loads and verifies within the default limits, the server rebuilds every
`interval_set` argument, in either form, from its canonical envelope within one tenth of the default limits on work,
nodes and refinements. A set that needs more is a decoding error with the code `resource_limit_exceeded` at that
argument, whatever the number of its intervals: irrational ends that lie close together cost more to compare, such
as the ends of `(sqrt(10^400), sqrt(10^400+1))`.

A **canonical object envelope** is exactly what `mf.to_data` returns for a value, in format version 1 through 6.
Use it to pass a value from an earlier result, such as a real algebraic root, that has no friendly form. It may
stand for a whole argument or for an element of a list, a pair, a complex number, a matrix or `bindings`, or for
an end of an interval. The server applies the checks of `mathforge.compute` to each envelope: it has exactly the
members `format`, `version`, `kind` and `data`; `kind` is `object`; `data` contains operand types only, so a
Result, a Workspace, execution metadata and the v6 `Unevaluated` and `Reason` records are not operands; and the
envelope is in its canonical minimum format. An interval set, or an interval, is an operand only where it stands
for a whole `interval_set` argument; anywhere else, the end of an interval included, its envelope is a decoding
error, as in `mathforge.compute`.

```python
def run(tool, operation, **arguments):
    reply = call_tool(tool, {"operation": operation, "arguments": arguments})
    assert not reply.is_error, reply.payload["error"]
    return mf.from_data(reply.payload["result"]).value

assert run("mathforge.discrete", "binomial", n=10, k="3") == 120
assert run("mathforge.stats", "mean", data=[1, "3/2", 2]) == mf.Rational(3, 2)
assert run("mathforge.ntheory", "crt", congruences=[[2, 3], [3, 5]]).modulus == 15
assert run("mathforge.linalg", "trace", A=[[1, 2], [3, 4]]) == mf.Rational(5)
assert run("mathforge.discrete", "binomial", n=mf.to_data(10), k=3) == 120

root_reply = call_tool("mathforge.real_roots", {"expression": "x^3-2"})
cube_root_of_two = mf.from_data(root_reply.payload["result"]).unwrap()[0].root
cube = run("mathforge.algebra", "complex_pow", base=[mf.to_data(cube_root_of_two), 0], n=3)
assert cube == mf.ComplexAlgebraic(2, 0)

x_id = "00000000-0000-4000-8000-000000000001"
reply = call_tool("mathforge.analysis", {
    "operation": "function_differentiate",
    "arguments": {"expression": {"text": "log(x)+sin(x)", "variables": ["x"]}, "variable": "x"},
    "symbol_ids": {"x": x_id, "y": "00000000-0000-4000-8000-000000000002"},  # y is unused
})
assert not reply.is_error and reply.payload["symbols"] == [{"name": "x", "uid": x_id}]
```

A call that the server cannot decode is an error response with `result` null. Its `error` names the stage, a code
and the field that failed, such as `arguments.n` below, and the [reason](#read-the-reason-of-an-error) with what to
try next.

```python
bad = call_tool("mathforge.discrete", {"operation": "binomial", "arguments": {"n": 10.0, "k": 3}})
assert bad.is_error and bad.payload["result"] is None
assert bad.payload["error"]["stage"] == "decoding" and bad.payload["error"]["field"] == "arguments.n"
assert bad.payload["error"]["reason"] == "invalid_input"
```

### Pass a result on by its handle

Every response of a computation tool (the curated tools, the area tools, `mathforge.compute` and
`mathforge.verify`) names its `result` with a **handle**: the text `mf:sha256:` followed by the 64 lowercase
hexadecimal digits of the SHA-256 digest of the result's canonical JSON, the compact, key-sorted ASCII text that
`mf.dumps` writes. It is the digest of the workspace reference too: the handle `mf:sha256:<h>` and the
`ObjectRef` `sha256:<h>` of the same value name the same document. `handle` is null when `result` is null. A
request gives the same response, and so the same handle, each time when it uses no variable names or names its
symbols with `symbol_ids`. Without `symbol_ids`, every call gives its names new symbol identities, so the same
request with a variable gives a different result and handle each time.

Wherever an area tool argument takes a canonical envelope, as a whole argument, an element or an end of an interval,
it also takes a handle, and so does each operand of `mathforge.compute`. The input schema of `mathforge.compute` is
frozen with the thirty v0.7 tools and still lists only envelopes for its operands, so a client that validates calls
against it may refuse to send a handle there; the server accepts one. A handle of a Result stands for the
Result's value; a handle of any other document, such as the `RealFunction` of `mathforge.parse_function`, stands for
that document. The server decodes it exactly as the envelope sent in full: with the same checks of the argument's
kind, within the request's `limits`, and with the request byte limit counting the document in place of the handle.
So a handle never makes an argument valid that its envelope would not be: a handle of a `Matrix` result where an
integer is expected fails as the matrix envelope does. A Result without a value, such as a failed or a deferred one,
stands for no argument, and naming it is an input error. `mathforge.verify` keeps its frozen input, a whole Result
document, and takes no handle.

A handle keeps the symbol identities of the earlier result. Text in a later call makes new symbols unless
`symbol_ids` names them, so a call that writes a variable of the handle's document, such as `"variable": "x"`, must
pass the earlier response's `symbols` as `symbol_ids`. Otherwise the call holds two symbols named `x`, and its error
has the reason `symbol_mismatch`.

```python
power = call_tool("mathforge.linalg", {"operation": "matrix_power",
                                       "arguments": {"M": [[2, 1], [0, 3]], "k": 2}})
handle = power.payload["handle"]
assert handle.startswith("mf:sha256:") and len(handle) == 74
from mathforge.workspace import Workspace
assert handle == "mf:" + Workspace().put(mf.from_data(power.payload["result"])).identifier

vectors = call_tool("mathforge.linalg", {"operation": "eigenvectors", "arguments": {"M": handle}})
assert not vectors.is_error and mf.verify(mf.from_data(vectors.payload["result"])).verified
gcd = call_tool("mathforge.ntheory", {"operation": "integer_gcd", "arguments": {"a": 12, "b": 18}})
again = call_tool("mathforge.compute", {"operation": "integer_gcd",
                                        "arguments": {"a": gcd.payload["handle"], "b": mf.to_data(4)}})
assert mf.from_data(again.payload["result"]).value == 2

derivative = call_tool("mathforge.analysis", {"operation": "function_differentiate", "arguments": {
    "expression": {"text": "x^3", "variables": ["x"]}, "variable": "x"}})
integral = {"operation": "function_integrate",
            "arguments": {"expression": derivative.payload["handle"], "variable": "x", "lower": 0, "upper": 1}}
mismatch = call_tool("mathforge.analysis", integral)
assert mismatch.is_error and mismatch.payload["error"]["reason"] == "symbol_mismatch"
ids = {entry["name"]: entry["uid"] for entry in derivative.payload["symbols"]}
integral["symbol_ids"] = ids
reply = call_tool("mathforge.analysis", integral)
assert not reply.is_error and str(mf.from_data(reply.payload["result"]).value) == "1"
```

The server keeps the documents behind the handles in memory, **in its own process only**, in a store of at most
256 documents and 64 MiB of JSON text, and evicts the least recently used one first; a document larger than 64 MiB is
not kept. A handle from another server process, from before a restart or of an evicted document is unknown: the call
fails with the code and reason `unknown_handle`, stage `input`, and the field of the argument, and the server never
guesses. To recover, repeat the call that returned the handle and pass the handle of its new response, or send the
argument in full in its friendly form. The `result` of a response cannot replace the handle of a Result: a Result
document is no operand, and its value's canonical envelope, which `mathforge.compute` would take, is in its minimum
format version, which the response does not show. The store checks the digest of every document it returns,
so a handle can only ever stand for the document it names. A string is a handle only when it matches
`^mf:sha256:[0-9a-f]{64}$` exactly; anything else, such as uppercase digits or another prefix, is decoded as
friendly input of the kind and fails as any other invalid string does. Only the text of a `claim` holds a colon, and
only after a binder, as in `forall n in 1..9:`, so a handle is never mistaken for a number, a name or mathematical
text.

```python
unknown = call_tool("mathforge.ntheory", {"operation": "integer_gcd",
                                          "arguments": {"a": "mf:sha256:" + "0" * 64, "b": 4}})
error = unknown.payload["error"]
assert (error["stage"], error["code"], error["field"]) == ("input", "unknown_handle", "arguments.a")
assert error["next_actions"] == [
    "repeat the call that returned this handle and pass the handle of its new response instead",
    "or send this argument in full, in its friendly form when its kind has one (mathforge.catalog names the kind)"]
```

### Check a claim

`mathforge.logic` runs the two operations of [claim checking](claims.md). `check_claim` decides a claim: proved or
refuted, by a method that the independent checker repeated, or no conclusion. `bounded_search` counts the points of
a claim's finite integer ranges where its body holds and where it fails, and takes a `limit` from 0 through 100 on
the points that it lists of each kind (default 10). The `claim` argument is claim text in the provisional claim
language, such as `"forall n in 1..10: n^2 >= n"`, or the canonical envelope of a `Claim`. It takes a handle as
every argument that takes an envelope does, but the handle of a verdict or a scan stands for that value, which is
no claim, and gives the error `invalid_input`. A claim binds its own names: `symbol_ids` does not apply to it, and
the response's `symbols` is empty.

```json
{
  "operation": "check_claim",
  "arguments": {"claim": "forall n in 0..40: is_prime(n^2 + n + 41)"}
}
```

The response's `text` shows the verdict, its method and its witness, and the claim as the engine read it, in its
canonical text with every binder written out, so that a claim read otherwise than the client meant is visible:

```python
reply = call_tool("mathforge.logic", {"operation": "check_claim",
                                      "arguments": {"claim": "forall n in 0..40: is_prime(n^2 + n + 41)"}})
assert not reply.is_error and reply.payload["symbols"] == []
assert reply.payload["text"] == ("completed / value [exact; complete]: refuted by counterexample n = 40: "
                                 "forall n in 0..40: is_prime(n^2 + n + 41)")
verdict = mf.from_data(reply.payload["result"]).value
assert (verdict.status, verdict.method, verdict.witness) == ("refuted", "counterexample", (("n", 40),))

scan = call_tool("mathforge.logic", {"operation": "bounded_search",
                                     "arguments": {"claim": "∀ a, b ∈ 1..6: gcd(a, b) = 1", "limit": 3}})
assert scan.payload["text"] == ("completed / value [exact; complete]: 36 points, 23 holding (first a = 1, b = 1), "
                                "13 failing (first a = 2, b = 2): forall a, b in 1..6: gcd(a, b) = 1")
```

Over N, Z, Q and R, and over ranges too long to evaluate point by point, `check_claim` decides polynomial identities,
claims about one rational or real variable built from comparisons of polynomials, and claims about one integer
variable built from such comparisons and from remainders by constants (`divides`, `congruent`, `is_even`, `is_odd`
and `%`), as the [claims guide](claims.md#decide-claims-over-n-z-q-and-r) describes; for other claims over N, Z, Q
and R it searches small values for a counterexample or a witness. A request over R:

```json
{
  "operation": "check_claim",
  "arguments": {"claim": "exists x in R: x^2 = 2"}
}
```

Its answer names the method `real_cells`, which cut the real line at the roots of `x^2 - 2`, and its witness, the
irrational point −√2, as a real algebraic number: root 0, from the left, of the integer polynomial t² − 2. In `result`
the witness is a `real_algebraic_root` envelope with the polynomial's coefficients from the constant term up:

```text
completed / value [exact; complete]: proved by real_cells x = RootOf(t^2 - 2; real_index=0): exists x in R: x^2 = 2
```

```python
real_reply = call_tool("mathforge.logic", {"operation": "check_claim",
                                           "arguments": {"claim": "exists x in R: x^2 = 2"}})
assert real_reply.payload["text"] == ("completed / value [exact; complete]: proved by real_cells "
                                      "x = RootOf(t^2 - 2; real_index=0): exists x in R: x^2 = 2")
(point,) = real_reply.payload["result"]["data"]["value"]["witness"]["items"]
name, value = point["items"]
assert name == {"type": "text", "value": "x"}
assert value == {"type": "real_algebraic_root", "integer_coefficients": ["-2", "0", "1"], "real_index": "0"}
assert mf.from_data(real_reply.payload["result"]).value.witness == (("x", mf.RealAlgebraicRoot((-2, 0, 1), 0)),)
```

`integer_cells` decides a claim about one integer variable that tests remainders, and one over a range too long to
evaluate point by point, whose end the canonical text writes out in digits:

```python
for claim, text in (("forall n in Z: congruent(n^5, n, 30)", "forall n in Z: congruent(n^5, n, 30)"),
                    ("forall n in 1..10^30: n > 0", "forall n in 1..1000000000000000000000000000000: n > 0")):
    integer_reply = call_tool("mathforge.logic", {"operation": "check_claim", "arguments": {"claim": claim}})
    assert integer_reply.payload["text"] == "completed / value [exact; complete]: proved by integer_cells: " + text
```

A claim that this version does not decide, such as an inequality in two real variables or a claim with a quantifier
over N, Z, Q or R inside its body, is no error: the result has the outcome `no_conclusion` and an `Unevaluated`
record of the kind `claim` with the reason `outside_decidable_class`, and says nothing about the claim's truth. Text
that does not parse is the error `parse_syntax` at `arguments.claim`, with the `start` and `end` of the offending
text. A claim that reaches an undefined term, such as a division by zero, before anything decides it is the error
`invalid_input`, whose message names the point and the term, and a claim that needs more than the budget is
`resource_limit_exceeded`.

```python
def check_claim(text):
    return call_tool("mathforge.logic", {"operation": "check_claim", "arguments": {"claim": text}})

open_claim = check_claim("x^2 + y^2 >= 2*x*y")
assert not open_claim.is_error
assert mf.from_data(open_claim.payload["result"]).deferred.reason.code == "outside_decidable_class"

error = check_claim("forall n in 1..3 n > 0").payload["error"]
assert (error["code"], error["field"], error["start"], error["end"]) == ("parse_syntax", "arguments.claim", 17, 18)

error = check_claim("forall n in 0..3: n/n = 1").payload["error"]
assert (error["code"], error["message"]) == ("invalid_input", "undefined at n = 0: division by zero in n / n")

assert check_claim(reply.payload["handle"]).payload["error"]["code"] == "invalid_input"  # A verdict is no claim.
```

### Treat the schemas as hints

An area tool's input schema documents the shape of a call. `operation` lists the tool's operations. The tool's
`$defs` define each operation's arguments object, named like the operation, each argument kind that the tool
uses, the canonical `envelope` and the `handle` that may replace it; `arguments` refers to those definitions. The schema stays within a portable
subset of JSON Schema: a plain object at the root, local `$ref` references, and no `if`/`then`/`else` or
combinator at the root.

The schemas are advisory. Neither the SDK nor this server rejects a call for violating `inputSchema`; a client
may. A schema cannot tie `arguments` to the chosen `operation` either: `arguments` may match any operation of
the tool. The server therefore decodes every call itself, against the named operation, and its decoding is the
authority. A call that satisfies the schema can still fail, for example with the arguments of another operation
or with numbers beyond the limits, and a client must not rely on the schema to reject a wrong call.

## Find operations with the catalog

`mathforge.catalog` lists operations, the tool that runs each and the arguments it takes. All its fields are
optional:

- `query`: text of at most 128 characters, matched case-insensitively as a substring of an operation's name,
  summary or area.
- `area`: one of the 18 areas of the [area modules](areas.md).
- `limit`: the largest number of entries to return, from 1 through 200 (default 50). It is not the `limits` of
  the computation tools, which the catalog does not take.

The reply is `{"api_version": 1, "operations": [...], "total": ..., "error": null}`. `operations` is sorted by
area name and then by operation name, and `total` counts every match, also those beyond `limit`. There is no
paging: when `total` exceeds the entries returned, narrow the search with `query` or `area`, or raise `limit`.
Each entry looks like this:

```json
{
  "name": "continued_fraction",
  "area": "ntheory",
  "tool": "mathforge.ntheory",
  "summary": "Return the finite simple continued fraction of an exact rational.",
  "arguments": [{"name": "value", "kind": "rational", "required": true, "default": null}],
  "returns": "ContinuedFraction"
}
```

`tool` names the tool that runs the operation: the area tool for every operation of the registry, including those
that `mathforge.compute` also accepts. An argument is `required` unless it has a default, which `default` gives
as JSON. `returns` is the return type as the Python API names it. Older operations that the registry does not
hold, such as `solve`, `expand` and `rank`, are listed too, without `arguments` and with an empty `returns`; their
`tool` is the curated tool that runs them, or an empty string when none does. A failure returns the same shape
with an empty `operations` list, a `total` of 0 and an `error` object, and sets the MCP error flag.

```python
reply = call_tool("mathforge.catalog", {"query": "continued"})
assert not reply.is_error and reply.payload["error"] is None
entry = next(entry for entry in reply.payload["operations"] if entry["name"] == "continued_fraction")
assert (entry["area"], entry["tool"]) == ("ntheory", "mathforge.ntheory")
assert entry["arguments"] == [{"name": "value", "kind": "rational", "required": True, "default": None}]

reply = call_tool("mathforge.catalog", {"area": "discrete", "limit": 3})
entries = reply.payload["operations"]
assert len(entries) == 3 and reply.payload["total"] > 3
assert {entry["area"] for entry in entries} == {"discrete"}
assert [entry["name"] for entry in entries] == sorted(entry["name"] for entry in entries)

reply = call_tool("mathforge.catalog", {"query": "rank"})
entries = reply.payload["operations"]
assert entries == sorted(entries, key=lambda entry: (entry["area"], entry["name"]))
older = next(entry for entry in entries if entry["name"] == "rank")
assert older["arguments"] == [] and older["returns"] == ""
```

## Check results with Lean

MathForge computes with its own engine and checks every answer with an independent checker. The two Lean tools add
a formal check by Lean 4 and Mathlib, when they are installed on the server's machine: Lean only checks what
MathForge exports. The [Lean guide](lean.md) explains how to install them and how to read what was proved.

| Tool | Required arguments | Other arguments |
| --- | --- | --- |
| `mathforge.lean_export` | `result` | `check` (default `false`), `timeout_seconds` (1 through 300, default 120) |
| `mathforge.lean_check` | `source` | `timeout_seconds` (1 through 300, default 120) |

`mathforge.lean_export` takes a result as the [handle](#pass-a-result-on-by-its-handle) of an earlier response or as
its whole Result document, exactly as returned. Here the handle of a Result stands for the whole Result, its request
included, since the request is what the theorems state. The server verifies the result again, writes it as Lean
theorems and returns them under `lean`:

- `source`: the Lean file, which imports Mathlib, states each theorem with its proof and ends with one
  `#print axioms` line per theorem.
- `operation` and `imports`: the operation of the result and the modules the file imports.
- `theorems`: for each theorem its `name`, `proves`, the one sentence it states, and `not_proved`, what the
  MathForge result claims beyond it, such as the minimality of the exponent that `discrete_log` returns.

With `check: true` the server also compiles the source with the installed Lean and returns the compile `report`;
otherwise `report` is null. The report has these keys:

- `status`: `ok`, `error` (Lean reported an error), `rejected` (the source was refused before Lean started),
  `unavailable` (no Lean installation was found) or `timeout`.
- `proved`: true only when Lean compiled the file without an error, the file defines at least one theorem and
  declares no axiom of its own, no theorem uses `sorry`, and every theorem depends on the standard axioms
  `propext`, `Classical.choice` and `Quot.sound` only. Anything else is not proved.
- `reason`: empty when proved, otherwise why not, such as `compile_error`, `no_toolchain`, `timeout`, `sorry` or
  `nonstandard_axiom:<name>`.
- `messages`: what Lean reported, errors first, each with `severity`, `line` (from 1), `column` (from 0),
  `end_line`, `end_column` and `text`.
- `theorems`: each theorem of the file with its `axioms` and whether it is `proved`. A theorem that is missing
  from the list is not proved. The list is empty when Lean's audit of the theorems did not run, as when nothing
  was compiled, after a time-out or after a compile that stopped before the end of the file.
- `seconds`: the compile's wall time, null when nothing was compiled; `toolchain`: the Lean and Mathlib versions.

```python
gcd = call_tool("mathforge.ntheory", {"operation": "integer_gcd", "arguments": {"a": 12, "b": 18}})
reply = call_tool("mathforge.lean_export", {"result": gcd.payload["handle"]})
assert not reply.is_error and reply.payload["report"] is None
lean = reply.payload["lean"]
assert "Int.gcd 12 18 = 6" in lean["source"] and lean["imports"] == ["Mathlib"]
assert [theorem["proves"] for theorem in lean["theorems"]] == ["gcd(12, 18) = 6"]

checked = call_tool("mathforge.lean_export", {"result": gcd.payload["result"], "check": True})
report = checked.payload["report"]
assert not checked.is_error and report["status"] in ("ok", "unavailable")
assert report["proved"] == (report["status"] == "ok")
```

A compile that does not prove is a report, not an error: the call succeeds, and `proved` and `reason` say what
happened. A result that cannot be exported is an error with the code `not_exportable`, stage `export`, field
`result`, and one of these reasons:

| Reason | When |
| --- | --- |
| `unsupported_operation` | No exporter states the result's operation; the first next action lists the operations that have one |
| `not_verified` | `mathforge.verify` does not verify the result, so it states nothing to prove |
| `no_value` | The result has no value, as a failed or deferred one |
| `not_a_result` | The document is no Result, as the `RealFunction` of `mathforge.parse_function` |
| `no_request` | The Result names no operation request |
| `out_of_scope` | The operation's Lean statement does not cover this input or value; `message` says why |
| `too_large` | A number or the source is beyond a fixed limit of the export |

```python
mean = call_tool("mathforge.stats", {"operation": "mean", "arguments": {"data": [1, 2]}})
refused = call_tool("mathforge.lean_export", {"result": mean.payload["handle"]})
error = refused.payload["error"]
assert refused.is_error and refused.payload["lean"] is None
assert (error["code"], error["reason"], error["stage"]) == ("not_exportable", "unsupported_operation", "export")
assert "integer_gcd" in error["next_actions"][0]
```

`mathforge.lean_check` compiles a Lean source that the client wrote, of at most 262144 bytes in UTF-8, and returns
the same `report`. It audits only the theorems that the source names. Lean runs code while it compiles, and the
source does not run in a sandbox: before Lean starts, a scan rejects every construct known to run code at compile
time, such as `#eval`, `run_cmd`, `elab` and `open Lean`, with the status `rejected`, but a scan cannot exclude every
route. The tool is therefore **disabled unless the server's environment sets `MATHFORGE_LEAN_SOURCES` to `1`**,
which the server reads on every call. Otherwise the call neither scans nor compiles and returns the error with the
code `disabled` and the reason `lean_sources_disabled`, whose next actions say how to enable the tool, what that
risks, and that `mathforge.lean_export` with `check: true` checks MathForge results, whose Lean source MathForge
writes itself. That tool is always enabled.

```python
import os

reply = call_tool("mathforge.lean_check", {"source": "theorem t : True := trivial"})
if os.environ.get("MATHFORGE_LEAN_SOURCES") != "1":
    error = reply.payload["error"]
    assert reply.is_error and reply.payload["report"] is None
    assert (error["code"], error["reason"]) == ("disabled", "lean_sources_disabled")
```

To turn it on, give the server the variable in its client configuration, and only where every client of the
server may run code on that machine:

```json
{
  "mcpServers": {
    "mathforge": {
      "command": "mathforge-mcp",
      "args": [],
      "env": {"MATHFORGE_LEAN_SOURCES": "1"}
    }
  }
}
```

Then `{"source": "#eval 1"}` returns a report with the status `rejected` and the reason `unsafe_source:#eval`,
without an error and without starting Lean. A source that Lean compiles without an error is still not proved when
it declares an axiom of its own, even one that no theorem uses, or defines no theorem. Here the variable is set in
the process that runs the tools, as the configuration above sets it for the server, and restored afterwards:

```python
saved = os.environ.get("MATHFORGE_LEAN_SOURCES")
os.environ["MATHFORGE_LEAN_SOURCES"] = "1"
try:
    rejected = call_tool("mathforge.lean_check", {"source": "#eval 1"})
    axiom = call_tool("mathforge.lean_check", {"source": "axiom extra : 1 = 2\n\ntheorem t : True := trivial\n"})
    empty = call_tool("mathforge.lean_check", {"source": "def one : Nat := 1\n"})
finally:
    if saved is None:
        del os.environ["MATHFORGE_LEAN_SOURCES"]
    else:
        os.environ["MATHFORGE_LEAN_SOURCES"] = saved
report = rejected.payload["report"]
assert not rejected.is_error and (report["status"], report["reason"]) == ("rejected", "unsafe_source:#eval")
for reply, reason in ((axiom, "nonstandard_axiom:extra"), (empty, "no_theorem")):
    report = reply.payload["report"]
    assert not reply.is_error and not report["proved"] and report["status"] in ("ok", "unavailable")
    if report["status"] == "ok":
        assert report["reason"] == reason
axiom_report = axiom.payload["report"]
if axiom_report["status"] == "ok":
    assert axiom_report["theorems"] == [{"name": "t", "axioms": [], "proved": True}]
```

The theorem `t` itself depends on no axiom, yet the file is not proved, because it declares `extra`.

A compile takes as long as Lean needs, about 20 seconds or more for the import of Mathlib alone, and the call waits
for it: give the client a request timeout above `timeout_seconds`. At `timeout_seconds` the server stops the
compiler and every process it started, and the report's status is `timeout`. The first compile of a server process
also looks the Lean installation up once, which takes up to two more minutes in the worst case. The server runs the
compiles in a worker of their own, one at a time, and the rest of a Lean tool's call (the checks of its arguments,
its handle and the export) as it runs every other tool. So while a compile runs, the other tools answer, and so does
every call of the Lean tools that does not compile, such as a disabled `lean_check`, invalid arguments or a result
that cannot be exported; only a second compile waits for the first.

The response stays within the response byte limit. The `source` of a document is never cut. When the messages of a
report would exceed the limit, the last ones are left out and a final `information` message says how many; a
response that would exceed the limit even without messages is the error `response_too_large`.

## Understand the result

Computation tools return a structured wrapper containing:

- `api_version`: adapter response contract version, independent of mathematical JSON.
- `result`: the unchanged `to_data(Result)` envelope, `to_data(RealFunction)` for `parse_function`, or `to_data(VerificationReport)` for `verify`.
- `handle`: the [handle](#pass-a-result-on-by-its-handle) of `result`, or null when `result` is null.
- `text`, `latex`: exact human-readable presentation, not replacement evidence.
- `symbols`: explicit name/UUID records for reuse through `symbol_ids`.
- `error`: stage, code, message, available field/source-span information, a reason and the next actions, or null.

`capabilities` instead returns its own descriptive metadata object, which lists every
tool, the area tools, the catalog and the Lean tools included, and each operation with its `mcp_tool`
(null when no tool runs it). `catalog` returns its own listing, described above, and the Lean tools
return the documents and reports described under [Check results with Lean](#check-results-with-lean). For the
operations of v0.7, `capabilities` names `mathforge.compute`, as its frozen v0.7 entries do,
while the catalog names the typed area tool; both tools run them. Tools declare
input/output schemas. Structured results are also supplied as JSON text content
for compatible clients. No expression or certificate is silently truncated.

Symbol identities are request-local. Supply the returned UUIDs on later calls
when identity must be preserved; fresh calls need not have equal content hashes.
For the v0.7 tools, only declared variables may appear in `symbol_ids` or input
text. An area tool also accepts `symbol_ids` entries that its request does not use.

`NO_SOLUTION` is a successful mathematical outcome. A finite/infinite limit or
`does_not_exist` is likewise a completed value, without the MCP error flag.
An unsupported elementary integral or limit may instead complete with
`outcome=NO_CONCLUSION`, `value=null` and an explicit `deferred` request. This is
not an MCP execution error and makes no claim of divergence or nonexistence.
The deferred source, bounds or limit direction remain linked to the request.
An operation added since v0.8 that reaches no verified answer reports a generic
`Unevaluated` record in the same field, with its kind, the request and a reason
code, under the same `NO_CONCLUSION` outcome.
Unsupported operations,
invalid input and computation failures set the MCP error flag while retaining
any core `Result`. A successfully obtained `FAILED` or `UNKNOWN` verification
report is not a tool execution error. A presentation failure retains the canonical
result and reports its presentation stage separately.

`verify` accepts only a complete v1/v2/v3/v4/v5/v6 MathForge **Result envelope**, not a string,
Workspace or arbitrary mathematical object. It rechecks mathematical claims;
stored verification labels are not trusted.

### Read the reason of an error

Every error object, also those of the catalog and the Lean tools, has eight keys: `stage`, `code`, `message`, `field`, `start` and `end` as
before, and two more. `reason` is a stable snake_case code that says what kind of failure it is, and `next_actions`
is a list, possibly empty, of short instructions that an agent may follow next. Both derive from the error's code,
stage and field, never from its message, and the same call gives the same ones. The `error` of a core Result, its
`ErrorInfo`, keeps its code and message only. A deferred result (`NO_CONCLUSION`) is no error and has no reason here;
its `Unevaluated` record carries its own.

| Reason | When | Next actions |
| --- | --- | --- |
| `invalid_input` | An argument is malformed or out of the operation's domain | See the operation's arguments in `mathforge.catalog` (its name as `query`), or the tool's input schema; correct the field, or, when `field` is null, the inputs that `message` names |
| `unknown_operation` | `operation` names no operation of the area tool, or of `mathforge.compute` | Find the operation and its tool with `mathforge.catalog` |
| `unknown_tool` | No tool has this name | Find the tool with `mathforge.catalog` |
| `unsupported` | The operation does not cover this input (status `UNSUPPORTED`) | Find an operation that covers it with `mathforge.catalog` |
| `resource_limit_exceeded` | A limit of the request, the transport or a parser ran out | Retry with larger limits, each at most its default, or a smaller input; only a smaller input when the limits are already the defaults or the cap is fixed (the request and text sizes, the parser's limits, the variable count) |
| `limit_out_of_range` | A `limits` field is not a positive integer up to its default | Give each field a value up to its default (`mathforge.capabilities` lists them) |
| `response_too_large` | The full result exceeds the response byte limit | Retry with a smaller input or smaller calls |
| `presentation_failed` | Text or LaTeX rendering failed; `result` is kept | Use the canonical `result` |
| `unknown_handle` | The server holds no document with this handle | Repeat the call that returned it and pass the new handle, or send the argument in its friendly form (for `mathforge.compute`, the operand's canonical envelope) |
| `invalid_symbol_ids`, `invalid_symbol_table` | `symbol_ids` is malformed or names identities twice | Pass `symbol_ids` copied from an earlier response's `symbols` |
| `symbol_conflict` | One symbol identity appears under two names or two sets of metadata | Pass `symbol_ids` from the earlier response's `symbols` and use those names |
| `symbol_mismatch` | An operation refused arguments in which one name stands for two symbol identities, as a handle beside text of a call without `symbol_ids` gives (code `invalid_input`) | Pass `symbol_ids` from the earlier response's `symbols` |
| `invalid_document` | An envelope is not a valid MathForge document (code `invalid_serialization`) | Send the envelope exactly as returned, or its handle where the tool takes one; `mathforge.verify` takes the whole Result document only |
| `parse_syntax` | Mathematical text does not parse | Correct the text at `start`..`end` of the field |
| `unknown_symbol` | Text uses an undeclared name | Declare every name in `variables` or `variable`; for a number field, write closed text without names |
| `lean_sources_disabled` | `mathforge.lean_check` was called while the server's environment does not set `MATHFORGE_LEAN_SOURCES=1` (code `disabled`) | Enable it in the server's environment, knowing the risk, or check a MathForge result with `mathforge.lean_export` and `check: true` |
| `unsupported_operation`, `not_verified`, `no_value`, `not_a_result`, `no_request`, `out_of_scope`, `too_large` | `mathforge.lean_export` cannot export the result (code `not_exportable`; see [Check results with Lean](#check-results-with-lean)) | For `unsupported_operation`, export a result of an operation that the first next action lists; otherwise as the next actions say |

Any other code, such as `division_by_zero`, `singular_matrix` or `execution_error`, is its own reason, with no next
actions. A client should branch on `reason` and treat an unknown one as it would its `code`.

```python
reply = call_tool("mathforge.ntheory", {"operation": "binomial", "arguments": {"n": 10, "k": 3}})
error = reply.payload["error"]
assert (error["code"], error["field"], error["reason"]) == ("invalid_input", "operation", "unknown_operation")
assert error["next_actions"] == ["call mathforge.catalog with a query to find the operation and the tool that runs it"]

reply = call_tool("mathforge.solve", {"problem": "x=1", "limits": {"max_work": 10**9}})
assert reply.payload["error"]["reason"] == "limit_out_of_range"
```

## Migration note for MCP clients

A v0.7 client keeps working. The changes are additive, and `api_version` stays 1.

- The tool listing and `mathforge.capabilities` show the area tools and the catalog after the thirty curated
  tools, which keep their names, order, input schemas and results. A client that expects exactly thirty tools
  must accept more.
- The result of an operation added since v0.8 is a JSON **v6** envelope (`"version": 6`); `continued_fraction` is the
  first. Results of operations that existed in v0.7 keep the format version they had (1 through 5), also when an
  area tool runs them, so results of format versions 1 through 5 are unchanged. MathForge 0.7 does not read v6
  documents.
- A v6 request names its format version as well, `"version": 6` beside `operation` and `arguments`, so a build
  that does not know the operation still keeps the request's format; requests of the v0.7 operations never do.
- `mathforge.verify` accepts Result envelopes of versions 1 through 6, although its tool description, frozen with
  the rest of the v0.7 surface, still says v1–v5. The `input` and `output` texts of `mathforge.capabilities` are frozen
  too, and name envelope versions 1–5.
- A v6 result whose operation this build does not know, for example one made by a later build, does not verify:
  the report is not verified and holds a single `UNKNOWN` check. The reply is an ordinary response, never an error.
- Since v0.9, the response of every computation tool has a `handle` key beside `result`, and every error object has
  `reason` and `next_actions` beside its six keys, whose values do not change. The output schemas list and require
  them. An area tool argument that takes an envelope also takes a handle. The input schemas of the thirty curated
  tools do not change; among them only `mathforge.compute` reads a handle, as an operand: an operand string that
  matches the handle pattern, an `invalid_input` at stage `decoding` before, now resolves or fails with
  `unknown_handle` at stage `input`, although the frozen schema of `mathforge.compute` does not list handles.
- Since v0.10, `mathforge.lean_export` and `mathforge.lean_check` follow `mathforge.catalog` at the end of the tool
  listing and of `mathforge.capabilities`, which describes them; no earlier tool, schema or result changes. Each has
  its own output schema. `mathforge.lean_check` is listed even while it is disabled.

```python
from mathforge.deferred import Reason, Unevaluated

request = mf.OperationRequest("operation_of_a_later_build", (("value", 1),), version=6)
later = mf.Result(execution_status=mf.ExecutionStatus.COMPLETED, outcome=mf.Outcome.NO_CONCLUSION,
                  completeness=mf.Completeness.UNKNOWN, method=request.operation, request=request,
                  deferred=Unevaluated("evaluate", request, Reason("no_applicable_rule")))
document = mf.to_data(later)
assert document["version"] == 6 and document["data"]["deferred"]["type"] == "v6_unevaluated"
assert document["data"]["request"]["version"] == 6
reply = call_tool("mathforge.verify", {"result": document})
assert not reply.is_error
report = mf.from_data(reply.payload["result"])
assert not report.verified
assert [check.status for check in report.checks] == [mf.CheckStatus.UNKNOWN]
```

## Resource boundaries

Optional `limits` fields may lower, but never exceed, `ComputationLimits`
defaults. The adapter also bounds request/response size, matrix entries, numbers,
equation/variable counts and parser/renderer work. Input failures before a core
result exists have `result=null`. Oversize results return `response_too_large`
instead of a truncated certificate. A handle counts as the document it stands for,
against the request byte limit and the request's `limits` alike. Larger computations remain available through
the Python API with explicitly supplied finite limits.

## Test the protocol

```sh
python -m pip install -r requirements-mcp.txt
python tools/check_mcp.py
```

The protocol gate uses a real subprocess, checks the advertised tools and actual
calls, and refuses a run where optional integration tests were silently skipped.
