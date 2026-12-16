"""Claim text: parse_claim reads a mathematical claim into the records of mathforge.areas.logic.claims, and
claim_text writes a claim as its canonical ASCII text, which parse_claim reads back to the same claim.

The claim language is provisional: it may grow between releases. Claim text is never executed: it is read by the
tokenizer and the parser below into a validated record tree, which the evaluators of the logic family walk.

Precedence, weakest first; the constructs of one level bind equally:

1. forall B: F, exists B: F (the body F extends as far to the right as it can)
2. F iff G (does not associate: a iff b iff c is an error)
3. F implies G (associates to the right)
4. F or G (to the left)
5. F and G (to the left)
6. not F (a prefix)
7. t = u, t != u, t < u, t <= u, t > u, t >= u, t divides u; a chain a < b <= c means a < b and b <= c
8. t + u, t - u (to the left)
9. t * u, t / u, t // u, t % u, t mod u (to the left; mod is %)
10. -t (a prefix)
11. t ^ u, t ** u (to the right; an exponent may carry a minus, 2^-1; -2^2 is -(2^2))
12. integers, decimals (0.25 is exactly 1/4), names, function calls f(t, ...), parentheses, true, false

Binders B are names in domains, "forall a, b in Z, n in 1..10: F". A domain is a range lo..hi of integers, both ends
included (empty when lo > hi), or N (the integers from 0), Z, Q or R. The ends of a range are integer constants
computed while parsing: integers, + - *, ^ with a constant exponent from 0 to ParseLimits.max_exponent, unary minus
and parentheses (1..10^6, -5..5, 0..2^10 - 1); no names, divisions or functions. The functions are abs, min and max
(two or more arguments), floor, ceil, gcd and lcm (two or more), factorial, binomial; the predicates is_prime,
is_even, is_odd, is_square, is_integer and congruent(a, b, m). The Unicode forms of forall exists in and or not
implies iff <= >= != divides * - N Z Q R are read as well; == is =. The keywords and function names are no names; N,
Z, Q and R name domains only after "in", and are names elsewhere. A name that no binder binds is bound over the
reals, at the top of the claim, in the order of first appearance: (a+b)^2 = a^2 + 2*a*b + b^2 reads as forall a in
R, b in R: ...; claim_text writes the binder out, so that an answer shows the claim that the engine read.

Limits: 16,384 characters of text, 4,096 nodes, depth 32, 1,024 digits per integer and 16 binders
(mathforge.trusted.claims). A call may lower the first four with the fields max_chars, max_nodes, max_depth and
max_integer_digits of mathforge.parsing.ParseLimits, never raise them, and sets the greatest exponent of a range end
with max_exponent, 1,024 by default; the digits of a range end stay bounded whatever the exponent. The depth is half
the default ParseLimits.max_depth, so that a result that holds the claim fits the depth limits of a budget's
inspection and of JSON decoding. Every error is a ParseError of mathforge.parsing with the zero-based, half-open
character span of the offending text; an exceeded limit also carries parse_limit = True. A budget that runs out while
the claim is read raises its ResourceLimitError, as mathforge.parsing does.

Semantics (each evaluator of the logic family implements it on its own). Values are exact rationals; "undefined"
is no value, and evaluation stops there:

- add sub mul neg abs min max, floor and ceil (to an integer), and the comparisons are exact and always defined;
- a / b is undefined for b = 0;
- a ^ e for an integer e >= 0 is a**e (0^0 = 1), for e < 0 and a != 0 (1/a)**(-e); undefined when e is no integer,
  and when e < 0 and a = 0;
- a // b and a % b are floor(a / b) and a - b*floor(a / b) (the remainder takes the divisor's sign: -7 % 3 = 2,
  7 % -3 = -2); undefined when a or b is no integer, or b = 0;
- gcd and lcm are >= 0, gcd(0, 0) = 0, lcm with a zero argument is 0; undefined for a non-integer argument;
- factorial(n) is n!, undefined for a non-integer n or n < 0; binomial(n, k) is 0 for k < 0 or k > n, undefined for
  non-integers or n < 0;
- a divides b when b = k*a for an integer k (0 divides 0, 0 does not divide 5); congruent(a, b, m) is m divides a -
  b; is_even, is_odd, is_square (n >= 0 and isqrt(n)**2 = n) and is_prime (false below 2) are undefined for a
  non-integer; is_prime(n) for n >= trusted.primes.DETERMINISTIC_BELOW is not undefined but not decided: the claim
  gets no conclusion; is_integer(q) is always defined;
- not and iff evaluate both sides; and, or and implies evaluate from left to right and skip the right side when the
  left decides;
- forall v in lo..hi: F tries v = lo, lo + 1, ..., hi in turn, false at the first false body, true on an empty range;
  exists v in lo..hi: F is true at the first true body, false on an empty range.

Every verdict reached by this order equals the value in Kleene's strong three-valued logic; the order only decides
when an undefined term stops the evaluation. forall n in 0..10: n != 0 implies n / n = 1 is true, forall n in 0..10:
n / n = 1 undefined, and forall n in -1..10: n / n = 2 false (n = -1 decides before n = 0 is reached).

Infinite domains. The head block of a claim is the run of binders at its top that carry the quantifier of the first.
When it binds a name in N, Z, Q or R, its points have no order, and the verdict is the value in Kleene's strong
three-valued logic:

- forall is true when the body is defined and true at every point, false when the body is defined and false at
  some point, and has no verdict otherwise;
- exists is true when the body is defined and true at some point, false when the body is defined and false at every
  point, and has no verdict otherwise.

The body's value at a point follows the rules above: and, or and implies from left to right, the range quantifiers
inside the body in turn. A head block of ranges alone keeps the order of the ranges. So forall x in R: x / x = 1 has
no verdict (undefined at 0, true elsewhere), and neither has exists x in R: x / x = 2; forall x in R: x / x = 2 is
false (x = 1 is defined and false there); and forall n in 0..10: n / n = 2 is undefined, as above (n = 0 comes
first).

A point is written in one form: an integer value is an exact int, whatever the domain (it lies in a range lo..hi
when lo <= v <= hi, in N when v >= 0, and in Z, Q and R always); a value of Q or R that is no integer is a
mathforge.model.Rational in lowest terms with a denominator greater than 1 (Rational(2, 1) is not that form: 2 is);
an irrational algebraic value is a mathforge.algebraic.RealAlgebraicRoot, and only in a verdict by real_cells.
"""

from __future__ import annotations

from math import gcd

from .areas.logic.claims import RESERVED, Claim, ClaimBinder, ClaimNode, ClaimVariable
from .errors import InvalidInput, MathForgeError
from .limits import ResourceLimitError
from .parsing import ParseError, ParseLimits

__all__ = ["parse_claim", "claim_text"]

# Unicode forms: (token kind, text). A keyword comes as a name token that carries the keyword.
_UNICODE = {"∀": ("name", "forall"), "∃": ("name", "exists"), "∈": ("name", "in"), "∧": ("name", "and"),
            "∨": ("name", "or"), "¬": ("name", "not"), "→": ("name", "implies"), "⇒": ("name", "implies"),
            "↔": ("name", "iff"), "⇔": ("name", "iff"), "≤": ("<=", "<="), "≥": (">=", ">="), "≠": ("!=", "!="),
            "∣": ("name", "divides"), "·": ("*", "*"), "×": ("*", "*"), "−": ("-", "-"),
            "ℕ": ("domain", "N"), "ℤ": ("domain", "Z"), "ℚ": ("domain", "Q"), "ℝ": ("domain", "R")}
_PAIRS = {"**": "^", "==": "=", "!=": "!=", "<=": "<=", ">=": ">=", "//": "//", "..": ".."}
_SINGLES = frozenset("+-*/%^(),:=<>")
# Binding powers of the infix operators; a name token's key is its keyword.
_INFIX = {"iff": 20, "implies": 30, "or": 40, "and": 50, "=": 70, "!=": 70, "<": 70, "<=": 70, ">": 70, ">=": 70,
          "divides": 70, "+": 80, "-": 80, "*": 90, "/": 90, "//": 90, "%": 90, "mod": 90, "^": 110}
_BINARY = {"iff": "iff", "implies": "implies", "or": "or", "and": "and", "+": "add", "-": "sub", "*": "mul",
           "/": "div", "//": "floordiv", "%": "mod", "mod": "mod", "^": "pow"}
_RELATIONS = {"=": "eq", "!=": "ne", "<": "lt", "<=": "le", ">": "gt", ">=": "ge", "divides": "divides"}
_FUNCTIONS = frozenset({"abs", "min", "max", "floor", "ceil", "gcd", "lcm", "factorial", "binomial", "is_prime",
                        "is_even", "is_odd", "is_square", "is_integer", "congruent"})
_DOMAINS = frozenset({"N", "Z", "Q", "R"})
_NOT_IN_BOUNDS = frozenset({"/", "//", "%"})


def _error(text: str, start: int, end: int, message: str, *, limit: bool = False) -> ParseError:
    error = ParseError(message, text=text, start=start, end=end)
    if limit:
        error.parse_limit = True  # A limit of the language, as mathforge.parsing marks its own.
    return error


def _tokenize(text: str, digits: int) -> list[tuple[str, str, int, int]]:
    """(kind, text, start, end) tokens and a final ("end", "", n, n). Kinds: "int", "decimal", "name" (also every
    keyword, ASCII or Unicode), "domain" (the Unicode domain letters) and the operators by their ASCII text."""
    tokens: list[tuple[str, str, int, int]] = []
    position, length = 0, len(text)
    while position < length:
        char = text[position]
        if char.isspace():
            position += 1
            continue
        start = position
        if "0" <= char <= "9":
            while position < length and "0" <= text[position] <= "9":
                position += 1
            kind = "int"
            if position < length and text[position] == ".":
                following = text[position + 1:position + 2]
                if "0" <= following <= "9" and following:
                    position += 1
                    while position < length and "0" <= text[position] <= "9":
                        position += 1
                    kind = "decimal"
                elif following != ".":
                    raise _error(text, position, position + 1, "A decimal point is followed by digits")
            if position - start - (kind == "decimal") > digits:
                raise _error(text, start, position, f"Claim limit exceeded: an integer has at most {digits} digits",
                             limit=True)
            tokens.append((kind, text[start:position], start, position))
            continue
        if "A" <= char <= "Z" or "a" <= char <= "z":
            position += 1
            while position < length and (text[position].isascii() and (text[position].isalnum()
                                                                        or text[position] == "_")):
                position += 1
            tokens.append(("name", text[start:position], start, position))
            continue
        pair = _PAIRS.get(text[position:position + 2])
        if pair is not None:
            tokens.append((pair, pair, start, position + 2))
            position += 2
            continue
        if char in _SINGLES:
            tokens.append((char, char, start, position + 1))
            position += 1
            continue
        unicode = _UNICODE.get(char)
        if unicode is not None:
            tokens.append((unicode[0], unicode[1], start, position + 1))
            position += 1
            continue
        raise _error(text, start, start + 1, "Unexpected character in claim text")
    tokens.append(("end", "", length, length))
    return tokens


class _Parser:
    """A Pratt parser over the tokens. An item is (node, sort, start, end, depth, nodes): the record, "term" or
    "formula", its span, the depth and the node count of its tree. Nested constructs go through enter(), which bounds
    the frames by 2 * max_depth + 8: each level of a canonical text takes at most two (an operand and its
    parentheses), so every valid claim parses, and no text recurses beyond the bound."""

    def __init__(self, text: str, limits: ParseLimits, table) -> None:
        self.text = text
        self.max_nodes = min(limits.max_nodes, table.MAX_NODES)
        self.max_depth = min(limits.max_depth, table.MAX_DEPTH)
        self.max_digits = min(limits.max_integer_digits, table.MAX_DIGITS)
        self.max_exponent = limits.max_exponent
        self.max_binders = table.MAX_BINDERS
        self.max_chars = table.MAX_CHARS
        self.table = table
        self.bound_limit = 10 ** self.max_digits  # |range end| < 10**digits
        self.tokens = _tokenize(text, self.max_digits)
        self.position = 0
        self.frames = 0
        self.max_frames = 2 * self.max_depth + 8
        self.scope: list[str] = []  # the names bound around the current position
        self.free: dict[str, tuple[int, int]] = {}  # free names, first occurrence, in order
        self.binders: list[tuple[str, int, int]] = []  # every explicit binder's name and span
        self.spans: dict[int, tuple[int, int]] = {}  # id of each ClaimVariable -> its span

    # -- helpers --------------------------------------------------------------------------------------------------

    @property
    def token(self) -> tuple[str, str, int, int]:
        return self.tokens[self.position]

    def syntax(self, token, message: str) -> ParseError:
        return _error(self.text, token[2], token[3], message)

    def limit(self, start: int, end: int, what: str) -> ParseError:
        return _error(self.text, start, end, f"Claim limit exceeded: {what}", limit=True)

    def enter(self) -> None:
        self.frames += 1
        if self.frames > self.max_frames:
            token = self.token
            raise self.limit(token[2], token[3], f"nesting deeper than {self.max_frames} levels")

    def expect(self, kind: str, message: str):
        token = self.token
        if token[0] != kind:
            raise self.syntax(token, message)
        self.position += 1
        return token

    def need(self, item, sort: str) -> None:
        if item[1] != sort:
            found = "a formula" if item[1] == "formula" else "a term"
            wanted = "a formula (a comparison, a predicate, true, false or a connective)" if sort == "formula" else \
                "a term (a number, a name or an arithmetic expression)"
            raise _error(self.text, item[2], item[3], f"Expected {wanted} here, found {found}")

    def build(self, head: str, items, start: int, end: int, sort: str):
        depth = 1 + max((item[4] for item in items), default=0)
        nodes = 1 + sum(item[5] for item in items)
        if depth > self.max_depth:
            raise self.limit(start, end, f"a claim has a depth of at most {self.max_depth}")
        if nodes > self.max_nodes:
            raise self.limit(start, end, f"a claim has at most {self.max_nodes} nodes")
        try:
            node = ClaimNode(head, tuple(item[0] for item in items))
        except InvalidInput as cause:  # The checks above should leave nothing for the record to refuse.
            raise _error(self.text, start, end, str(cause)) from cause
        return node, sort, start, end, depth, nodes

    @staticmethod
    def key(token) -> str | None:
        kind = token[0]
        if kind == "name":
            return token[1] if token[1] in _INFIX else None
        return kind if kind in _INFIX else None

    # -- formulas and terms ---------------------------------------------------------------------------------------

    def expression(self, minimum: int):
        self.enter()
        try:
            left = self.prefix()
            while True:
                key = self.key(self.token)
                if key is None:
                    return left
                power = _INFIX[key]
                if power < minimum:
                    return left
                if power == 70:
                    left = self.chain(left)
                    continue
                want = "formula" if power <= 50 else "term"
                self.need(left, want)
                self.position += 1
                right = self.expression(power if key in ("implies", "^") else power + 1)
                self.need(right, want)
                left = self.build(_BINARY[key], (left, right), left[2], right[3], want)
                if key == "iff" and self.key(self.token) == "iff":
                    raise self.syntax(self.token, "iff does not associate: write (a iff b) iff c or a iff (b iff c)")
        finally:
            self.frames -= 1

    def chain(self, left):
        """t0 r1 t1 r2 t2 ...: the comparisons r1(t0, t1), r2(t1, t2), ... joined by "and" from the left."""
        self.need(left, "term")
        links = []
        previous = left
        while True:
            key = self.key(self.token)
            if key not in _RELATIONS:
                break
            self.position += 1
            right = self.expression(71)
            self.need(right, "term")
            links.append(self.build(_RELATIONS[key], (previous, right), previous[2], right[3], "formula"))
            previous = right
        result = links[0]
        for link in links[1:]:
            result = self.build("and", (result, link), result[2], link[3], "formula")
        return result

    def prefix(self):
        token = self.token
        kind, text, start, end = token
        if kind == "int":
            self.position += 1
            return int(text), "term", start, end, 1, 1
        if kind == "decimal":
            self.position += 1
            whole, _, fraction = text.partition(".")
            numerator, denominator = int(whole + fraction), 10 ** len(fraction)
            divisor = gcd(numerator, denominator)
            numerator, denominator = numerator // divisor, denominator // divisor
            if denominator == 1:
                return numerator, "term", start, end, 1, 1
            return self.build("div", ((numerator, "term", start, end, 1, 1), (denominator, "term", start, end, 1, 1)),
                              start, end, "term")
        if kind == "-":
            self.position += 1
            operand = self.expression(100)
            self.need(operand, "term")
            if type(operand[0]) is int:  # neg of a literal is the negative literal
                return -operand[0], "term", start, operand[3], 1, 1
            return self.build("neg", (operand,), start, operand[3], "term")
        if kind == "(":
            self.position += 1
            inner = self.expression(0)
            close = self.expect(")", "Expected ) to close the parenthesis")
            return inner[0], inner[1], start, close[3], inner[4], inner[5]
        if kind == "name":
            if text in ("forall", "exists"):
                return self.quantifier()
            if text == "not":
                self.position += 1
                operand = self.expression(60)
                self.need(operand, "formula")
                return self.build("not", (operand,), start, operand[3], "formula")
            if text in ("true", "false"):
                self.position += 1
                return self.build(text, (), start, end, "formula")
            if text in _FUNCTIONS:
                return self.call()
            if text in RESERVED:
                raise self.syntax(token, f"Expected a term or a formula, found the keyword {text}")
            self.position += 1
            if self.token[0] == "(":
                raise self.syntax(token, f"{text} is no function of the claim language")
            return self.variable(token)
        if kind == "domain":
            raise self.syntax(token, f"{text} names a domain only after in")
        if kind == "end":
            raise self.syntax(token, "The claim ends where a term or a formula belongs")
        raise self.syntax(token, f"Expected a term or a formula, found {text}")

    def variable(self, token):
        name = token[1]
        node = ClaimVariable(name)
        self.spans[id(node)] = (token[2], token[3])
        if name not in self.scope and name not in self.free:
            self.free[name] = (token[2], token[3])
        return node, "term", token[2], token[3], 1, 1

    def call(self):
        name = self.token
        self.position += 1
        self.expect("(", f"Expected ( after {name[1]}")
        arguments = []
        if self.token[0] == ")":
            close = self.token
            self.position += 1
        else:
            while True:
                arguments.append(self.expression(0))
                if self.token[0] == ",":
                    self.position += 1
                    continue
                close = self.expect(")", f"Expected , or ) in the arguments of {name[1]}")
                break
        kind, least, most = self.table.HEADS[name[1]]
        if len(arguments) < least or (most is not None and len(arguments) > most):
            count = str(least) if least == most else f"at least {least}"
            raise self.syntax(name, f"{name[1]} takes {count} argument{'s' if most != 1 else ''}, not "
                                    f"{len(arguments)}")
        for argument in arguments:
            self.need(argument, "term")
        return self.build(name[1], arguments, name[2], close[3], "term" if kind == "term" else "formula")

    def quantifier(self):
        first = self.token
        quantifier = first[1]
        self.position += 1
        binders: list[tuple[str, str, int | None, int | None]] = []
        pushed = 0
        try:
            while True:
                names = []
                while True:
                    token = self.token
                    if token[0] != "name" or token[1] in RESERVED:
                        reserved = token[0] == "name"
                        raise self.syntax(token, f"{token[1]} is a keyword of the claim language, not a name"
                                          if reserved else "Expected the name of a bound variable")
                    if token[1] in self.scope:
                        raise self.syntax(token, f"{token[1]} is bound already by a binder around this one: "
                                                 "rename it")
                    if len(self.binders) >= self.max_binders:
                        raise self.limit(token[2], token[3], f"a claim has at most {self.max_binders} binders")
                    self.scope.append(token[1])
                    pushed += 1
                    self.binders.append((token[1], token[2], token[3]))
                    names.append(token[1])
                    self.position += 1
                    if self.token[0] != ",":
                        break
                    self.position += 1
                token = self.token
                if token[0] != "name" or token[1] != "in":
                    raise self.syntax(token, "Expected in and a domain after the bound names")
                self.position += 1
                domain = self.domain()
                binders.extend((name, *domain) for name in names)
                if self.token[0] != ",":
                    break
                self.position += 1
            self.expect(":", "Expected : before the body of the quantifier")
            body = self.expression(0)
            self.need(body, "formula")
        finally:
            del self.scope[len(self.scope) - pushed:]
        item = body
        for name, domain, low, high in reversed(binders):
            depth, nodes = item[4] + 1, item[5] + 2
            if depth > self.max_depth:
                raise self.limit(first[2], item[3], f"a claim has a depth of at most {self.max_depth}")
            if nodes > self.max_nodes:
                raise self.limit(first[2], item[3], f"a claim has at most {self.max_nodes} nodes")
            node = ClaimNode(quantifier, (ClaimBinder(quantifier, name, domain, low, high), item[0]))
            item = (node, "formula", first[2], item[3], depth, nodes)
        return item

    # -- domains and range bounds ---------------------------------------------------------------------------------

    def domain(self) -> tuple[str, int | None, int | None]:
        token = self.token
        if token[0] == "domain" or (token[0] == "name" and token[1] in _DOMAINS):
            self.position += 1
            return token[1], None, None
        if token[0] == "name":
            raise self.syntax(token, "Expected a domain: N, Z, Q, R or a range lo..hi")
        low = self.bound()[0]
        self.expect("..", "Expected .. between the ends of the range")
        high = self.bound()[0]
        return "range", low, high

    def check_bound(self, value: int, start: int, end: int) -> int:
        if not -self.bound_limit < value < self.bound_limit:
            raise self.limit(start, end, f"a range end has at most {self.max_digits} digits")
        return value

    def bound(self):
        """sum := product (("+" | "-") product)*, as (value, start, end)."""
        self.enter()
        try:
            value, start, end = self.bound_product()
            while self.token[0] in ("+", "-"):
                sign = self.token[0]
                self.position += 1
                right, _, end = self.bound_product()
                value = self.check_bound(value + right if sign == "+" else value - right, start, end)
            return value, start, end
        finally:
            self.frames -= 1

    def bound_product(self):
        """product := unary ("*" unary)*; the size of a product is bounded before it is formed."""
        value, start, end = self.bound_unary()
        while True:
            token = self.token
            if token[0] in _NOT_IN_BOUNDS or (token[0] == "name" and token[1] == "mod"):
                raise self.syntax(token, "A range end takes integer constants with + - * ^ and parentheses only")
            if token[0] != "*":
                return value, start, end
            self.position += 1
            right, _, end = self.bound_unary()
            if value and right and value.bit_length() + right.bit_length() - 1 > self.bound_limit.bit_length():
                raise self.limit(start, end, f"a range end has at most {self.max_digits} digits")
            value = self.check_bound(value * right, start, end)

    def bound_unary(self):
        """unary := "-" unary | power; power := atom ("^" unary)?, so that -2^2 is -(2^2) and 2^3^2 is 2^(3^2)."""
        self.enter()
        try:
            token = self.token
            if token[0] == "-":
                self.position += 1
                value, _, end = self.bound_unary()
                return -value, token[2], end
            base, start, end = self.bound_atom()
            if self.token[0] != "^":
                return base, start, end
            self.position += 1
            exponent, exponent_start, end = self.bound_unary()
            if exponent < 0:
                raise _error(self.text, exponent_start, end, "A range end takes no negative exponent")
            if exponent > self.max_exponent:
                raise self.limit(exponent_start, end, f"an exponent is at most {self.max_exponent}")
            if abs(base) >= 2 and (base.bit_length() - 1) * exponent + 1 > self.bound_limit.bit_length():
                raise self.limit(start, end, f"a range end has at most {self.max_digits} digits")
            return self.check_bound(base ** exponent, start, end), start, end
        finally:
            self.frames -= 1

    def bound_atom(self):
        token = self.token
        if token[0] == "int":
            self.position += 1
            return self.check_bound(int(token[1]), token[2], token[3]), token[2], token[3]
        if token[0] == "(":
            self.position += 1
            value = self.bound()[0]
            close = self.expect(")", "Expected ) to close the parenthesis")
            return value, token[2], close[3]
        if token[0] == "decimal":
            raise self.syntax(token, "A range end is an integer")
        if token[0] in ("name", "domain"):
            raise self.syntax(token, "A range end takes integer constants only: no names or functions")
        raise self.syntax(token, "Expected an integer range end")

    # -- the claim ------------------------------------------------------------------------------------------------

    def claim(self) -> Claim:
        item = self.expression(0)
        token = self.token
        if token[0] != "end":
            raise self.syntax(token, "A range lo..hi belongs after in" if token[0] == ".."
                              else "Expected the end of the claim")
        self.need(item, "formula")
        for name, start, end in self.binders:
            if name in self.free:
                raise _error(self.text, start, end, f"{name} is bound here and free elsewhere, where it is bound over "
                                                    "R at the top of the claim: rename one of them")
        whole = (0, len(self.text))
        free = list(self.free.items())
        if len(self.binders) + len(free) > self.max_binders:
            start, end = free[self.max_binders - len(self.binders)][1]
            raise self.limit(start, end, f"a claim has at most {self.max_binders} binders, its free names included")
        node, depth, nodes = item[0], item[4], item[5]
        for name, _ in reversed(free):
            depth, nodes = depth + 1, nodes + 2
            node = ClaimNode("forall", (ClaimBinder("forall", name, "R"), node))
        if depth > self.max_depth:
            raise self.limit(*whole, f"a claim has a depth of at most {self.max_depth}, its free names included")
        if nodes > self.max_nodes:
            raise self.limit(*whole, f"a claim has at most {self.max_nodes} nodes, its free names included")
        self.integer_operands(node)
        if len(_body_text(node)) > self.max_chars:
            raise self.limit(*whole, f"the canonical text of a claim has at most {self.max_chars} characters")
        try:
            return Claim(node)
        except InvalidInput as cause:  # The checks above should leave nothing for the record to refuse.
            raise _error(self.text, *whole, str(cause)) from cause

    def integer_operands(self, body: ClaimNode) -> None:
        """The static type rule, with the span of the first offending variable: no variable bound in Q or R in an
        operand of a head that takes integers only."""
        integer_heads, free = self.table.INTEGER_HEADS, self.free
        pending: list[tuple[object, dict[str, str], str | None]] = [(body, {}, None)]
        while pending:
            part, scope, integer = pending.pop()
            if type(part) is ClaimVariable:
                domain = scope.get(part.name)
                if integer is not None and domain in ("Q", "R"):
                    start, end = self.spans.get(id(part), (0, len(self.text)))
                    origin = ", being free," if part.name in free else ""
                    raise _error(self.text, start, end, f"{integer} takes integers, but {part.name}{origin} is "
                                                        f"bound in {domain}: bind {part.name} in Z or N")
            elif type(part) is ClaimNode:
                if part.head in ("forall", "exists"):
                    binder = part.parts[0]
                    inner = dict(scope)
                    inner[binder.name] = binder.domain
                    pending.append((part.parts[1], inner, None))
                else:
                    below = part.head if part.head in integer_heads else integer
                    pending.extend((child, scope, below) for child in reversed(part.parts))


def parse_claim(text: str, *, limits: ParseLimits | None = None) -> Claim:
    """The Claim that a claim text states; ParseError, with the span of the offending text, for any other text.

    limits may lower the limits of the language (max_chars, max_nodes, max_depth and max_integer_digits), never raise
    them, and sets the greatest exponent of a range end (max_exponent); a range end has at most 1,024 digits whatever
    the exponent. ResourceLimitError when the active budget runs out while the claim is read."""
    if type(text) is not str:
        raise ParseError("Claim text is a str")
    if limits is not None and type(limits) is not ParseLimits:
        raise ParseError("limits must be ParseLimits or None")
    from .trusted import claims as table  # On first use: importing mathforge loads no trusted module.
    syntax = ParseLimits() if limits is None else limits
    characters = min(syntax.max_chars, table.MAX_CHARS)
    if len(text) > characters:
        raise _error(text, characters, len(text), f"Claim limit exceeded: claim text has at most {characters} "
                                                  "characters", limit=True)
    try:
        return _Parser(text, syntax, table).claim()
    except (ParseError, ResourceLimitError):  # A budget that runs out is no fault of the text.
        raise
    except RecursionError as cause:  # The frame bound keeps far below the host's limit; this is a safety net.
        raise _error(text, 0, len(text), "Claim limit exceeded: nesting", limit=True) from cause
    except MathForgeError as cause:  # A record refused a piece that the parser let through.
        raise _error(text, 0, len(text), str(cause)) from cause


# -- the canonical text ---------------------------------------------------------------------------------------------

_PRECEDENCE = {"iff": 2, "implies": 3, "or": 4, "and": 5, "not": 6, "eq": 7, "ne": 7, "lt": 7, "le": 7, "gt": 7,
               "ge": 7, "divides": 7, "add": 8, "sub": 8, "mul": 9, "div": 9, "floordiv": 9, "mod": 9, "neg": 10,
               "pow": 11, "forall": 1, "exists": 1}
_SYMBOLS = {"iff": " iff ", "implies": " implies ", "or": " or ", "and": " and ", "eq": " = ", "ne": " != ",
            "lt": " < ", "le": " <= ", "gt": " > ", "ge": " >= ", "divides": " divides ", "add": " + ", "sub": " - ",
            "mul": " * ", "div": " / ", "floordiv": " // ", "mod": " % ", "pow": "^"}
_GUARD = 80  # deeper than any valid claim (depth 32): a forged tree stops here instead of recursing on


def _precedence(part: object) -> int:
    """The precedence level of a printed part: a negative literal binds like a unary minus, other leaves, calls
    and constants like atoms."""
    if type(part) is int:
        return 10 if part < 0 else 12
    if type(part) is ClaimNode:
        return _PRECEDENCE.get(part.head, 12)
    return 12


def _negative(part: object) -> bool:
    return (type(part) is int and part < 0) or (type(part) is ClaimNode and part.head == "neg")


def _domain_text(binder: ClaimBinder) -> str:
    return f"{binder.low}..{binder.high}" if binder.domain == "range" else binder.domain


def _write(part: object, out: list[str], depth: int) -> None:
    if depth > _GUARD:
        raise InvalidInput("A claim is deeper than the claim language allows")
    if type(part) is int:
        out.append(str(part))
        return
    if type(part) is ClaimVariable and type(getattr(part, "name", None)) is str:
        out.append(part.name)
        return
    # A record forged without __init__ lacks its fields: refused, never an AttributeError.
    head, parts = getattr(part, "head", None), getattr(part, "parts", None)
    if type(part) is not ClaimNode or type(head) is not str or type(parts) is not tuple:
        raise InvalidInput("A claim holds ClaimNode, ClaimVariable and int parts")
    if head in ("forall", "exists"):
        binders = []
        while type(part) is ClaimNode and part.head == head:
            binders.append(part.parts[0])
            part = part.parts[1]
        groups: list[tuple[list[str], str]] = []
        for binder in binders:
            domain = _domain_text(binder)
            if groups and groups[-1][1] == domain:
                groups[-1][0].append(binder.name)
            else:
                groups.append(([binder.name], domain))
        out.append(head + " " + ", ".join(", ".join(names) + " in " + domain for names, domain in groups) + ": ")
        _write(part, out, depth + len(binders))
        return
    if head in ("true", "false"):
        out.append(head)
        return
    if head in _FUNCTIONS:
        out.append(head + "(")
        for index, argument in enumerate(parts):
            if index:
                out.append(", ")
            _write(argument, out, depth + 1)
        out.append(")")
        return
    if head == "not":
        out.append("not ")
        _operand(parts[0], out, depth, _precedence(parts[0]) < 6)
        return
    if head == "neg":
        out.append("-")
        _operand(parts[0], out, depth, _precedence(parts[0]) < 10 or _negative(parts[0]))
        return
    level = _PRECEDENCE[head]
    left, right = parts
    if head == "pow":  # to the right: a power on the right needs no parentheses, one on the left does
        left_parentheses, right_parentheses = _precedence(left) < 12, _precedence(right) < 11
    elif head == "iff":  # associates neither way
        left_parentheses, right_parentheses = _precedence(left) <= level, _precedence(right) <= level
    elif head == "implies":  # to the right
        left_parentheses, right_parentheses = _precedence(left) <= level, _precedence(right) < level
    else:  # to the left; a negative right operand of arithmetic is parenthesized to be read easily
        left_parentheses = _precedence(left) < level
        right_parentheses = _precedence(right) <= level or (level >= 8 and _negative(right))
    _operand(left, out, depth, left_parentheses)
    out.append(_SYMBOLS[head])
    _operand(right, out, depth, right_parentheses)


def _operand(part: object, out: list[str], depth: int, parentheses: bool) -> None:
    if parentheses:
        out.append("(")
        _write(part, out, depth + 1)
        out.append(")")
    else:
        _write(part, out, depth + 1)


def _body_text(body: ClaimNode) -> str:
    """The canonical text of a claim body: Claim checks its length against the limit of claim text."""
    out: list[str] = []
    _write(body, out, 1)
    return "".join(out)


def claim_text(claim: Claim) -> str:
    """The canonical ASCII text of a claim, which parse_claim reads back to the same claim: binders written out (free
    names of the input appear as binders over R), consecutive binders of one quantifier in one list, names of one
    domain in one group, the fewest parentheses that keep the tree, and parentheses around a quantifier inside
    another construct and around a negative right operand of arithmetic."""
    if type(claim) is not Claim:
        raise TypeError("claim_text takes a Claim")
    return _body_text(getattr(claim, "body", None))
