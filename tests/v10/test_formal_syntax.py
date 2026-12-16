"""Lean 4 text of exact values (v0.10, the Lean bridge).

mathforge.formal.syntax writes numbers, expressions, polynomials and matrices as Lean terms and names the symbols
and theorems that hold them. A theorem is only as true as its statement, so these tests read the emitted text back
with their own small evaluator of Lean arithmetic, which shares no code with syntax.py, and compare it with
MathForge's own value of the same object at rational points.
"""

from fractions import Fraction
import hashlib
import pickle
import random
import re
import unittest
from unittest.mock import patch
import uuid

import mathforge as mf
from mathforge.formal import syntax
from mathforge.formal.syntax import (
    MAX_DIGITS,
    NotExportable,
    lean_expr,
    lean_int,
    lean_matrix,
    lean_name,
    lean_nat,
    lean_poly,
    lean_rat,
    lean_symbols,
    lean_variable_names,
)

Q = mf.Rational
x = mf.symbol("x")
y = mf.symbol("y")
N = {x.uid: "x", y.uid: "y"}
POINTS = ((Fraction(-3, 2), Fraction(5, 7)), (Fraction(2), Fraction(-1, 3)), (Fraction(0), Fraction(4)))


def P(expression):
    return mf.Polynomial.from_expression(expression, x)


def named(name, number):
    """A symbol with a chosen identity, so that a test fixes the order in which MathForge stores it."""
    return mf.Symbol(name, uid=str(uuid.UUID(int=number)))


def hack(node, **fields):
    """A node whose fields bypass the constructor's validation, as a corrupted or foreign value would."""
    for name, value in fields.items():
        object.__setattr__(node, name, value)
    return node


class LeanSyntaxError(Exception):
    pass


class LeanArithmetic:
    """Reads the arithmetic that syntax.py emits and computes its value, independently of syntax.py.

    Grammar and precedences are Lean 4's (Init/Notation.lean): + and - are infixl 65, * and / infixl 70, ^ infixr 80;
    an exponent is a bare natural numeral, as Monoid.npow takes it. A unary minus is accepted only where syntax.py
    may write one, inside a parenthesized numeric constant: "(-7)" or "(-3 / 4)". A matrix is "!![a, b; c, d]".
    """

    TOKEN = re.compile(r"\s*(?:([0-9]+)|([A-Za-z_][A-Za-z0-9_']*)|(!!\[)|([-+*/^(),;\]]))")
    BINARY = {"+": 65, "-": 65, "*": 70, "/": 70, "^": 80}

    def __init__(self, text, env):
        self.tokens = []
        position = 0
        while position < len(text):
            match = self.TOKEN.match(text, position)
            if match is None or match.end() == position:
                if text[position:].strip():
                    raise LeanSyntaxError(f"unexpected text at {position}: {text[position:]!r}")
                break
            number, name, matrix, symbol = match.groups()
            self.tokens.append(("num", int(number)) if number is not None else ("name", name) if name is not None
                               else ("sym", matrix or symbol))
            position = match.end()
        self.env = env
        self.index = 0

    @classmethod
    def value(cls, text, env=None):
        reader = cls(text, {} if env is None else env)
        result = reader.expression(0)
        reader.finish()
        return result

    @classmethod
    def matrix(cls, text):
        reader = cls(text, {})
        reader.expect("!![")
        rows, row = [], [reader.expression(0)]
        while True:
            kind, token = reader.take()
            if (kind, token) == ("sym", ","):
                row.append(reader.expression(0))
            elif (kind, token) == ("sym", ";"):
                rows.append(row)
                row = [reader.expression(0)]
            elif (kind, token) == ("sym", "]"):
                rows.append(row)
                break
            else:
                raise LeanSyntaxError(f"unexpected {token!r} in a matrix")
        reader.finish()
        return rows

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else ("end", None)

    def take(self):
        token = self.peek()
        if token[0] == "end":
            raise LeanSyntaxError("unexpected end of text")
        self.index += 1
        return token

    def expect(self, symbol):
        if self.take() != ("sym", symbol):
            raise LeanSyntaxError(f"expected {symbol!r}")

    def finish(self):
        if self.peek()[0] != "end":
            raise LeanSyntaxError(f"trailing text from token {self.index}: {self.peek()!r}")

    def expression(self, floor):
        left = self.operand()
        while True:
            kind, token = self.peek()
            if kind != "sym" or token not in self.BINARY or self.BINARY[token] < floor:
                return left
            self.take()
            precedence = self.BINARY[token]
            if token == "^":
                if self.peek()[0] != "num":
                    raise LeanSyntaxError("an exponent must be a natural numeral")
                left = left ** self.expression(precedence)  # Right associative: the right side binds ^ again.
                continue
            right = self.expression(precedence + 1)  # Left associative.
            if token == "+":
                left = left + right
            elif token == "-":
                left = left - right
            elif token == "*":
                left = left * right
            else:
                if right == 0:
                    raise LeanSyntaxError("division by zero")
                left = left / right

    def operand(self):
        kind, token = self.take()
        if kind == "num":
            return Fraction(token)
        if kind == "name":
            if token not in self.env:
                raise LeanSyntaxError(f"unbound name {token!r}")
            return Fraction(self.env[token])
        if token == "(":
            if self.peek() == ("sym", "-"):
                self.take()
                kind, numerator = self.take()
                if kind != "num":
                    raise LeanSyntaxError("a unary minus must stand before a numeral")
                value = Fraction(-numerator)
                if self.peek() == ("sym", "/"):
                    self.take()
                    kind, denominator = self.take()
                    if kind != "num" or denominator == 0:
                        raise LeanSyntaxError("a negative constant's denominator must be a positive numeral")
                    value /= denominator
                self.expect(")")
                return value
            value = self.expression(0)
            self.expect(")")
            return value
        raise LeanSyntaxError(f"unexpected {token!r}")


def mathforge_value(expression, point, symbols=(x, y)):
    bindings = {variable: Q(value.numerator, value.denominator) for variable, value in zip(symbols, point)}
    value = mf.evaluate(expression, bindings)
    if type(value) is not Q:
        raise AssertionError(f"MathForge did not evaluate to a rational: {value!r}")
    return Fraction(value.numerator, value.denominator)


def random_rational(rng):
    return Q(rng.randint(-9, 9), rng.randint(1, 5))


def random_expression(rng, depth, symbols=(x, y)):
    """Trees made both by MathForge's operators and by the raw constructors, which keep every nesting.

    The draws depend only on how many symbols there are, so one seed builds the same tree from other symbols.
    """
    if depth == 0 or rng.random() < 0.2:
        return random_rational(rng) if rng.random() < 0.4 else rng.choice(symbols)
    kind = rng.randrange(7)
    children = [random_expression(rng, depth - 1, symbols) for _ in range(rng.randint(2, 3))]
    if kind == 0:
        return mf.Add(tuple(children))
    if kind == 1:
        return mf.Mul(tuple(children))
    if kind == 2:
        return mf.Pow(children[0], rng.randint(0, 3))
    if kind == 3:
        return children[0] + children[1] - children[-1]
    if kind == 4:
        return children[0] * children[1]
    if kind == 5:
        return children[0] ** rng.randint(0, 3)
    return mf.Mul((random_rational(rng), mf.Add((children[0], mf.Mul((Q(-1), children[1]))))))


class NumberTests(unittest.TestCase):
    def test_integers(self):
        self.assertEqual(lean_int(12), "12")
        self.assertEqual(lean_int(-7), "(-7)")
        self.assertEqual(lean_int(0), "0")
        for value in (True, 1.0, Q(1), "1", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_int(value)
        self.assertEqual(lean_nat(0), "0")
        self.assertEqual(lean_nat(123456), "123456")
        with self.assertRaises(ValueError):
            lean_nat(-1)
        for value in (False, 2.0):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_nat(value)
        with self.assertRaises(NotExportable) as caught:
            lean_int(10 ** 2000)
        self.assertEqual(caught.exception.reason, "too_large")

    def test_digit_limit_is_the_most_digits_a_literal_may_have(self):
        self.assertEqual(MAX_DIGITS, 2000)
        widest = 10 ** MAX_DIGITS - 1
        self.assertEqual(lean_int(widest), "9" * MAX_DIGITS)
        self.assertEqual(lean_int(-widest), "(-" + "9" * MAX_DIGITS + ")")
        self.assertEqual(lean_nat(10 ** (MAX_DIGITS - 1)), "1" + "0" * (MAX_DIGITS - 1))
        too_wide = 10 ** MAX_DIGITS
        attempts = (lambda: lean_int(too_wide), lambda: lean_int(-too_wide), lambda: lean_nat(too_wide),
                    lambda: lean_int(10 ** 6000), lambda: lean_rat(Q(1, too_wide)), lambda: lean_rat(Q(too_wide, 3)),
                    lambda: lean_expr(too_wide * x, N), lambda: lean_expr(mf.Pow(x, too_wide), N),
                    lambda: lean_expr(mf.Mul((Q(10 ** 1000), Q(10 ** 1000), x)), N),
                    lambda: lean_poly(mf.Polynomial((Q(1), Q(-too_wide)), x), "x"),
                    lambda: lean_matrix(mf.Matrix(((1, Q(1, too_wide)),))))
        for index, attempt in enumerate(attempts):
            with self.subTest(index=index), self.assertRaises(NotExportable) as caught:
                attempt()
            self.assertEqual(caught.exception.reason, "too_large")
        with patch.object(syntax, "MAX_DIGITS", 3):
            self.assertEqual(lean_int(-999), "(-999)")
            with self.assertRaises(NotExportable):
                lean_int(1000)

    def test_rationals(self):
        self.assertEqual(lean_rat(Q(3, 4)), "(3 / 4)")
        self.assertEqual(lean_rat(Q(-3, 4)), "(-3 / 4)")
        self.assertEqual(lean_rat(Q(5)), "5")
        self.assertEqual(lean_rat(Q(-5)), "(-5)")
        self.assertEqual(lean_rat(7), "7")
        self.assertEqual(lean_rat(Q(0)), "0")
        self.assertEqual(lean_rat(-7), "(-7)")
        for value in (True, 0.5, Fraction(1, 2), "1/2", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_rat(value)


class ExpressionTests(unittest.TestCase):
    def test_polynomials(self):
        self.assertEqual(lean_poly(P(x ** 2 - 5 * x + 6), "x"), "x ^ 2 - 5 * x + 6")
        self.assertEqual(lean_poly(P(-x ** 3 + Q(1, 2) * x), "x"), "(-1) * x ^ 3 + (1 / 2) * x")
        self.assertEqual(lean_poly(P(Q(-3, 4)), "x"), "(-3 / 4)")
        self.assertEqual(lean_poly(P(x - x), "x"), "0")
        self.assertEqual(lean_poly(mf.Polynomial((), x), "x"), "0")
        self.assertEqual(lean_poly(P(x), "x"), "x")
        self.assertEqual(lean_poly(P(x ** 2 - Q(1, 2) * x), "x"), "x ^ 2 - (1 / 2) * x")
        self.assertEqual(lean_poly(P(-x + 1), "t"), "(-1) * t + 1")
        self.assertEqual(lean_poly(P(Q(-2, 3) * x ** 4 - x ** 2 - 1), "x"), "(-2 / 3) * x ^ 4 - x ^ 2 - 1")
        self.assertEqual(lean_poly(P(2 * x ** 2 + 3), "(n : ℚ)"), "2 * (n : ℚ) ^ 2 + 3")
        for text in ("x + 1", "1", "", " x", "at", "(n", "(a) * (b)", "(x -- )", "x\n"):
            with self.subTest(variable=text), self.assertRaises(ValueError):
                lean_poly(P(x), text)
        for value in (x ** 2, None, mf.Matrix(((1,),))):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_poly(value, "x")

    def test_expressions(self):
        self.assertEqual(lean_expr(x ** 2 - 5 * x + 6, N), "x ^ 2 - 5 * x + 6")
        self.assertEqual(lean_expr((x + 1) ** 3, N), "(x + 1) ^ 3")
        self.assertEqual(lean_expr((x - 1) * (x - 2), N), "(x - 1) * (x - 2)")
        self.assertEqual(lean_expr(-x, N), "(-1) * x")
        self.assertEqual(lean_expr(3 * x * y - Q(1, 2) * y ** 2 + x, N), "3 * x * y - (1 / 2) * y ^ 2 + x")
        self.assertEqual(lean_expr(Q(-3, 4) * x, N), "(-3 / 4) * x")
        self.assertEqual(lean_expr(2 * (x + 1) ** 2 * (x - 3), N), "2 * (x + 1) ^ 2 * (x - 3)")
        self.assertEqual(lean_expr(Q(1, 2), N), "(1 / 2)")
        self.assertEqual(lean_expr(-4, N), "(-4)")
        self.assertEqual(lean_expr(x, N), "x")
        for expression in (mf.sqrt(2) * x, x + mf.sqrt(2), mf.sqrt(3)):
            with self.subTest(expression=str(expression)), self.assertRaises(NotExportable) as caught:
                lean_expr(expression, N)
            self.assertEqual(caught.exception.reason, "out_of_scope")

    def test_parentheses(self):
        cases = (
            (mf.Pow(mf.Mul((Q(2), x)), 3), "(2 * x) ^ 3"),
            (mf.Pow(mf.Pow(x, 2), 3), "(x ^ 2) ^ 3"),
            (mf.Pow(Q(-2), 3), "(-2) ^ 3"),
            (mf.Pow(Q(1, 2), 2), "(1 / 2) ^ 2"),
            (mf.Pow(Q(3), 2), "3 ^ 2"),
            (mf.Pow(mf.Mul((Q(-1), x)), 2), "((-1) * x) ^ 2"),
            (mf.Pow(x, 0), "x ^ 0"),
            (mf.Mul((x, mf.Add((y, Q(-1))))), "x * (y - 1)"),
            (mf.Mul((mf.Pow(x, 2), mf.Add((x, y)))), "(x + y) * x ^ 2"),
            (mf.Add((x, mf.Mul((Q(-2), mf.Add((x, Q(1))))))), "(-2) * (x + 1) + x"),
            (mf.Add((mf.Pow(x, 2), mf.Mul((Q(-1), mf.Pow(mf.Add((x, y)), 2))))), "(-1) * (x + y) ^ 2 + x ^ 2"),
        )
        for expression, text in cases:
            with self.subTest(text=text):
                self.assertEqual(lean_expr(expression, N), text)

    def test_signs_and_coefficients(self):
        cases = (
            (mf.Add((Q(-5), x)), "x - 5"),
            (mf.Add((mf.Mul((Q(-1), x)), Q(-1, 2))), "(-1) * x - (1 / 2)"),
            (mf.Add((mf.Mul((Q(-3, 2), mf.Pow(x, 2))), mf.Mul((Q(-1), y)))), "(-3 / 2) * x ^ 2 - y"),
            (mf.Mul((Q(1), x)), "x"),
            (mf.Mul((Q(1), Q(1))), "1"),
            (mf.Mul((Q(2), x, Q(-3, 4), y)), "(-3 / 2) * x * y"),
            (mf.Mul((Q(-1), mf.Mul((Q(-1), x)))), "x"),
            (mf.Mul((Q(0), x)), "0 * x"),
            (mf.Add((x, mf.Mul((Q(0), y)))), "x + 0 * y"),
            (mf.Add((Q(-5), mf.Pow(Q(2), 3))), "(-5) + 2 ^ 3"),
            (mf.Add((x, mf.Add((y, Q(-1))))), "x + y - 1"),
            (mf.Add((x, mf.Mul((Q(-1), x)), mf.Mul((Q(2), x)))), "(-1) * x + x + 2 * x"),
        )
        for expression, text in cases:
            with self.subTest(text=text):
                self.assertEqual(lean_expr(expression, N), text)

    def test_unsupported_nodes_are_out_of_scope(self):
        unknown = (mf.sqrt(2), "x", None, 1j, Fraction(1, 2), P(x), mf.Matrix(((1,),)), mf.Eq(x, 1), [x], (x,),
                   hack(mf.Pow(x, 2), exponent=-1), hack(mf.Pow(x, 2), exponent=Q(1, 2)),
                   hack(mf.Pow(x, 2), exponent=True), hack(mf.Pow(x, 2), exponent=2.0),
                   mf.Add((x, mf.sqrt(2))), mf.Pow(mf.Add((x, mf.sqrt(2))), 2))
        for value in unknown:
            with self.subTest(value=repr(value)[:60]), self.assertRaises(NotExportable) as caught:
                lean_expr(value, N)
            self.assertEqual(caught.exception.reason, "out_of_scope")
        for value in (True, 1.0, -2.5):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_expr(value, N)

    def test_every_symbol_needs_an_atomic_name(self):
        with self.assertRaises(ValueError):
            lean_expr(x + y, {x.uid: "x"})
        for name in ("1", "x + 1", "", "_", "fun", "my var", "(x", "(a) + (b)", "x\ny", "(x -- )"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                lean_expr(x * y, {x.uid: name, y.uid: "y"})
        with self.assertRaises(TypeError):
            lean_expr(x * y, {x.uid: 7, y.uid: "y"})
        self.assertEqual(lean_expr(x ** 2 + y, {x.uid: "(t + 1)", y.uid: "h'"}), "(t + 1) ^ 2 + h'")
        self.assertEqual(lean_expr(x ** 2, {x.uid: "(x : ℚ)"}), "(x : ℚ) ^ 2")


class OrderTests(unittest.TestCase):
    def test_order_is_independent_of_symbol_ids(self):
        rng = random.Random(0)
        pairs = [(1, 2 ** 128 - 1), (2 ** 128 - 1, 1)] + [(rng.getrandbits(128), rng.getrandbits(128))
                                                       for _ in range(22)]
        coefficients = [(rng.getrandbits(128), rng.getrandbits(128)) for _ in pairs]
        texts = {"square": set(), "product": set(), "quadratic": set()}
        stored = set()
        for (first, second), (third, fourth) in zip(pairs, coefficients):
            a, b, xs, ys = named("a", third), named("b", fourth), named("x", first), named("y", second)
            expressions = {"square": (xs + ys) ** 2, "product": xs * ys + 1, "quadratic": a * xs ** 2 + b * xs + 1}
            stored.add(str(expressions["square"]))
            for key, expression in expressions.items():
                names = lean_variable_names(lean_symbols(expression))
                texts[key].add(lean_expr(expression, names))
        self.assertEqual(stored, {"(x + y)**2", "(y + x)**2"})  # MathForge's own order did change with the uids.
        self.assertEqual(texts, {"square": {"(x + y) ^ 2"}, "product": {"x * y + 1"},
                                 "quadratic": {"a * x ^ 2 + b * x + 1"}})

    def test_symbols_that_share_a_name_are_ordered_by_structure(self):
        for first, second in ((1, 2), (2, 1), (2 ** 128 - 1, 7), (7, 2 ** 128 - 1)):
            one, two = named("x", first), named("x", second)
            expression = one + 2 * two
            with self.subTest(first=first, second=second):
                symbols = lean_symbols(expression)
                self.assertEqual(symbols, (one, two))  # The x with coefficient 1 keeps the name, whatever the uids.
                self.assertEqual(lean_expr(expression, lean_variable_names(symbols)), "2 * v2 + x")
                self.assertEqual(lean_expr(expression, lean_variable_names(symbols, ("x",))), "v1 + 2 * v2")

    def test_texts_of_same_named_symbols_do_not_depend_on_their_ids(self):
        given = ("x", "x", "y", "y", "at", "at")
        point = (Fraction(-3, 2), Fraction(5, 7), Fraction(2), Fraction(-1, 3), Fraction(4), Fraction(1, 5))
        repeated = 0
        for seed in range(400):
            seen = set()
            for assignment in range(4):
                ids = random.Random(1000 * seed + assignment)
                symbols = tuple(named(name, ids.getrandbits(128)) for name in given)
                expression = random_expression(random.Random(seed), 3, symbols)
                ordered = lean_symbols(expression)
                shown = []
                for reserved in ((), ("x", "v1")):
                    names = lean_variable_names(ordered, reserved)
                    text = lean_expr(expression, names)
                    shown.append((tuple(names[item.uid] for item in ordered), text))
                    env = {names[item.uid]: value for item, value in zip(symbols, point) if item.uid in names}
                    with self.subTest(seed=seed, assignment=assignment, text=text):
                        self.assertEqual(LeanArithmetic.value(text, env), mathforge_value(expression, point, symbols))
                seen.add(tuple(shown))
            repeated += len({item.name for item in ordered}) < len(ordered)
            with self.subTest(seed=seed):
                self.assertEqual(len(seen), 1, seen)
        self.assertGreaterEqual(repeated, 100)  # 113 of the 400 trees hold two symbols of one name.

    def test_orderings_of_same_named_symbols_are_bounded(self):
        self.assertEqual(syntax.MAX_ORDERINGS, 720)
        for numbers in ((1, 2, 3, 4, 5, 6), (6, 2, 5, 1, 4, 3), (40, 30, 20, 10, 60, 50)):
            six = [named("x", number) for number in numbers]
            expression = mf.Add(tuple(mf.Mul((Q(k), item)) for k, item in enumerate(six, 1)))
            with self.subTest(numbers=numbers):
                names = lean_variable_names(lean_symbols(expression))
                self.assertEqual(lean_expr(expression, names), "2 * v2 + 3 * v3 + 4 * v4 + 5 * v5 + 6 * v6 + x")
        seven = mf.Add(tuple(named("x", number) ** number for number in range(1, 8)))
        with self.assertRaises(NotExportable) as caught:
            lean_symbols(seven)
        self.assertEqual(caught.exception.reason, "out_of_scope")
        twins = named("x", 2), named("x", 1)
        huge = mf.Add((twins[0], mf.Mul((Q(10 ** MAX_DIGITS), twins[1]))))
        self.assertEqual(lean_symbols(huge), (twins[1], twins[0]))  # No text exists, so the uid order stands.
        with self.assertRaises(NotExportable) as caught:
            lean_expr(huge, lean_variable_names(lean_symbols(huge)))
        self.assertEqual(caught.exception.reason, "too_large")

    def test_sums_order_by_degree_then_text_then_coefficient(self):
        cases = (
            (mf.Add((Q(1), x, mf.Pow(x, 3), mf.Mul((x, y)))), "x ^ 3 + x * y + x + 1"),
            (mf.Add((mf.Mul((Q(2), x)), mf.Mul((Q(-1), x)), x)), "(-1) * x + x + 2 * x"),
            (mf.Add((y, x)), "x + y"),
            (mf.Add((mf.Pow(mf.Add((x, Q(1))), 2), mf.Pow(x, 3))), "x ^ 3 + (x + 1) ^ 2"),
            (mf.Add((mf.Mul((mf.Add((x, y)), mf.Add((x, y)))), mf.Pow(x, 3), Q(2))), "x ^ 3 + (x + y) * (x + y) + 2"),
            (mf.Add((mf.Pow(Q(2), 3), Q(1))), "1 + 2 ^ 3"),
            (mf.Mul((y, x, Q(3))), "3 * x * y"),
            (mf.Mul((mf.Add((y, x)), x)), "x * (x + y)"),
        )
        for expression, text in cases:
            with self.subTest(text=text):
                self.assertEqual(lean_expr(expression, N), text)


class ValueTests(unittest.TestCase):
    def assertSameValue(self, expression, names=N, env_names=("x", "y")):
        text = lean_expr(expression, names)
        for point in POINTS:
            with self.subTest(text=text, point=point):
                env = dict(zip(env_names, point))
                self.assertEqual(LeanArithmetic.value(text, env), mathforge_value(expression, point))

    def test_the_evaluator_reads_lean_precedence(self):
        cases = (("2 - 3 - 4", -5), ("2 ^ 3 ^ 2", 512), ("2 * 3 ^ 2", 18), ("(2 * 3) ^ 2", 36), ("7 - 2 * 3", 1),
                 ("12 / 3 / 2", 2), ("(-3 / 4)", Fraction(-3, 4)), ("(-2) ^ 3", -8), ("(-2) ^ 2", 4),
                 ("1 - (1 / 2) * 2", 0), ("(1 / 2) ^ 2", Fraction(1, 4)), ("x - y", Fraction(-31, 14)))
        for text, value in cases:
            with self.subTest(text=text):
                self.assertEqual(LeanArithmetic.value(text, {"x": Fraction(-3, 2), "y": Fraction(5, 7)}), value)
        for text in ("-1", "x * -1", "2 ^ x", "(-x)", "(-1 * 2)", "1 +", "(1", "1 1", "z", "x % 2", "1 / 0"):
            with self.subTest(text=text), self.assertRaises(LeanSyntaxError):
                LeanArithmetic.value(text, {"x": 1})
        self.assertEqual(LeanArithmetic.matrix("!![1, (-2); (3 / 4), 0]"), [[1, -2], [Fraction(3, 4), 0]])

    def test_documentation_names_the_type_lean_gives_an_unascribed_text(self):
        # Measured with Lean 4.36.0 and Mathlib: "#check (-7 / 2)" prints ℤ and "(-7 / 2) = (-4)" is proved by decide;
        # "#check (1 / 2) + (1 / 3)" prints ℕ; "#check !![(3 / 5), (-1 / 5)]" prints Matrix (Fin 1) (Fin 2) ℤ.
        notes = " ".join(syntax.__doc__.split())
        self.assertIn("without one, ℕ, or ℤ when the text holds a negative literal", notes)
        self.assertIn("``(1 / 2)`` is 0 and ``(-7 / 2)`` is -4", notes)
        self.assertIn("with a negative entry, over ℤ", " ".join(lean_matrix.__doc__.split()))

    def test_text_denotes_the_same_value(self):
        fixed = (x ** 2 - 5 * x + 6, (x + 1) ** 3, (x - 1) * (x - 2), -x, 3 * x * y - Q(1, 2) * y ** 2 + x,
                 Q(-3, 4) * x, 2 * (x + 1) ** 2 * (x - 3), Q(1, 2), Q(-7, 3), 5, -5, x - y, (x - y) ** 3 - (y - x) ** 2,
                 mf.Pow(mf.Mul((Q(-2), x, y)), 3), mf.Pow(mf.Pow(mf.Add((x, Q(-1, 2))), 2), 3),
                 mf.Mul((Q(-1, 3), mf.Add((x, y)), mf.Add((x, mf.Mul((Q(-1), y)))))),
                 mf.Add((Q(-1, 2), mf.Mul((Q(-1), mf.Pow(x, 2))), mf.Mul((Q(-2, 5), mf.Pow(Q(-3, 2), 3))))),
                 mf.Mul((Q(2), mf.Mul((Q(-3), mf.Add((x, Q(-4))))), y)),
                 mf.Add((x, mf.Add((Q(-1), mf.Mul((Q(-1), y)))))))
        for expression in fixed:
            self.assertSameValue(expression)
        rng = random.Random(0)
        generated = [random_expression(rng, 3) for _ in range(60)]
        self.assertGreaterEqual(len({str(expression) for expression in generated}), 40)
        for expression in generated:
            self.assertSameValue(expression)
        renamed = {x.uid: "v1", y.uid: "at_"}
        for expression in generated[:10]:
            self.assertSameValue(expression, renamed, ("v1", "at_"))

    def test_polynomial_text_denotes_the_same_value(self):
        rng = random.Random(1)
        polynomials = [P(x ** 2 - 5 * x + 6), P(-x ** 3 + Q(1, 2) * x), P(Q(-3, 4)), P(x - x), P(x)]
        for _ in range(40):
            coefficients = [random_rational(rng) if rng.random() < 0.7 else Q(0) for _ in range(rng.randint(1, 7))]
            polynomials.append(mf.Polynomial(tuple(coefficients), x))
        for polynomial in polynomials:
            text = lean_poly(polynomial, "x")
            for point, _ in POINTS:
                with self.subTest(text=text, point=point):
                    horner = Fraction(0)
                    for coefficient in reversed(polynomial.coefficients):
                        horner = horner * point + Fraction(coefficient.numerator, coefficient.denominator)
                    self.assertEqual(LeanArithmetic.value(text, {"x": point}), horner)
                    self.assertEqual(horner, mathforge_value(polynomial.evaluate(Q(point.numerator,
                                                                                   point.denominator)), ()))

    def test_matrices(self):
        self.assertEqual(lean_matrix(mf.Matrix(((2, 1), (1, 3)))), "!![2, 1; 1, 3]")
        self.assertEqual(lean_matrix(mf.Matrix(((Q(3, 5), Q(-1, 5)),))), "!![(3 / 5), (-1 / 5)]")
        self.assertEqual(lean_matrix(mf.Matrix(((-1,), (0,)))), "!![(-1); 0]")
        for matrix in (mf.Matrix(()), mf.Matrix((), ncols=3), mf.Matrix(((), ()))):
            with self.subTest(shape=matrix.shape), self.assertRaises(NotExportable) as caught:
                lean_matrix(matrix)
            self.assertEqual(caught.exception.reason, "out_of_scope")
        for value in (((1, 2),), [[1]], None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_matrix(value)

    def test_every_matrix_cell_denotes_its_entry(self):
        rng = random.Random(2)
        for _ in range(40):
            rows, columns = rng.randint(1, 4), rng.randint(1, 4)
            entries = tuple(tuple(random_rational(rng) if rng.random() < 0.8 else rng.randint(-20, 20)
                                  for _ in range(columns)) for _ in range(rows))
            matrix = mf.Matrix(entries)
            text = lean_matrix(matrix)
            with self.subTest(text=text):
                self.assertEqual(LeanArithmetic.matrix(text),
                                 [[Fraction(cell.numerator, cell.denominator) for cell in row] for row in matrix.rows])


class NameTests(unittest.TestCase):
    def test_variable_names(self):
        symbols = [mf.symbol("x"), mf.symbol("at"), mf.symbol("x")]
        names = lean_variable_names(symbols)
        self.assertEqual([names[item.uid] for item in symbols], ["x", "v2", "v3"])
        self.assertEqual(set(names), {item.uid for item in symbols})
        foo = mf.symbol("Foo")
        self.assertEqual(lean_variable_names([foo]), {foo.uid: "v1"})
        odd = [mf.symbol("α"), mf.symbol("my var"), mf.symbol("1x")]
        names = lean_variable_names(odd)
        self.assertEqual([names[item.uid] for item in odd], ["v1", "v2", "v3"])
        h = mf.symbol("h")
        self.assertEqual(lean_variable_names([h], reserved=("h", "h'")), {h.uid: "v1"})
        self.assertEqual(lean_variable_names([]), {})

    def test_names_that_lean_would_not_read_as_a_variable_are_replaced(self):
        kept = ("x", "y2", "a_b", "abcdefghijklmnop", "ring", "simp", "exp", "pi", "this_", "v")
        replaced = ("at", "in", "fun", "let", "have", "show", "from", "by", "do", "if", "then", "else", "end", "open",
                    "with", "match", "where", "theorem", "lemma", "def", "example", "variable", "import", "e", "π",
                    "sorry", "to", "for", "calc", "using", "exists", "forall", "return", "try", "says", "over",
                    "abcdefghijklmnopq", "X", "x'", "_x", "x-y", "x.y", "ı", "x\n", "é")
        for name in kept:
            item = mf.symbol(name)
            with self.subTest(name=name):
                self.assertEqual(lean_variable_names([item]), {item.uid: name})
        for name in replaced:
            item = mf.symbol(name)
            with self.subTest(name=name):
                self.assertEqual(lean_variable_names([item]), {item.uid: "v1"})

    def test_generated_names_never_collide(self):
        cases = ((["v2", "at"], (), ["v2", "v2_1"]), (["at", "v1"], (), ["v1", "v2"]),
                 (["Foo"], ("v1",), ["v1_1"]), (["Foo", "v1_1"], ("v1",), ["v1_1", "v2"]),
                 (["x", "x", "x"], ("x", "v1"), ["v1_1", "v2", "v3"]))
        for given, reserved, expected in cases:
            symbols = [mf.symbol(name) for name in given]
            names = lean_variable_names(symbols, reserved=reserved)
            with self.subTest(given=given, reserved=reserved):
                self.assertEqual([names[item.uid] for item in symbols], expected)
                self.assertFalse(set(names.values()) & set(reserved))

    def test_variable_names_reject_inconsistent_input(self):
        twin = mf.Symbol("y", uid=x.uid)
        with self.assertRaises(ValueError):
            lean_variable_names([x, twin])
        self.assertEqual(lean_variable_names([x, x]), {x.uid: "x"})
        for value in ([x.name], [x, 1], [None]):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_variable_names(value)
        with self.assertRaises(TypeError):
            lean_variable_names([x], reserved="h")

    def test_symbols(self):
        b2, a, b1 = named("b", 2), named("a", 9), named("b", 1)
        self.assertEqual(lean_symbols(b2 * a + b1, a ** 2, 7, Q(1, 2)), (a, b2, b1))  # "a * b + v3", not "a * v3 + b".
        self.assertEqual(lean_symbols(b1 * a + b2, a ** 2), (a, b1, b2))
        self.assertEqual(lean_symbols(), ())
        self.assertEqual(lean_symbols(3, Q(-1, 2), x - x), ())
        self.assertEqual(lean_symbols(mf.Pow(x, 0), mf.Mul((Q(0), y))), (x, y))
        self.assertEqual(lean_symbols(P(x ** 2 + 1)), (x,))
        self.assertEqual(lean_symbols(P(Q(5))), ())
        self.assertEqual(lean_symbols(mf.Eq(y ** 2, x + 1), y), (x, y))
        self.assertEqual(lean_symbols(mf.Polynomial((Q(0), Q(1)), b2), b1 * a), (a, b2, b1))  # "b" before "v3".
        twin = mf.Symbol("y", uid=x.uid)
        with self.assertRaises(ValueError):
            lean_symbols(x + twin)
        for value in (mf.sqrt(2) * x, mf.Matrix(((1,),)), "x", [x], hack(mf.Pow(x, 2), exponent=-1)):
            with self.subTest(value=repr(value)[:60]), self.assertRaises(NotExportable) as caught:
                lean_symbols(x, value)
            self.assertEqual(caught.exception.reason, "out_of_scope")
        for value in (True, 1.5):
            with self.subTest(value=value), self.assertRaises(TypeError):
                lean_symbols(value)

    def test_theorem_name_is_deterministic(self):
        statement = " : Int.gcd 12 18 = 6"
        self.assertEqual(lean_name("integer_gcd", statement),
                         "mf_integer_gcd_" + hashlib.sha256(statement.encode()).hexdigest()[:10])
        unicode = " (x : ℚ) : x ^ 2 ≠ (-1)"
        self.assertEqual(lean_name("solve", unicode),
                         "mf_solve_" + hashlib.sha256(unicode.encode("utf-8")).hexdigest()[:10])
        self.assertNotEqual(lean_name("solve", unicode), lean_name("solve", unicode + " "))
        self.assertRegex(lean_name("det", ""), r"\Amf_det_[0-9a-f]{10}\Z")
        for operation in ("", "integer gcd", "gcd-x", "«x»", "x.y", "1x"):
            with self.subTest(operation=operation), self.assertRaises(ValueError):
                lean_name(operation, statement)
        for operation, text in ((None, statement), ("det", None), ("det", b" : 1 = 1")):
            with self.subTest(operation=operation, text=text), self.assertRaises(TypeError):
                lean_name(operation, text)


class NotExportableTests(unittest.TestCase):
    def test_reason_is_one_of_the_documented_reasons(self):
        reasons = ("not_a_result", "no_request", "no_value", "not_verified", "unsupported_operation", "out_of_scope",
                   "too_large")
        self.assertEqual(syntax.REASONS, reasons)
        for reason in reasons:
            error = NotExportable(reason)
            self.assertEqual(error.reason, reason)
            self.assertEqual(str(error), reason)
        error = NotExportable("out_of_scope", "Sqrt is not exportable")
        self.assertEqual((error.reason, error.detail), ("out_of_scope", "Sqrt is not exportable"))
        self.assertEqual(str(error), "out_of_scope: Sqrt is not exportable")
        copy = pickle.loads(pickle.dumps(error))
        self.assertEqual((type(copy), copy.reason, copy.detail), (NotExportable, error.reason, error.detail))
        with self.assertRaises(ValueError):
            NotExportable("broken")


if __name__ == "__main__":
    unittest.main()
