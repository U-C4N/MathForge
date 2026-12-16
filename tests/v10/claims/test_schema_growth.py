"""The JSON v6 schema only grows when the claims family joins it.

tests/v10/data/schema_v6_before_claims.json holds the SHA-256 digest of each of the 115 definitions of
mathforge-v6.schema.json before the family was registered, each over its JSON with sorted keys and the separators
"," and ":". Every one of them must still be there with the same digest, except two that enumerate what the registry
holds: "node", which lists the record tags and gains one allOf row and one enum entry for each new tag, and
"operation_request", which gains one allOf row for the arguments of each new operation and the new names in its last
row, the one that sends every other operation name to the older formats. With those taken out, each must be exactly
what it was. Every new definition is one of the family's records, a tag that starts with "v6_claim".
"""

from __future__ import annotations

import hashlib
from importlib import resources
import json
from pathlib import Path
import unittest

from mathforge import registry

BEFORE = Path(__file__).resolve().parents[1] / "data" / "schema_v6_before_claims.json"
NEW_TAGS = frozenset({"v6_claim", "v6_claim_node", "v6_claim_variable", "v6_claim_binder", "v6_claim_verdict",
                      "v6_claim_scan"})
NEW_OPERATIONS = frozenset({"check_claim", "bounded_search"})
GROWING = ("node", "operation_request")  # The definitions that enumerate the registry's tags and operations.


def digest(definition: object) -> str:
    """The digest that the fixture holds: SHA-256 of the JSON with sorted keys and no spaces."""
    text = json.dumps(definition, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def row_tag(row: dict) -> object:
    """The tag that one allOf row of "node" dispatches on."""
    return row["if"]["properties"]["type"]["const"]


def row_operation(row: dict) -> object:
    """The operation that one allOf row of "operation_request" dispatches on; None for the last row, which takes every
    operation name that its "not" enumerates."""
    return row["if"]["properties"]["operation"].get("const")


class SchemaGrowthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.before = json.loads(BEFORE.read_text(encoding="utf-8"))
        text = resources.files("mathforge").joinpath("schemas/mathforge-v6.schema.json").read_text(encoding="utf-8")
        cls.schema = json.loads(text)
        cls.definitions = cls.schema["$defs"]

    def test_the_fixture_is_the_one_before_the_family(self):
        self.assertEqual(len(self.before["definitions"]), 115)
        self.assertFalse(any(name.startswith("v6_claim") for name in self.before["definitions"]))

    def test_every_earlier_definition_is_unchanged(self):
        for name, expected in self.before["definitions"].items():
            with self.subTest(definition=name):
                self.assertIn(name, self.definitions)
                if name not in GROWING:
                    self.assertEqual(digest(self.definitions[name]), expected)

    def test_node_gains_only_the_rows_of_the_new_tags(self):
        node = json.loads(json.dumps(self.definitions["node"]))  # A copy to cut the new rows from.
        added = [row for row in node["allOf"] if row_tag(row) not in self.before["definitions"]]
        self.assertEqual(sorted(row_tag(row) for row in added), sorted(NEW_TAGS))
        node["allOf"] = [row for row in node["allOf"] if row_tag(row) not in NEW_TAGS]
        enum = node["properties"]["type"]["enum"]
        self.assertEqual(sorted(tag for tag in enum if tag not in self.before["definitions"]), sorted(NEW_TAGS))
        node["properties"]["type"]["enum"] = [tag for tag in enum if tag not in NEW_TAGS]
        self.assertEqual(digest(node), self.before["definitions"]["node"])

    def test_operation_request_gains_only_the_new_operations(self):
        request = json.loads(json.dumps(self.definitions["operation_request"]))
        rows = request["allOf"]
        self.assertTrue(NEW_OPERATIONS <= {row_operation(row) for row in rows})
        self.assertEqual([row_operation(row) for row in rows].count(None), 1)
        for row in rows:
            if row_operation(row) in NEW_OPERATIONS:
                arguments = row["then"]["properties"]["arguments"]["prefixItems"]
                names = [item["properties"]["name"]["const"] for item in arguments]
                self.assertEqual(names, [argument.name for argument in registry.spec(row_operation(row)).arguments])
                self.assertEqual(row["then"]["properties"]["version"], {"const": 6})
        request["allOf"] = [row for row in rows if row_operation(row) not in NEW_OPERATIONS]
        (last,) = [row for row in request["allOf"] if row_operation(row) is None]
        for side in ("if", "then"):  # The last row names the registered operations in its condition and its body.
            excluded = last[side]["properties"]["operation"]["not"]
            self.assertTrue(NEW_OPERATIONS <= set(excluded["enum"]), side)
            excluded["enum"] = [name for name in excluded["enum"] if name not in NEW_OPERATIONS]
        self.assertEqual(digest(request), self.before["definitions"]["operation_request"])

    def test_the_new_definitions_are_the_family_records(self):
        new = set(self.definitions) - set(self.before["definitions"])
        self.assertTrue(all(name.startswith("v6_claim") for name in new), sorted(new))
        self.assertEqual(new, NEW_TAGS)
        family = registry.family("check_claim", 6)
        self.assertEqual({"v6_" + tag for tag in family.TYPES}, NEW_TAGS)
        for tag, cls in family.TYPES.items():
            with self.subTest(tag=tag):
                fields = list(cls.__dataclass_fields__)
                definition = self.definitions["v6_" + tag]
                self.assertEqual(definition["required"], ["type", *fields])
                self.assertEqual(definition["properties"]["type"], {"const": "v6_" + tag})
                self.assertFalse(definition["additionalProperties"])


if __name__ == "__main__":
    unittest.main()
