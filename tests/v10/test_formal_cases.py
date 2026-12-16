"""The shared checks of every exporter area, over the cases of tests/v10/cases_<area>.py (v0.10, Lean bridge).

Each test runs one check of tests/v10/formal_cases.py over the merged CASES, GOLDEN and WRONG tables and the
exporters that mathforge.formal registers, and fails with the list of problems the check found; the hash-seed test
exports every case again in fresh processes under several PYTHONHASHSEED values. While the areas are empty every
check passes; each exporter task binds its operations here by filling its two modules. Nothing compiles:
the real compile of the same cases is test_formal_compile.py. test_formal_export.py shows that every check reports the
breakage it is meant for.
"""

import unittest

from . import formal_cases


class SharedCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalogue = formal_cases.merge()
        cls.exports = formal_cases.export_cases(cls.catalogue)

    def assertNoProblems(self, check):
        problems = check(self.catalogue, self.exports)
        self.assertEqual(problems, [], "\n" + "\n".join(problems))

    def test_every_exporter_has_cases(self):
        self.assertNoProblems(formal_cases.check_coverage)

    def test_golden_statements(self):
        self.assertNoProblems(formal_cases.check_golden)

    def test_every_case_exports_or_is_too_large(self):
        self.assertNoProblems(formal_cases.check_exports)

    def test_documents_are_deterministic(self):
        self.assertNoProblems(formal_cases.check_determinism)

    def test_statements_depend_on_the_value(self):
        self.assertNoProblems(formal_cases.check_wrong_values)

    def test_theorem_names(self):
        self.assertNoProblems(formal_cases.check_names)

    def test_generated_sources_pass_the_security_scan(self):
        self.assertNoProblems(formal_cases.check_scan)

    def test_documents_do_not_depend_on_the_hash_seed(self):
        self.assertNoProblems(formal_cases.check_hash_seeds)

    def test_every_check_runs(self):
        self.assertEqual({check.__name__ for check in formal_cases.CHECKS},
                         {"check_coverage", "check_golden", "check_exports", "check_determinism", "check_wrong_values",
                          "check_names", "check_scan"})
        self.assertNotIn(formal_cases.check_hash_seeds, formal_cases.CHECKS)  # Its own test: fresh processes


if __name__ == "__main__":
    unittest.main()
