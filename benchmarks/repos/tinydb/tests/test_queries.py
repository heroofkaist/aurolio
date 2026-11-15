"""Tests for tinydb.queries."""
import re
import unittest
from tinydb import Query


class TestQueries(unittest.TestCase):
    def test_matches_query_hash_includes_flags(self) -> None:
        q_case = Query().name.matches(r"^[a-z]+$", flags=re.IGNORECASE)
        q_exact = Query().name.matches(r"^[a-z]+$", flags=0)

        # These two queries should not be considered equal because flags differ
        self.assertNotEqual(q_case, q_exact)
        self.assertNotEqual(hash(q_case), hash(q_exact))

        # And matching functionality should still work as expected
        self.assertTrue(q_case({"name": "Alice"}))
        self.assertFalse(q_exact({"name": "Alice"}))
