"""Tests for tinydb.operations."""
import unittest
from tinydb.operations import increment


class TestOperations(unittest.TestCase):
    def test_increment_rejects_non_numeric(self) -> None:
        # Valid increment works
        doc = {"val": 5}
        increment("val")(doc)
        self.assertEqual(doc["val"], 6)

        doc_float = {"val": 3.5}
        increment("val")(doc_float)
        self.assertEqual(doc_float["val"], 4.5)

        # Boolean should be rejected with TypeError
        doc_bool = {"val": True}
        with self.assertRaises(TypeError):
            increment("val")(doc_bool)

        # String should be rejected with TypeError
        doc_str = {"val": "text"}
        with self.assertRaises(TypeError):
            increment("val")(doc_str)
