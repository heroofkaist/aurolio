"""Tests for tinydb.storages."""
import tempfile
import unittest
from pathlib import Path
from tinydb.storages import JSONStorage


class TestStorages(unittest.TestCase):
    def test_json_storage_readonly_rejects_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test.json"
            # First create a valid db file
            s_rw = JSONStorage(str(path), access_mode="r+")
            s_rw.write({"_default": {"1": {"a": 1}}})
            s_rw.close()

            # Now open in read-only mode
            s_ro = JSONStorage(str(path), access_mode="r")
            try:
                data = s_ro.read()
                self.assertIsNotNone(data)

                # Writing to read-only storage should raise PermissionError upfront
                with self.assertRaises(PermissionError):
                    s_ro.write({"_default": {"2": {"b": 2}}})
            finally:
                s_ro.close()
