import tempfile
import unittest
from pathlib import Path

from tokenpilot.core import Environment
from tokenpilot.tools import EnvironmentToolExecutor, ToolExecutionError


class EnvironmentToolExecutorTests(unittest.TestCase):
    def test_read_file_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            corpus = Path(temp_dir) / "corpus"
            corpus.mkdir()
            (corpus / "guide.md").write_text("safe", encoding="utf-8")
            executor = EnvironmentToolExecutor(Environment(corpus))

            with self.assertRaises(ToolExecutionError):
                executor.execute("read_file", {"filename": "../../outside.md"})


if __name__ == "__main__":
    unittest.main()
