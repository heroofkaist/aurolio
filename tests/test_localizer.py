import tempfile
import textwrap
import unittest
from pathlib import Path

from aurolio.localizer import ProjectIndex, localize, source_files, traceback_frames
from tokenpilot.benchmark.localization_eval import (
    _symbol_rank,
    changed_parent_lines,
    evaluate_catalog,
    summarize,
)

PKG_CORE = '''
def encode(s):
    return alabel(s)


def alabel(s):
    return _helper(s)


def _helper(s):
    return s.upper()


class Codec:
    def encode(self, s):
        return encode(s)

    def _buffer(self, s):
        return s
'''

PKG_RECIPES = '''
def _batched(iterable, n):
    return [iterable[i:i + n] for i in range(0, len(iterable), n)]


batched = _batched


def partition(pred, iterable):
    return [x for x in iterable if pred(x)]
'''

TEST_CORE = '''
import unittest
import pkg as mi
from pkg.core import alabel


class EncodeTests(unittest.TestCase):
    def test_encode(self):
        self.assertEqual(mi.encode("a"), "A")

    def test_alabel(self):
        self.assertEqual(alabel("a"), "A")


class BatchedTests(unittest.TestCase):
    def test_strict(self):
        list(mi.batched("abc", 2))
'''


def make_workspace(root: Path) -> Path:
    ws = root / "ws"
    (ws / "pkg").mkdir(parents=True)
    (ws / "tests").mkdir()
    (ws / "pkg" / "__init__.py").write_text("from .core import *\nfrom .recipes import *\n")
    (ws / "pkg" / "core.py").write_text(textwrap.dedent(PKG_CORE))
    (ws / "pkg" / "recipes.py").write_text(textwrap.dedent(PKG_RECIPES))
    (ws / "tests" / "__init__.py").write_text("")
    (ws / "tests" / "test_core.py").write_text(textwrap.dedent(TEST_CORE))
    (ws / "tests" / "test_recipes.py").write_text("")
    return ws


class LocalizerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.ws = make_workspace(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_source_files_exclude_tests(self):
        self.assertEqual(source_files(self.ws, ["pkg"]), ["pkg/__init__.py", "pkg/core.py", "pkg/recipes.py"])

    def test_module_call_resolves_to_top_level_only(self):
        loc = localize(self.ws, ["tests.test_core.EncodeTests.test_encode"], package_dirs=["pkg"])
        self.assertEqual(loc.top_files(1), ["pkg/core.py"])
        self.assertEqual(loc.symbols[0].qualname, "encode")
        self.assertNotIn(("pkg/core.py", "Codec.encode"), loc.top_symbols(2))

    def test_callees_inherit_score(self):
        loc = localize(self.ws, ["tests.test_core.EncodeTests.test_encode"], package_dirs=["pkg"])
        self.assertIn(("pkg/core.py", "alabel"), loc.top_symbols(3))

    def test_module_alias_resolves_to_aliased_definition(self):
        loc = localize(self.ws, ["tests.test_core.BatchedTests.test_strict"], package_dirs=["pkg"])
        self.assertEqual(loc.top_symbols(1), [("pkg/recipes.py", "_batched")])

    def test_traceback_frames_are_workspace_relative(self):
        output = (f'  File "{self.ws}/tests/test_core.py", line 9, in test_encode\n'
                  f'  File "{self.ws}/pkg/core.py", line 7, in alabel\n')
        index = ProjectIndex(self.ws, ["pkg"])
        self.assertEqual(traceback_frames(output, self.ws, index.files), [("pkg/core.py", 7)])
        loc = localize(self.ws, ["tests.test_core.EncodeTests.test_encode"], package_dirs=["pkg"],
                       test_output=output, index=index)
        self.assertEqual(loc.symbols[0].qualname, "alabel")

    def test_missing_name_uses_suggestion_and_test_module(self):
        output = "AttributeError: module 'pkg' has no attribute 'partitions'. Did you mean: 'partition'?\n"
        loc = localize(self.ws, ["tests.test_recipes.PartitionsTests.test_basic"], package_dirs=["pkg"],
                       test_output=output)
        self.assertEqual(loc.top_files(1), ["pkg/recipes.py"])
        self.assertEqual(loc.signals["suggested_names"], 1)

    def test_hint_names_file_and_functions(self):
        loc = localize(self.ws, ["tests.test_core.EncodeTests.test_alabel"], package_dirs=["pkg"])
        self.assertIn("pkg/core.py", loc.hint())
        self.assertIn("`alabel`", loc.hint())

    def test_no_signal_gives_empty_hint(self):
        loc = localize(self.ws, ["tests.test_missing.NoTests.test_x"], package_dirs=["pkg"])
        self.assertEqual(loc.hint(), "")


class LocalizationEvalTests(unittest.TestCase):
    def test_changed_parent_lines(self):
        diff = "@@ -10,2 +10,3 @@\n-a\n-b\n+c\n@@ -20,0 +22,2 @@\n+d\n"
        self.assertEqual(changed_parent_lines(diff), [(10, False), (11, False), (20, True)])

    def test_symbol_rank_accepts_enclosing_class(self):
        truth = {("pkg/core.py", "Codec._buffer")}
        self.assertEqual(_symbol_rank([("pkg/core.py", "encode"), ("pkg/core.py", "Codec")], truth), 2)
        self.assertIsNone(_symbol_rank([("pkg/core.py", "Cod")], truth))

    def test_holdout_is_refused(self):
        with self.assertRaises(ValueError):
            evaluate_catalog(Path("unused.json"), Path("."), Path("."), splits=("validation", "holdout"))

    def test_summarize_counts_ranks(self):
        rows = [
            {"task_id": "a", "repo": "r", "split": "validation", "truth_symbols": [["f", "g"]],
             "baseline_random_file_at1": 0.5, "baseline_largest_file_rank": 1,
             "static_file_rank": 1, "static_symbol_rank": 2, "static_top": [{}],
             "traceback_file_rank": 1, "traceback_symbol_rank": 1, "traceback_top": [{}]},
            {"task_id": "b", "repo": "r", "split": "validation", "truth_symbols": [],
             "baseline_random_file_at1": 0.5, "baseline_largest_file_rank": 2,
             "static_file_rank": None, "static_symbol_rank": None, "static_top": [],
             "traceback_file_rank": 2, "traceback_symbol_rank": None, "traceback_top": []},
        ]
        summary = summarize(rows)["all"]
        self.assertEqual(summary["static"]["file@1"], 0.5)
        self.assertEqual(summary["static"]["symbol@1"], 0.0)
        self.assertEqual(summary["static"]["symbol@3"], 1.0)
        self.assertEqual(summary["traceback"]["file@3"], 1.0)
        self.assertEqual(summary["baseline_largest_file@1"], 0.5)


if __name__ == "__main__":
    unittest.main()
