"""Trusted regression checks for pinned development and validation revisions."""
from __future__ import annotations

import importlib
import sys
import tempfile
import unittest
from enum import Enum
from io import BytesIO
from pathlib import Path

GRADERS = {
    "marshmallow-pluck-empty-datakey": "test_pluck_empty_data_key",
    "urllib3-headerdict-bytes-keys": "test_header_dict_bytes_keys",
    "click-choice-normalization": "test_choice_completion_normalizes_values",
    "requests-encode-files-getattr": "test_encode_files_with_named_temporary_file",
    "requests-redirect-history-cycle": "test_intermediate_response_history_has_only_earlier_responses",
    "urllib3-recentlyusedcontainer-key": "test_cache_lookup_preserves_key_identity",
    "click-show-envvar-sequence": "test_envvar_option_help_and_error",
    "marshmallow-url-fragment-empty-path": "test_url_fragment_without_path",
}


class ProspectiveChecks(unittest.TestCase):
    def test_pluck_empty_data_key(self):
        from marshmallow import Schema, ValidationError, fields

        class Child(Schema):
            number = fields.Integer(data_key="")

        class Parent(Schema):
            child = fields.Pluck(Child, "number")
            children = fields.Pluck(Child, "number", many=True)

        schema = Parent()
        wire = {"child": 2, "children": [3, 4]}
        values = {"child": {"number": 2}, "children": [{"number": 3}, {"number": 4}]}
        try:
            loaded = schema.load(wire)
        except ValidationError as exc:
            self.fail(f"Pluck rejected the explicit empty data key: {exc}")
        self.assertEqual(loaded, values)
        self.assertEqual(schema.dump(values), wire)

    def test_header_dict_bytes_keys(self):
        from urllib3._collections import HTTPHeaderDict

        headers = HTTPHeaderDict()
        headers.add("X-Example", "one")
        headers.add("X-Example", "two")
        self.assertIn(b"x-example", headers)
        self.assertEqual(headers.getlist(b"x-example"), ["one", "two"])
        self.assertEqual(headers[b"x-example"], "one, two")
        del headers[b"x-example"]
        self.assertNotIn("x-example", headers)

    def test_choice_completion_normalizes_values(self):
        from click import Choice, Command, Context, Option

        class Tone(Enum):
            Amber = "color-1"
            azure = "color-2"
            blue = "color-3"

        context = Context(Command("example"))
        option = Option(["--value"])
        choices = Choice(Tone, case_sensitive=False)
        actual = [item.value for item in choices.shell_complete(context, option, "a")]
        self.assertEqual(actual, ["amber", "azure"])
        sensitive = Choice(Tone)
        actual = [item.value for item in sensitive.shell_complete(context, option, "a")]
        self.assertEqual(actual, ["azure"])

    def test_encode_files_with_named_temporary_file(self):
        from requests import Request

        payload = b"temporary file with dynamically forwarded attributes"
        with tempfile.NamedTemporaryFile() as attachment:
            attachment.write(payload)
            attachment.seek(0)
            try:
                prepared = Request(
                    "POST", "https://example.invalid", files={"attachment": attachment}
                ).prepare()
            except TypeError as exc:
                wrapper_type = type(attachment).__name__
                if str(exc) != f"a bytes-like object is required, not {wrapper_type!r}":
                    raise
                self.fail(f"Multipart encoding rejected the file wrapper: {exc}")
        self.assertIn(payload, prepared.body)

    def test_intermediate_response_history_has_only_earlier_responses(self):
        from requests import Response, Session
        from requests.adapters import BaseAdapter

        locations = iter(("/step-2", "/step-3", "/done", None))

        class InMemoryAdapter(BaseAdapter):
            def send(self, request, **kwargs):
                location = next(locations)
                response = Response()
                response.request = request
                response.url = request.url
                response.raw = BytesIO(b"")
                response.status_code = 302 if location else 200
                if location:
                    response.headers["Location"] = location
                return response

            def close(self):
                pass

        with Session() as session:
            session.trust_env = False
            session.mount("https://", InMemoryAdapter())
            response = session.get("https://example.invalid/start")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.history), 3)
        for index, earlier in enumerate(response.history):
            self.assertEqual(earlier.history, response.history[:index])

    def test_cache_lookup_preserves_key_identity(self):
        from urllib3._collections import RecentlyUsedContainer

        class Key(str):
            pass

        cache = RecentlyUsedContainer(2)
        stored = Key("example")
        lookup = Key("example")
        self.assertIsNot(lookup, stored)
        cache[stored] = "value"
        cache["second"] = "other"
        self.assertEqual(cache[lookup], "value")
        keys = cache.keys()
        self.assertIs(next(key for key in keys if key == stored), stored)
        cache["third"] = "new"
        self.assertNotIn("second", cache)
        self.assertEqual(cache[stored], "value")

    def test_envvar_option_help_and_error(self):
        from click import Command, Option
        from click.testing import CliRunner

        option = Option(["--units"], envvar=[], show_envvar=True)
        command = Command("example", params=[option])
        result = CliRunner().invoke(command, ["--help"], auto_envvar_prefix="EXAMPLE")
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("[env var: EXAMPLE_UNITS]", result.output)

        envvars = ["EXAMPLE_PRIMARY_UNITS", "EXAMPLE_FALLBACK_UNITS"]
        option = Option(["--units"], envvar=envvars, show_envvar=True, required=True)
        result = CliRunner().invoke(Command("example", params=[option]), [])
        self.assertEqual(result.exit_code, 2, result.output)
        self.assertIn("'EXAMPLE_PRIMARY_UNITS', 'EXAMPLE_FALLBACK_UNITS'", result.output)

    def test_url_fragment_without_path(self):
        from marshmallow import ValidationError, validate

        check = validate.URL()
        for url in ("https://example.org#part", "https://example.org/path#part"):
            try:
                actual = check(url)
            except ValidationError as exc:
                self.fail(f"URL validator rejected {url!r}: {exc}")
            self.assertEqual(actual, url)
        with self.assertRaises(ValidationError):
            check("#part")


if __name__ == "__main__":
    source, package, method = sys.argv[1:]
    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    imported = importlib.import_module(package)
    if not Path(imported.__file__).resolve().is_relative_to(source / package):
        raise RuntimeError(f"{package!r} was not imported from the pinned source")
    unittest.main(argv=[sys.argv[0], f"ProspectiveChecks.{method}"])
