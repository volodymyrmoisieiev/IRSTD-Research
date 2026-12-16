"""Exercise the GitHub installer without making network requests."""
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.request import Request

import download_weights as weights


class ReleaseTests(unittest.TestCase):
    def test_redirect(self):
        redirect = weights.ReleaseRedirect()
        request = Request(weights.BASE + "best.pt")
        for url in ("http://github.com/x", "https://github.com.example.org/x", "https://a@github.com/x"):
            with self.assertRaises(ValueError):
                redirect.redirect_request(request, None, 302, "", {}, url)
        allowed = "https://release-assets.githubusercontent.com/x?signature=test"
        self.assertEqual(redirect.redirect_request(request, None, 302, "", {}, allowed).full_url, allowed)

    def test_limits(self):
        with TemporaryDirectory(dir=weights.PROJECT, prefix=".weights-") as tmp:
            with patch.object(weights, "build_opener") as opener:
                opener.return_value.open.return_value = io.BytesIO(b"abcd")
                with self.assertRaises(ValueError):
                    weights.fetch(weights.BASE + "best.pt", Path(tmp) / "part", 3)

    def test_release(self):
        folder = weights.PROJECT / "release-assets" / weights.VERSION
        if not folder.exists():
            self.skipTest("Local release staging directory absent")
        rows = weights.read_manifest()[1]
        files = {row["url"]: folder / row["asset"] for row in rows}
        original = weights.target

        with TemporaryDirectory(dir=weights.PROJECT, prefix=".weights-") as tmp:
            def isolated(relative):
                path = original(relative)
                if path == weights.ASSETS:
                    return path
                return Path(tmp) / "installed" / path.name

            with patch.object(weights, "target", isolated), patch.object(weights, "build_opener") as opener:
                fetch = opener.return_value.open
                fetch.side_effect = lambda url, timeout: files[url].open("rb")
                weights.install(Path(tmp))
                self.assertEqual([call.args[0] for call in fetch.call_args_list], list(files))
                weights.install(Path(tmp))
                self.assertEqual(fetch.call_count, 8)
                dest = isolated(rows[0]["source"])
                with dest.open("r+b") as stream:
                    stream.write(b"bad")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    weights.install(Path(tmp))
                with dest.open("rb") as stream:
                    self.assertEqual(stream.read(3), b"bad")
