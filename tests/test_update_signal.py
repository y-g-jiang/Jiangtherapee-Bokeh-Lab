import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from bokeh import __version__
from bokeh.release import MANIFEST_NAME, MAX_BYTES, read_manifest, version_tuple, windows_zip
from tools.make_update_signal import build


class UpdateSignalTest(unittest.TestCase):
    def test_packaged_signal_describes_the_windows_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            archive = folder / windows_zip(__version__)
            archive.write_bytes(b"example release")
            build(folder)
            data = (folder / MANIFEST_NAME).read_bytes()
            self.assertEqual(read_manifest(data), __version__)
            package = json.loads(data)["release"]["package"]
            self.assertEqual(package["size"], archive.stat().st_size)
            self.assertEqual(package["sha256"], hashlib.sha256(archive.read_bytes()).hexdigest())

    def test_version_comparison_is_numeric_and_stable_only(self):
        self.assertGreater(version_tuple("1.10.0"), version_tuple("1.9.9"))
        for invalid in ("1.01.0", "1.2.3-rc1", "1.2.3/other", "2.1", None):
            with self.assertRaises(ValueError):
                version_tuple(invalid)

    def test_rejects_a_different_product_or_package(self):
        feed = dict(schema=1, product="JBL", channel="stable", release=None)
        self.assertIsNone(read_manifest(json.dumps(feed).encode()))
        with self.assertRaises(ValueError):
            read_manifest(json.dumps(dict(feed, product="JTL")).encode())
        with self.assertRaises(ValueError):
            read_manifest(b" " * MAX_BYTES + json.dumps(feed).encode())
        package = dict(url="https://example.org/other.zip", size=10, sha256="a" * 64)
        feed["release"] = dict(version="1.2.3", package=package)
        with self.assertRaises(ValueError):
            read_manifest(json.dumps(feed).encode())
