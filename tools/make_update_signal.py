"""Run python -m tools.make_update_signal DIRECTORY after building the release ZIP."""
import argparse
import hashlib
import json
from pathlib import Path

from bokeh import __version__
from bokeh.release import MANIFEST_NAME, package_url, read_manifest, windows_zip


def build(directory):
    archive = directory / windows_zip(__version__)
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    package = {
        "url": package_url(__version__),
        "size": archive.stat().st_size,
        "sha256": digest.hexdigest(),
    }
    manifest = {
        "schema": 1, "product": "JBL", "channel": "stable",
        "release": {"version": __version__, "package": package},
    }
    data = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    if read_manifest(data) != __version__:
        raise ValueError("Update manifest does not match this build")
    (directory / MANIFEST_NAME).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory)
