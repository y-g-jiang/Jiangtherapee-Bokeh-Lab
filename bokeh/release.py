"""Stable Windows release metadata shared by the desktop and packaging tool."""
import json
import re


REPOSITORY = "https://github.com/y-g-jiang/Jiangtherapee-Bokeh-Lab"
MANIFEST_NAME = "jbl-update.json"
MANIFEST_URL = f"{REPOSITORY}/releases/latest/download/{MANIFEST_NAME}"
MAX_BYTES = 64 * 1024


def version_tuple(version):
    if not isinstance(version, str):
        raise ValueError("Expected a version string")
    parts = version.split(".")
    if len(parts) != 3 or not all(re.fullmatch(r"0|[1-9][0-9]{0,8}", part) for part in parts):
        raise ValueError("Invalid stable version")
    return tuple(map(int, parts))


def windows_zip(version):
    return f"Jiangtherapee-Bokeh-Lab-v{version}-Windows.zip"


def package_url(version):
    return f"{REPOSITORY}/releases/download/v{version}/{windows_zip(version)}"


def read_manifest(data):
    """Return the advertised version only for a valid JBL stable release."""
    if len(data) > MAX_BYTES:
        raise ValueError("Oversized update manifest")
    feed = json.loads(data.decode("utf-8"))
    if (not isinstance(feed, dict) or type(feed.get("schema")) is not int or feed["schema"] != 1
            or feed.get("product") != "JBL" or feed.get("channel") != "stable"):
        raise ValueError("Unexpected update channel")
    release = feed.get("release")
    if release is None:
        return None
    if not isinstance(release, dict):
        raise ValueError("Invalid release record")
    version = release.get("version")
    version_tuple(version)
    package = release.get("package")
    if not isinstance(package, dict) or package.get("url") != package_url(version):
        raise ValueError("Unexpected Windows package")
    size = package.get("size")
    digest = package.get("sha256")
    if (type(size) is not int or not 0 < size < 2**53
            or not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest)):
        raise ValueError("Invalid Windows package metadata")
    return version
