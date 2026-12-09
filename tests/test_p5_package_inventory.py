import argparse
import json

from scripts.reset_p5_package_inventory import run


def test_package_inventory_lists_largest_files(tmp_path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "small").write_bytes(b"x")
    (package / "large").write_bytes(b"x" * 10)
    archive = tmp_path / "package.tar.gz"
    archive.write_bytes(b"archive")
    out = tmp_path / "out"
    args = argparse.Namespace(archive=archive, package_dir=package, out=out)
    assert run(args) == 0
    report = json.loads((out / "package_inventory.json").read_text())
    assert report["archive_bytes"] == 7
    assert report["uncompressed_bytes"] == 11
    assert report["largest"][0] == {"path": "large", "bytes": 10}
