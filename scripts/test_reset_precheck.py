from __future__ import annotations

import io
import tarfile

from scripts.reset_s0_precheck import _manifest_check


def test_manifest_check_for_valid_package(tmp_path):
    package = tmp_path / "recovery.tar.gz"
    with tarfile.open(package, "w:gz") as archive:
        directory = tarfile.TarInfo("pkg")
        directory.type = tarfile.DIRTYPE
        archive.addfile(directory)
        payload = b"abc"
        info = tarfile.TarInfo("pkg/data.bin")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
        manifest = b"data.bin\t3\n"
        info = tarfile.TarInfo("pkg/manifest.tsv")
        info.size = len(manifest)
        archive.addfile(info, io.BytesIO(manifest))
    report = _manifest_check(package)
    assert report == {
        "manifest_entries": 1,
        "actual_entries": 1,
        "missing": 0,
        "extra": 0,
        "wrong_sizes": 0,
    }
