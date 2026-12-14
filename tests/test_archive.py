import json
import zipfile

import pytest

from chorusrank import archive


def test_unpack_checks_the_archive_and_writes_only_recorded_files(tmp_path, monkeypatch):
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("data/snapshot/a.txt", "made-up data")
        z.writestr("elsewhere.txt", "not listed")
    root = tmp_path / "repo"
    root.mkdir()
    (root / "data" / "snapshot").mkdir(parents=True)
    (root / "data" / "snapshot" / "a.txt").write_text("made-up data")
    record = {"2026-12-06": {"sha256": archive.sha256(zip_path),
                             "files": {"data/snapshot/a.txt": archive.sha256(root / "data" / "snapshot" / "a.txt")}}}
    (root / "data" / "snapshot" / "a.txt").unlink()
    checksums = tmp_path / "checksums.json"
    checksums.write_text(json.dumps(record))
    monkeypatch.setattr(archive, "ROOT", root)
    monkeypatch.setattr(archive, "CHECKSUMS", checksums)
    archive.unpack("2026-12-06", zip_path)
    assert (root / "data" / "snapshot" / "a.txt").read_text() == "made-up data"
    assert not (root / "elsewhere.txt").exists()


def test_unpack_refuses_a_different_file(tmp_path, monkeypatch):
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.writestr("data/a.txt", "x")
    checksums = tmp_path / "checksums.json"
    checksums.write_text(json.dumps({"2026-12-06": {"sha256": "0" * 64, "files": {}}}))
    monkeypatch.setattr(archive, "CHECKSUMS", checksums)
    with pytest.raises(SystemExit):
        archive.unpack("2026-12-06", zip_path)
