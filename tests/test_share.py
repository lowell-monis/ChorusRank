import json

from chorusrank import archive


def test_share_copies_the_archive_and_writes_matching_checksum(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    zipfile = dist / "chorusrank_data_2026-12-06.zip"
    zipfile.write_bytes(b"made-up archive")
    checksums = tmp_path / "checksums.json"
    checksums.write_text(json.dumps({"2026-12-06": {"archive": zipfile.name, "bytes": 15,
                                                    "sha256": archive.sha256(zipfile), "files": {"a": "b"}}}))
    monkeypatch.setattr(archive, "DIST", dist)
    monkeypatch.setattr(archive, "CHECKSUMS", checksums)
    readme = archive.share("2026-12-06", tmp_path / "share", "https://example.org/repo", "about two hours")
    text = readme.read_text(encoding="utf-8")
    assert (tmp_path / "share" / zipfile.name).exists()
    assert archive.sha256(zipfile) in text and "chorusrank.archive unpack --file" in text
    assert "did:plc" not in text
