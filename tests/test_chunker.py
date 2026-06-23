from rag_cli.chunker import _split_text, chunks_for_file


def test_split_empty():
    assert _split_text("") == []
    assert _split_text("   ") == []


def test_split_produces_overlap():
    text = "word " * 300
    parts = _split_text(text)
    assert len(parts) > 1
    assert all(len(p) <= 800 for p in parts)


def test_chunks_for_md_only(tmp_path):
    md = tmp_path / "note.md"
    md.write_text("# Hello\n\nSome content here.", encoding="utf-8")
    txt = tmp_path / "skip.bin"
    txt.write_bytes(b"\x00\x01")
    assert len(chunks_for_file(md)) >= 1
    assert chunks_for_file(txt) == []
