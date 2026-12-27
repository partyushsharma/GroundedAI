from ingest import parse


def test_docling_fallback(sample_pdf, monkeypatch):
    monkeypatch.setattr(parse, "extract_page_pymupdf", lambda *_: "")
    monkeypatch.setattr(parse, "extract_all_pages_docling", lambda *_: ["Table of figures " * 20])
    pages, tiers = parse.extract_pdf_with_page_tiers(sample_pdf)
    assert tiers == ["docling"]
    assert pages[0].startswith("Table")
