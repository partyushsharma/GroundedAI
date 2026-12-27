from ingest import parse


def test_ocr_fallback(sample_pdf, monkeypatch):
    monkeypatch.setattr(parse, "extract_page_pymupdf", lambda *_: "")
    monkeypatch.setattr(parse, "extract_all_pages_docling", lambda *_: [""])
    monkeypatch.setattr(parse, "extract_page_tesseract", lambda *_: "Scanned page")
    assert parse.extract_pdf_with_page_tiers(sample_pdf) == (["Scanned page"], ["tesseract"])
