import pytest
from ingest.parse import extract_pdf, extract_pdf_with_page_tiers


def test_clean(sample_pdf):
    result = extract_pdf(sample_pdf)
    assert result["tier_used"] == "pymupdf"
    assert "Insurance" in result["text"]


def test_reject_html(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_text("<html>Please enable JavaScript</html>")
    for parse in (extract_pdf, extract_pdf_with_page_tiers):
        with pytest.raises(ValueError, match="Invalid PDF"):
            parse(path)
