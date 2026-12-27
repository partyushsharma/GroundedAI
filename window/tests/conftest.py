import pymupdf
import pytest


@pytest.fixture
def sample_pdf(tmp_path):
    path = tmp_path / "source.PDF"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox(page.rect, "Insurance and reporting obligations. " * 18)
        doc.save(path)
    return path
