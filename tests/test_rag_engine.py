from types import SimpleNamespace

from rag_engine import format_source_label, source_preview


def test_format_source_label_includes_one_based_page_number():
    doc = SimpleNamespace(
        metadata={"page": 2, "source": "/tmp/example.pdf"},
        page_content="Example content",
    )

    assert format_source_label(doc, 0) == "Source 1 | Page 3 | example.pdf"


def test_source_preview_normalizes_whitespace_and_truncates():
    doc = SimpleNamespace(metadata={}, page_content="alpha\n\n beta\tgamma " * 50)

    preview = source_preview(doc, max_chars=40)

    assert "\n" not in preview
    assert len(preview) <= 43
    assert preview.endswith("...")
