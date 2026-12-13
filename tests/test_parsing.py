from pathlib import Path

from rag.parsing import parse_file, table_to_markdown


def test_table_to_markdown():
    md = table_to_markdown([["Quarter", "Revenue"], ["Q3", None], [None, None]])
    assert md == "| Quarter | Revenue |\n|---|---|\n| Q3 |  |"


def test_parse_pdf_finds_text_table_and_image(sample_pdf, settings):
    els = parse_file(sample_pdf, settings.image_dir)
    kinds = {e.modality for e in els}
    assert kinds == {"text", "table", "image"}
    table = next(e for e in els if e.modality == "table")
    assert "| Q3 | 120 |" in table.text
    image = next(e for e in els if e.modality == "image")
    assert Path(image.image_path).is_file()
