from __future__ import annotations

import io
import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from atliq.errors import ConnectorError
from atliq.rag import (
    Block,
    CallableChunker,
    Chunk,
    DoclingParser,
    FixedChunker,
    LightParser,
    SentenceChunker,
    StructureChunker,
)
from atliq.rag.util import count_tokens

WORDS = ["refund", "annual", "plan", "policy", "order", "days", "support", "email", "process", "invoice", "tax", "card"]


def _para(n: int, seed: int = 0) -> str:
    words = [WORDS[(i * 7 + seed) % len(WORDS)] for i in range(n)]
    # sentences of 8 words
    return " ".join(w + ("." if (i + 1) % 8 == 0 else "") for i, w in enumerate(words))


# --------------------------------------------------------------------------- chunkers


def test_structure_chunker_tracks_heading_paths_and_starts_chunks_at_headings() -> None:
    blocks = [
        Block(type="heading", text="Handbook", level=1),
        Block(type="paragraph", text="Intro text."),
        Block(type="heading", text="Refunds", level=2),
        Block(type="paragraph", text="Refund text."),
        Block(type="heading", text="Eligibility", level=3),
        Block(type="paragraph", text="Eligibility text."),
        Block(type="heading", text="Shipping", level=2),
        Block(type="paragraph", text="Shipping text."),
    ]
    chunks = StructureChunker(max_tokens=100, overlap=10).chunk(blocks)
    assert [c.heading_path for c in chunks] == [
        ["Handbook"],
        ["Handbook", "Refunds"],
        ["Handbook", "Refunds", "Eligibility"],
        ["Handbook", "Shipping"],
    ]
    assert [c.index for c in chunks] == [0, 1, 2, 3]
    assert chunks[1].text == "Refund text."


def test_structure_chunker_packs_small_blocks_and_splits_big_ones_with_overlap() -> None:
    long = _para(200)
    chunks = StructureChunker(max_tokens=60, overlap=12).chunk([Block(type="paragraph", text=long)])
    assert len(chunks) > 3
    assert all(c.token_count is not None and c.token_count <= 60 for c in chunks)
    # consecutive chunks of one section share their boundary (the overlap)
    for a, b in zip(chunks, chunks[1:], strict=False):
        tail = a.text.split()[-3:]
        assert " ".join(tail) in b.text


def test_structure_chunker_splits_tables_repeating_the_header() -> None:
    rows = ["plan | price"] + [f"plan{i} | {i * 10}" for i in range(60)]
    chunks = StructureChunker(max_tokens=40, overlap=4).chunk([Block(type="table", text="\n".join(rows))])
    assert len(chunks) > 2
    assert all(c.text.startswith("plan | price") for c in chunks)
    assert all(count_tokens(c.text) <= 40 for c in chunks)
    body = "\n".join(c.text for c in chunks)
    assert all(f"plan{i} |" in body for i in range(60))


def test_chunk_settings_override_and_validation() -> None:
    blocks = [Block(type="paragraph", text=_para(120))]
    big = StructureChunker(max_tokens=400, overlap=10).chunk(blocks)
    small = StructureChunker(max_tokens=400, overlap=10).chunk(blocks, {"max_tokens": 50, "overlap": 5})
    assert len(small) > len(big)
    with pytest.raises(ValueError):
        StructureChunker(max_tokens=50, overlap=50)
    with pytest.raises(ValueError):
        StructureChunker(max_tokens=100).chunk(blocks, {"overlap": 100})


def test_sentence_chunker_never_cuts_inside_a_sentence() -> None:
    text = " ".join(f"Sentence number {i} says something about refunds and plans." for i in range(40))
    chunks = SentenceChunker(max_tokens=60, overlap=0).chunk([Block(type="paragraph", text=text)])
    assert len(chunks) > 3
    for c in chunks:
        assert c.text.startswith("Sentence number") and c.text.endswith("plans.")


def test_fixed_chunker_windows_and_overlap() -> None:
    words = [f"w{i}" for i in range(300)]
    chunks = FixedChunker(max_tokens=100, overlap=20).chunk(
        [Block(type="heading", text="Top", level=1), Block(type="paragraph", text=" ".join(words))]
    )
    assert all(c.token_count is not None and c.token_count <= 100 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]
    assert chunks[0].heading_path == ["Top"]
    covered = {w for c in chunks for w in c.text.split()}
    assert set(words) <= covered


def test_callable_chunker_normalizes_results() -> None:
    chunker = CallableChunker(lambda blocks, settings: ["alpha", {"text": "beta", "page": 3}, Chunk(text="gamma")])
    out = chunker.chunk([Block(text="x")])
    assert [c.text for c in out] == ["alpha", "beta", "gamma"]
    assert [c.index for c in out] == [0, 1, 2] and out[1].page == 3 and out[0].token_count == 1


block_strategy = st.one_of(
    st.builds(lambda n, s: Block(type="paragraph", text=_para(n, s)), st.integers(1, 150), st.integers(0, 5)),
    st.builds(lambda n: Block(type="heading", text=f"Heading {n}", level=1 + n % 3), st.integers(0, 9)),
    st.builds(lambda n: Block(type="list", text="\n".join(f"- item {i} {WORDS[i % 12]}" for i in range(n))), st.integers(1, 40)),
)


@pytest.mark.parametrize("cls", [StructureChunker, SentenceChunker, FixedChunker])
@settings(max_examples=40, deadline=None)
@given(blocks=st.lists(block_strategy, min_size=1, max_size=8), max_tokens=st.integers(20, 120))
def test_chunk_invariants(cls: type, blocks: list[Block], max_tokens: int) -> None:
    chunks = cls(max_tokens=max_tokens, overlap=max_tokens // 5).chunk(blocks)
    assert all(c.token_count is not None and c.token_count <= max_tokens for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    # every word of the content appears in some chunk
    produced = {w for c in chunks for w in c.text.split()}
    for block in blocks:
        if block.type != "heading":
            assert set(block.text.split()) <= produced


# --------------------------------------------------------------------------- parsers


def parse(name: str, data: bytes | str, ctype: str = "") -> list[Block]:
    return LightParser().parse(data.encode() if isinstance(data, str) else data, ctype, name)


def test_plain_text_paragraphs_and_lists() -> None:
    blocks = parse("a.txt", "First line\nsecond line.\n\n- one\n- two\n\nLast one.")
    assert [b.type for b in blocks] == ["paragraph", "list", "paragraph"]
    assert blocks[0].text == "First line second line."


def test_markdown_structure() -> None:
    md = (
        "# Title\n\nIntro with `code` and **bold**.\n\n## Items\n\n- alpha\n- beta\n  - nested\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n\n```python\nprint('x')\n```\n"
    )
    blocks = parse("doc.md", md)
    assert [(b.type, b.level) for b in blocks[:2]] == [("heading", 1), ("paragraph", None)]
    assert blocks[1].text == "Intro with code and bold."
    kinds = [b.type for b in blocks]
    assert kinds == ["heading", "paragraph", "heading", "list", "table", "code"]
    assert blocks[3].text.splitlines() == ["- alpha", "- beta", "  - nested"]
    assert blocks[4].text.splitlines() == ["| a | b |", "| --- | --- |", "| 1 | 2 |"]
    assert blocks[5].metadata == {"language": "python"}


def test_html_structure_drops_scripts_and_navigation() -> None:
    html = (
        "<html><head><title>Guide</title><script>evil()</script></head><body><nav>menu</nav>"
        "<h2>Refunds</h2><p>Within <b>30</b> days.</p><ul><li>one</li><li>two</li></ul>"
        "<table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table></body></html>"
    )
    blocks = parse("p.html", html)
    assert blocks[0] == Block(type="heading", text="Guide", level=1, metadata={"role": "title"})
    assert [b.type for b in blocks] == ["heading", "heading", "paragraph", "list", "table"]
    assert "evil" not in " ".join(b.text for b in blocks) and "menu" not in " ".join(b.text for b in blocks)
    assert blocks[2].text == "Within 30 days."


def test_csv_and_json() -> None:
    (table,) = parse("t.csv", "name,price\nbasic,10\npro,25\n")
    assert table.type == "table" and table.text.splitlines()[2] == "| basic | 10 |"
    (code,) = parse("t.json", json.dumps({"a": [1, 2]}))
    assert code.type == "code" and json.loads(code.text) == {"a": [1, 2]}
    with pytest.raises(ConnectorError):
        parse("bad.json", "{nope")


def _pdf(pages: list[str]) -> bytes:
    objects: list[bytes] = []
    n = len(pages)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    font_id = 3 + 2 * n
    for i, text in enumerate(pages):
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {4 + 2 * i} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def test_pdf_pages_are_recorded() -> None:
    blocks = parse("a.pdf", _pdf(["Page one text", "Page two text"]))
    assert [(b.text, b.page) for b in blocks] == [("Page one text", 1), ("Page two text", 2)]
    assert [b.page for b in LightParser(max_pages=1).parse(_pdf(["a", "b"]), "application/pdf", "x.pdf")] == [1]
    with pytest.raises(ConnectorError):
        parse("broken.pdf", b"not a pdf")


def test_docx_headings_lists_and_tables() -> None:
    import docx

    d = docx.Document()
    d.add_heading("Policy", level=1)
    d.add_paragraph("Body text.")
    d.add_paragraph("one", style="List Bullet")
    d.add_paragraph("two", style="List Bullet")
    table = d.add_table(rows=2, cols=2)
    for r, row in enumerate([["a", "b"], ["1", "2"]]):
        for c, val in enumerate(row):
            table.cell(r, c).text = val
    buf = io.BytesIO()
    d.save(buf)
    blocks = parse("p.docx", buf.getvalue())
    assert [(b.type, b.level) for b in blocks] == [("heading", 1), ("paragraph", None), ("list", None), ("table", None)]
    assert blocks[2].text == "- one\n- two" and blocks[3].text == "| a | b |\n| --- | --- |\n| 1 | 2 |"


def test_xlsx_sheets() -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Prices"
    ws.append(["plan", "price"])
    ws.append(["basic", 10])
    buf = io.BytesIO()
    wb.save(buf)
    blocks = parse("p.xlsx", buf.getvalue())
    assert blocks[0] == Block(type="heading", text="Prices", level=2)
    assert blocks[1] == Block(type="row", text="plan: basic; price: 10", metadata={"sheet": "Prices", "row": "2"})


def test_unsupported_and_docling_missing() -> None:
    with pytest.raises(ConnectorError, match="cannot parse"):
        parse("image.png", b"\x89PNG", "image/png")
    with pytest.raises(ConnectorError, match="docling"):
        DoclingParser().parse(b"x", "text/plain", "a.txt")


def test_encoding_fallback() -> None:
    (b,) = parse("a.txt", "café crème".encode("latin-1"))
    assert "caf" in b.text
