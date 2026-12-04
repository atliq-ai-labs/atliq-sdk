"""Parsers: bytes in, structural blocks out.

``LightParser`` handles text, Markdown, HTML, CSV, JSON, PDF, DOCX and XLSX with small dependencies (the
``rag`` extra). Blocks are ``heading``, ``paragraph``, ``list``, ``table`` (Markdown pipe form) and ``row`` (one
spreadsheet row, ``Header: value; Header: value``). PDFs are read with ``pdfplumber`` (falling back to
``pypdf``): headings are the lines whose font size is clearly above the page median, there is no OCR and no
table recognition. ``DoclingParser`` (extra ``docling``) is layout and table aware.
"""

from __future__ import annotations

import csv
import importlib
import io
import json
import re
import statistics
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from atliq.connectors.base import ParserConnector
from atliq.connectors.config import ConnectorConfig
from atliq.errors import ConnectorError
from atliq.rag.protocols import Block
from atliq.rag.stages._base import StageMixin

__all__ = ["DoclingParser", "LightParser", "decode_text"]

_MD_TYPES = {"text/markdown", "text/x-markdown"}
_HTML_TYPES = {"text/html", "application/xhtml+xml"}
_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def decode_text(content: bytes) -> str:
    """UTF-8 (UTF-16 only with a BOM); falls back to Latin-1 so that no document fails on encoding alone."""
    encodings = ["utf-16"] if content[:2] in (bytes([0xFF, 0xFE]), bytes([0xFE, 0xFF])) else []
    for enc in (*encodings, "utf-8-sig"):
        try:
            return content.decode(enc)
        except UnicodeError:
            continue
    return content.decode("latin-1", errors="replace")


def _need(package: str, extra: str = "rag") -> ConnectorError:
    return ConnectorError(f"parsing this format needs '{package}': pip install 'atliq-sdk[{extra}]'")


def _block(kind: str, text: str, **kw: Any) -> Block | None:
    text = text.strip()
    if not text:
        return None
    return Block(type=kind, text=text, **kw)


def _paragraphs(text: str, page: int | None = None) -> list[Block]:
    out: list[Block] = []
    for para in re.split(r"\n\s*\n", text):
        lines = [ln.strip() for ln in para.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        if all(re.match(r"^([-*•]|\d+[.)])\s+", ln) for ln in lines):
            blk = _block("list", "\n".join(lines), page=page)
        else:
            blk = _block("paragraph", " ".join(lines), page=page)
        if blk:
            out.append(blk)
    return out


def _table_text(rows: list[list[str]]) -> str:
    """A Markdown pipe table; the first non-empty row is the header."""
    cleaned = [[re.sub(r"\s+", " ", c).strip().replace("|", "\\|") for c in row] for row in rows if any(c.strip() for c in row)]
    if not cleaned:
        return ""
    width = max(len(r) for r in cleaned)
    lines = ["| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in cleaned]
    lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)


_BULLET = re.compile(r"^([-*\u2022\u25cf\u25aa]|\d+[.)])\s+")


@dataclass
class _PdfLine:
    page: int
    text: str
    size: float
    top: float
    bottom: float


class LightParser(StageMixin, ParserConnector):
    """Default parser. The format comes from the file extension, else the content type."""

    name = "light"
    version = "1.0.0"
    capabilities = {"formats": ["txt", "md", "html", "csv", "json", "pdf", "docx", "xlsx"]}

    class Config(ConnectorConfig):
        max_pages: int | None = None

    def __init__(self, max_pages: int | None = None, *, config: ConnectorConfig | dict[str, Any] | None = None) -> None:
        cfg = self._make_config(config, max_pages=max_pages)
        super().__init__(cfg)
        self.max_pages: int | None = cfg.max_pages

    def parse(self, content: bytes, content_type: str, filename: str) -> list[Block]:
        ext = Path(filename or "").suffix.lower()
        ctype = (content_type or "").split(";")[0].strip().lower()
        if ext in (".md", ".markdown") or ctype in _MD_TYPES:
            return self._markdown(decode_text(content))
        if ext in (".html", ".htm") or ctype in _HTML_TYPES:
            return self._html(decode_text(content))
        if ext == ".csv" or ctype == "text/csv":
            return self._csv(decode_text(content))
        if ext == ".json" or ctype == "application/json":
            return self._json(decode_text(content))
        if ext == ".pdf" or ctype == "application/pdf":
            return self._pdf(content)
        if ext == ".docx" or ctype == _DOCX:
            return self._docx(content)
        if ext == ".xlsx" or ctype == _XLSX:
            return self._xlsx(content)
        if ext in (".txt", ".log", ".text", "") or ctype.startswith("text/"):
            return _paragraphs(decode_text(content))
        raise ConnectorError(f"LightParser cannot parse '{filename}' ({ctype or 'unknown content type'})")

    # ------------------------------------------------------------------------------ markdown

    @staticmethod
    def _inline_text(token: Any) -> str:
        parts: list[str] = []
        for child in token.children or []:
            if child.type in ("text", "code_inline"):
                parts.append(child.content)
            elif child.type in ("softbreak", "hardbreak"):
                parts.append(" ")
            elif child.type == "image":
                parts.append(child.content)
        return "".join(parts) if token.children else token.content

    def _markdown(self, text: str) -> list[Block]:
        try:
            from markdown_it import MarkdownIt
        except ImportError as exc:  # pragma: no cover - extra not installed
            raise _need("markdown-it-py") from exc
        tokens = MarkdownIt("commonmark").enable("table").parse(text)
        blocks: list[Block] = []
        i = 0
        list_stack: list[str] = []
        list_items: list[str] = []
        while i < len(tokens):
            t = tokens[i]
            if t.type == "heading_open":
                level = int(t.tag[1:])
                inline = tokens[i + 1]
                b = _block("heading", self._inline_text(inline), level=level)
                if b:
                    blocks.append(b)
                i += 3
                continue
            if t.type in ("bullet_list_open", "ordered_list_open"):
                list_stack.append(t.type)
                if len(list_stack) == 1:
                    list_items = []
            elif t.type in ("bullet_list_close", "ordered_list_close"):
                list_stack.pop()
                if not list_stack:
                    b = _block("list", "\n".join(list_items))
                    if b:
                        blocks.append(b)
                    list_items = []
            elif t.type == "paragraph_open":
                inline = tokens[i + 1]
                content = self._inline_text(inline)
                if list_stack:
                    list_items.append(f"{'  ' * (len(list_stack) - 1)}- {content.strip()}")
                else:
                    b = _block("paragraph", content)
                    if b:
                        blocks.append(b)
                i += 3
                continue
            elif t.type in ("fence", "code_block"):
                b = _block("code", t.content, metadata={"language": t.info.strip()} if t.info else {})
                if b:
                    blocks.append(b)
            elif t.type == "table_open":
                rows: list[list[str]] = []
                j = i + 1
                while j < len(tokens) and tokens[j].type != "table_close":
                    if tokens[j].type == "tr_open":
                        rows.append([])
                    elif tokens[j].type == "inline":
                        rows[-1].append(self._inline_text(tokens[j]))
                    j += 1
                b = _block("table", _table_text(rows))
                if b:
                    blocks.append(b)
                i = j
            elif t.type == "html_block":
                b = _block("paragraph", re.sub(r"<[^>]+>", " ", t.content))
                if b:
                    blocks.append(b)
            i += 1
        return blocks

    # ------------------------------------------------------------------------------ html

    def _html(self, text: str) -> list[Block]:
        try:
            from bs4 import BeautifulSoup
            from bs4.element import NavigableString, Tag
        except ImportError as exc:  # pragma: no cover - extra not installed
            raise _need("beautifulsoup4") from exc
        soup = BeautifulSoup(text, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "svg"]):
            tag.decompose()
        blocks: list[Block] = []
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        root = soup.body or soup

        def squash(s: str) -> str:
            return re.sub(r"\s+", " ", s).strip()

        def walk(node: Tag) -> None:
            pending: list[str] = []

            def flush() -> None:
                if pending:
                    b = _block("paragraph", squash(" ".join(pending)))
                    if b:
                        blocks.append(b)
                    pending.clear()

            for child in node.children:
                if isinstance(child, NavigableString):
                    pending.append(str(child))
                    continue
                if not isinstance(child, Tag):
                    continue
                name = child.name
                if re.fullmatch(r"h[1-6]", name):
                    flush()
                    b = _block("heading", squash(child.get_text(" ")), level=int(name[1]))
                    if b:
                        blocks.append(b)
                elif name == "p":
                    flush()
                    b = _block("paragraph", squash(child.get_text(" ")))
                    if b:
                        blocks.append(b)
                elif name in ("ul", "ol"):
                    flush()
                    items = [f"- {squash(li.get_text(' '))}" for li in child.find_all("li")]
                    b = _block("list", "\n".join(items))
                    if b:
                        blocks.append(b)
                elif name == "pre":
                    flush()
                    b = _block("code", child.get_text())
                    if b:
                        blocks.append(b)
                elif name == "table":
                    flush()
                    rows = [[squash(c.get_text(" ")) for c in tr.find_all(["th", "td"])] for tr in child.find_all("tr")]
                    b = _block("table", _table_text(rows))
                    if b:
                        blocks.append(b)
                elif name in ("div", "section", "article", "main", "body", "span", "li", "blockquote", "td", "a", "b", "strong", "em", "i"):
                    if name in ("span", "a", "b", "strong", "em", "i"):
                        pending.append(child.get_text(" "))
                    else:
                        flush()
                        walk(child)
                else:
                    pending.append(child.get_text(" "))
            flush()

        walk(root)
        if title:  # the document title (``role: title``); a following <h1> replaces it as the section heading
            blocks.insert(0, Block(type="heading", text=title, level=1, metadata={"role": "title"}))
        return blocks

    # ------------------------------------------------------------------------------ tabular

    def _csv(self, text: str) -> list[Block]:
        rows = [row for row in csv.reader(io.StringIO(text)) if row]
        b = _block("table", _table_text(rows))
        return [b] if b else []

    def _json(self, text: str) -> list[Block]:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConnectorError(f"invalid JSON: {exc}") from exc
        b = _block("code", json.dumps(data, indent=2, ensure_ascii=False), metadata={"language": "json"})
        return [b] if b else []

    @staticmethod
    def _cell_text(value: Any) -> str:
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

    def _xlsx(self, content: bytes) -> list[Block]:
        """Per sheet the first non-empty row is the header; every later non-empty row is a ``row`` block with
        the text ``Header: value; Header: value`` and the metadata ``sheet`` and ``row`` (the row number).
        The sheet name is the section."""
        try:
            from openpyxl import load_workbook
        except ImportError as exc:  # pragma: no cover - extra not installed
            raise _need("openpyxl") from exc
        try:
            wb = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        except Exception as exc:
            raise ConnectorError(f"cannot read XLSX: {exc}") from exc
        blocks: list[Block] = []
        try:
            for ws in wb.worksheets:
                header: list[str] | None = None
                for number, row in enumerate(ws.iter_rows(min_row=1, values_only=True), start=1):
                    cells = ["" if c is None else self._cell_text(c) for c in row]
                    if not any(cells):
                        continue
                    if header is None:
                        header = [c or f"Column {i}" for i, c in enumerate(cells, start=1)]
                        blocks.append(Block(type="heading", text=ws.title, level=2))
                        continue
                    pairs = [f"{header[i] if i < len(header) else f'Column {i + 1}'}: {c}" for i, c in enumerate(cells) if c]
                    blocks.append(Block(type="row", text="; ".join(pairs), metadata={"sheet": ws.title, "row": str(number)}))
        finally:
            wb.close()
        return blocks

    # ------------------------------------------------------------------------------ documents

    def _pdf(self, content: bytes) -> list[Block]:
        plumber: Any
        try:
            plumber = importlib.import_module("pdfplumber")
        except ImportError:
            plumber = None
        if plumber is not None:
            try:
                return self._pdf_plumber(plumber, content)
            except Exception:  # an unreadable or odd file: pypdf may still manage (or reports it)
                pass
        return self._pdf_pypdf(content)

    def _pdf_pypdf(self, content: bytes) -> list[Block]:
        try:
            from pypdf import PdfReader
        except ImportError as exc:  # pragma: no cover - extra not installed
            raise _need("pypdf") from exc
        try:
            reader = PdfReader(io.BytesIO(content))
            pages = list(reader.pages)
        except Exception as exc:
            raise ConnectorError(f"cannot read PDF: {exc}") from exc
        blocks: list[Block] = []
        for number, page in enumerate(pages, start=1):
            if self.max_pages is not None and number > self.max_pages:
                break
            blocks.extend(_paragraphs(page.extract_text() or "", page=number))
        return blocks

    #: a line is a heading when its font size is at least this many times the page median (and it is short)
    HEADING_RATIO = 1.2
    HEADING_MAX_WORDS = 16

    def _pdf_plumber(self, pdfplumber: Any, content: bytes) -> list[Block]:
        """Text per page with ``pdfplumber``; lines whose font size is clearly above the page median become
        headings (the largest size is level 1, the next level 2, ...), consecutive lines with a normal gap
        become paragraphs."""
        lines: list[_PdfLine] = []
        medians: dict[int, float] = {}
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                if self.max_pages is not None and number > self.max_pages:
                    break
                page_lines: list[_PdfLine] = []
                for raw in page.extract_text_lines(return_chars=True) or []:
                    text = str(raw.get("text", "")).strip()
                    if not text:
                        continue
                    sizes = [float(c["size"]) for c in raw.get("chars", []) if str(c.get("text", "")).strip() and c.get("size")]
                    size = round(statistics.median(sizes), 1) if sizes else 0.0
                    page_lines.append(_PdfLine(number, text, size, float(raw.get("top", 0.0)), float(raw.get("bottom", 0.0))))
                known = [ln.size for ln in page_lines if ln.size > 0]
                medians[number] = statistics.median(known) if known else 0.0
                lines.extend(page_lines)

        def is_heading(ln: _PdfLine) -> bool:
            median = medians.get(ln.page, 0.0)
            return median > 0 and ln.size >= median * self.HEADING_RATIO and len(ln.text.split()) <= self.HEADING_MAX_WORDS

        sizes_desc = sorted({round(ln.size * 2) / 2 for ln in lines if is_heading(ln)}, reverse=True)
        blocks: list[Block] = []
        para: list[_PdfLine] = []

        def flush() -> None:
            if not para:
                return
            texts = [ln.text for ln in para]
            if all(_BULLET.match(t) for t in texts):
                blk = _block("list", "\n".join(texts), page=para[0].page)
            else:
                blk = _block("paragraph", " ".join(texts), page=para[0].page)
            if blk:
                blocks.append(blk)
            para.clear()

        previous: _PdfLine | None = None
        for ln in lines:
            if is_heading(ln):
                flush()
                level = min(sizes_desc.index(round(ln.size * 2) / 2) + 1, 6)
                if blocks and blocks[-1].type == "heading" and blocks[-1].level == level and blocks[-1].page == ln.page:
                    blocks[-1] = blocks[-1].model_copy(update={"text": blocks[-1].text + " " + ln.text})  # a wrapped heading
                else:
                    blocks.append(Block(type="heading", text=ln.text, level=level, page=ln.page))
                previous = ln
                continue
            height = max(ln.bottom - ln.top, 1.0)
            if para and (previous is None or ln.page != previous.page or ln.top - previous.bottom > 0.5 * height):
                flush()
            para.append(ln)
            previous = ln
        flush()
        return blocks

    def _docx(self, content: bytes) -> list[Block]:
        try:
            import docx
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError as exc:  # pragma: no cover - extra not installed
            raise _need("python-docx") from exc
        try:
            document = docx.Document(io.BytesIO(content))
        except Exception as exc:
            raise ConnectorError(f"cannot read DOCX: {exc}") from exc
        blocks: list[Block] = []
        items: list[str] = []

        def flush_list() -> None:
            if items:
                b = _block("list", "\n".join(items))
                if b:
                    blocks.append(b)
                items.clear()

        for element in document.element.body.iterchildren():
            tag = element.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(element, document)
                style = (para.style.name if para.style is not None else "") or ""
                text = para.text
                m = re.match(r"Heading (\d)", style)
                if style == "Title" and text.strip():
                    flush_list()
                    blocks.append(Block(type="heading", text=text.strip(), level=1))
                elif m and text.strip():
                    flush_list()
                    blocks.append(Block(type="heading", text=text.strip(), level=int(m.group(1))))
                elif style.startswith("List") and text.strip():
                    items.append(f"- {text.strip()}")
                else:
                    flush_list()
                    b = _block("paragraph", text)
                    if b:
                        blocks.append(b)
            elif tag == "tbl":
                flush_list()
                table = Table(element, document)
                rows = [[cell.text for cell in row.cells] for row in table.rows]
                b = _block("table", _table_text(rows))
                if b:
                    blocks.append(b)
        flush_list()
        return blocks


class DoclingParser(StageMixin, ParserConnector):
    """Layout and table aware parsing with Docling (extra ``docling``). Docling is imported on first use."""

    name = "docling"
    version = "1.0.0"
    capabilities = {"formats": ["pdf", "docx", "pptx", "html", "md", "images"], "layout": True, "tables": True}

    class Config(ConnectorConfig):
        pass

    def __init__(self, *, config: ConnectorConfig | dict[str, Any] | None = None) -> None:
        super().__init__(self._make_config(config))
        self._converter: Any = None

    def _load(self) -> Any:
        if self._converter is None:
            try:
                from docling.document_converter import DocumentConverter
            except ImportError as exc:
                raise ConnectorError("DoclingParser needs docling: pip install 'atliq-sdk[docling]'") from exc
            self._converter = DocumentConverter()
        return self._converter

    def parse(self, content: bytes, content_type: str, filename: str) -> list[Block]:
        converter = self._load()
        try:
            from docling.datamodel.base_models import DocumentStream

            result = converter.convert(DocumentStream(name=filename or "document", stream=io.BytesIO(content)))
            doc = result.document
        except ConnectorError:
            raise
        except Exception as exc:
            raise ConnectorError(f"docling failed on '{filename}': {exc}") from exc
        blocks: list[Block] = []
        for item, level in doc.iterate_items():
            label = str(getattr(item, "label", "")).lower()
            page = None
            prov = getattr(item, "prov", None)
            if prov:
                page = getattr(prov[0], "page_no", None)
            if "table" in label and hasattr(item, "export_to_markdown"):
                b = _block("table", item.export_to_markdown(doc), page=page)
            else:
                text = getattr(item, "text", "") or ""
                if "section_header" in label or label == "title":
                    b = _block("heading", text, level=max(int(level) + 1 if level is not None else 1, 1), page=page)
                elif "list_item" in label:
                    b = _block("list", f"- {text}", page=page)
                elif "code" in label:
                    b = _block("code", text, page=page)
                else:
                    b = _block("paragraph", text, page=page)
            if b:
                blocks.append(b)
        return blocks
