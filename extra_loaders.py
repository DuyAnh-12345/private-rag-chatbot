import csv
import io
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def extract_csv(content):
    rows = csv.reader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    headers = next(rows, None)
    if not headers:
        return []
    pages = []
    for row in rows:
        if not any(cell.strip() for cell in row):
            continue
        fields = [f"{name}: {row[index] if index < len(row) else ''}" for index, name in enumerate(headers)]
        fields.extend(f"Column {index}: {value}" for index, value in enumerate(row[len(headers):], len(headers) + 1))
        pages.append(("\n".join(fields), None))
    return pages


def _paragraph_text(paragraph):
    pieces = []
    for element in paragraph.iter():
        if element.tag == f"{{{WORD_NS}}}t":
            pieces.append(element.text or "")
        elif element.tag == f"{{{WORD_NS}}}tab":
            pieces.append("\t")
        elif element.tag == f"{{{WORD_NS}}}br":
            pieces.append("\n")
    return "".join(pieces).strip()


def extract_docx(content):
    with ZipFile(io.BytesIO(content)) as document:
        root = ElementTree.fromstring(document.read("word/document.xml"))
    body = root.find(f"{{{WORD_NS}}}body")
    if body is None:
        return []
    parts = []
    for element in body:
        if element.tag == f"{{{WORD_NS}}}p":
            paragraph = _paragraph_text(element)
            if paragraph:
                parts.append(paragraph)
        elif element.tag == f"{{{WORD_NS}}}tbl":
            for row in element.findall(f"{{{WORD_NS}}}tr"):
                cells = []
                for cell in row.findall(f"{{{WORD_NS}}}tc"):
                    paragraphs = (_paragraph_text(item) for item in cell.findall(f"{{{WORD_NS}}}p"))
                    cells.append(" ".join(text for text in paragraphs if text))
                if any(cells):
                    parts.append("\t".join(cells))
    text = "\n".join(parts)
    return [(text, None)] if text else []


class _VisibleTextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = 0
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.hidden += 1
        elif tag in {"br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden -= 1
        elif tag in {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def extract_html(content):
    parser = _VisibleTextParser()
    parser.feed(content.decode("utf-8-sig"))
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    text = "\n".join(line for line in lines if line)
    return [(text, None)] if text else []


def extract_extra(filename: str, content: bytes) -> list[tuple[str, None]]:
    suffix = Path(filename).suffix.lower()
    loaders = {".csv": extract_csv, ".docx": extract_docx, ".html": extract_html}
    try:
        return loaders[suffix](content)
    except KeyError:
        raise ValueError("Supported extra files are CSV, DOCX, and HTML.") from None
