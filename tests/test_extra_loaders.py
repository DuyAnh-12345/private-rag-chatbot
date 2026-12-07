import io
from zipfile import ZipFile

import pytest

from extra_loaders import extract_csv, extract_docx, extract_extra, extract_html


def test_csv_preserves_headers_rows_and_utf8_bom():
    content = b"\xef\xbb\xbfName,Note\r\nLan,\"hello, world\"\r\nMinh,\xc4\x91\xe1\xba\xb9p\r\n"
    assert extract_csv(content) == [
        ("Name: Lan\nNote: hello, world", None),
        ("Name: Minh\nNote: đẹp", None),
    ]


def test_csv_empty_and_header_only():
    assert extract_csv(b"") == []
    assert extract_csv(b"Name,Note\n") == []
    assert extract_csv(b"Name,Note\nLan\n") == [("Name: Lan\nNote: ", None)]


def test_html_excludes_script_style_and_decodes_entities():
    content = b"\xef\xbb\xbf<h1>Title &amp; More</h1><style>.bad { color: red }</style><p>Hello <b>world</b>.</p><script>ignore()</script>"
    assert extract_html(content) == [("Title & More\nHello world.", None)]


def test_html_without_visible_text():
    assert extract_html(b"<script>ignore()</script><style>ignore</style>") == []


def test_docx_reads_paragraphs_and_table_in_order():
    document_xml = """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
      <w:body>
        <w:p><w:r><w:t>Before</w:t></w:r></w:p>
        <w:tbl><w:tr>
          <w:tc><w:p><w:r><w:t>Name</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>Value</w:t></w:r></w:p></w:tc>
        </w:tr><w:tr>
          <w:tc><w:p><w:r><w:t>Lan</w:t></w:r></w:p></w:tc>
          <w:tc><w:p><w:r><w:t>42</w:t></w:r></w:p></w:tc>
        </w:tr></w:tbl>
        <w:p><w:r><w:t>After</w:t></w:r></w:p>
      </w:body>
    </w:document>"""
    content = io.BytesIO()
    with ZipFile(content, "w") as document:
        document.writestr("word/document.xml", document_xml)
    assert extract_docx(content.getvalue()) == [("Before\nName\tValue\nLan\t42\nAfter", None)]


def test_dispatch_is_case_insensitive_and_rejects_unknown_files():
    assert extract_extra("people.CSV", b"Name\nLan\n") == [("Name: Lan", None)]
    assert extract_extra("page.HTML", b"<p>Hello</p>") == [("Hello", None)]
    with pytest.raises(ValueError, match="Supported extra files"):
        extract_extra("notes.txt", b"Hello")
    with pytest.raises(ValueError, match="Supported extra files"):
        extract_extra("page.htm", b"<p>Hello</p>")
