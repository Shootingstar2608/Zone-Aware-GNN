"""Export the DACN submission report to a portable DOCX file."""
from __future__ import annotations

import html
import argparse
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/release_20261219/SUBMISSION_REPORT.md"
DESTINATION = ROOT / "docs/release_20261219/SUBMISSION_REPORT.docx"


def text_xml(value: str) -> str:
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"\*\*([^*]*)\*\*", r"\1", value)
    value = re.sub(r"\*([^*]*)\*", r"\1", value)
    return html.escape(value)


def paragraph(value: str, style: str | None = None) -> str:
    properties = "" if style is None else f"<w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr>"
    return f"<w:p>{properties}<w:r><w:t xml:space=\"preserve\">{text_xml(value)}</w:t></w:r></w:p>"


def table(lines: list[str]) -> str:
    rows = [[cell.strip() for cell in line.strip('|').split('|')] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r'[:\- ]+', cell) for cell in row)]
    columns = max(map(len, rows))
    width = 9360 // columns
    xml = ['<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/>'
           '<w:tblBorders><w:top w:val="single" w:sz="4" w:color="CCCCCC"/>'
           '<w:bottom w:val="single" w:sz="4" w:color="CCCCCC"/>'
           '<w:insideH w:val="single" w:sz="4" w:color="DDDDDD"/>'
           '</w:tblBorders></w:tblPr><w:tblGrid>']
    xml.extend(f'<w:gridCol w:w="{width}"/>' for _ in range(columns))
    xml.append('</w:tblGrid>')
    for i, row in enumerate(rows):
        xml.append('<w:tr>' + ('<w:trPr><w:tblHeader/></w:trPr>' if i == 0 else ''))
        for cell in row:
            p = paragraph(cell)
            if i == 0:
                p = p.replace('<w:r>', '<w:r><w:rPr><w:b/></w:rPr>', 1)
            xml.append(f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/></w:tcPr>{p}</w:tc>')
        xml.append('</w:tr>')
    return ''.join(xml) + '</w:tbl>'


def document_body(markdown: str) -> str:
    output: list[str] = []
    pending_table: list[str] = []
    for raw in markdown.splitlines():
        line = raw.strip()
        if line.startswith('|'):
            pending_table.append(line)
            continue
        if pending_table:
            output.append(table(pending_table))
            pending_table = []
        if not line:
            continue
        if line.startswith("### "):
            output.append(paragraph(line[4:], "Heading3"))
        elif line.startswith("## "):
            output.append(paragraph(line[3:], "Heading2"))
        elif line.startswith("# "):
            output.append(paragraph(line[2:], "Title"))
        elif re.match(r"^[-*] ", line):
            output.append(paragraph("• " + line[2:]))
        elif re.match(r"^\d+\. ", line):
            output.append(paragraph(line))
        else:
            output.append(paragraph(line))
    if pending_table:
        output.append(table(pending_table))
    output.append("<w:sectPr><w:pgSz w:w=\"11906\" w:h=\"16838\"/><w:pgMar w:top=\"1134\" w:right=\"1134\" w:bottom=\"1134\" w:left=\"1134\"/></w:sectPr>")
    return "".join(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a DACN submission report to a portable DOCX.")
    parser.add_argument("--source", type=Path, default=SOURCE, help="Input Markdown file.")
    parser.add_argument("--destination", type=Path, default=DESTINATION, help="Output DOCX file.")
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    body = document_body(source.read_text(encoding="utf-8"))
    timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    files = {
        "[Content_Types].xml": """<?xml version=\"1.0\" encoding=\"UTF-8\"?><Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\"><Default Extension=\"rels\" ContentType=\"application/vnd.openxmlformats-package.relationships+xml\"/><Default Extension=\"xml\" ContentType=\"application/xml\"/><Override PartName=\"/word/document.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml\"/><Override PartName=\"/word/styles.xml\" ContentType=\"application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml\"/><Override PartName=\"/docProps/core.xml\" ContentType=\"application/vnd.openxmlformats-package.core-properties+xml\"/></Types>""",
        "_rels/.rels": """<?xml version=\"1.0\" encoding=\"UTF-8\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument\" Target=\"word/document.xml\"/><Relationship Id=\"rId2\" Type=\"http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties\" Target=\"docProps/core.xml\"/></Relationships>""",
        "word/_rels/document.xml.rels": """<?xml version=\"1.0\" encoding=\"UTF-8\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/></Relationships>""",
        "word/document.xml": f"""<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>{body}</w:body></w:document>""",
        "word/styles.xml": """<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><w:styles xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:style w:type=\"paragraph\" w:default=\"1\" w:styleId=\"Normal\"><w:name w:val=\"Normal\"/><w:rPr><w:rFonts w:ascii=\"Times New Roman\" w:hAnsi=\"Times New Roman\"/><w:sz w:val=\"22\"/></w:rPr></w:style><w:style w:type=\"paragraph\" w:styleId=\"Title\"><w:name w:val=\"Title\"/><w:rPr><w:b/><w:sz w:val=\"32\"/></w:rPr></w:style><w:style w:type=\"paragraph\" w:styleId=\"Heading2\"><w:name w:val=\"Heading 2\"/><w:rPr><w:b/><w:sz w:val=\"28\"/></w:rPr></w:style><w:style w:type=\"paragraph\" w:styleId=\"Heading3\"><w:name w:val=\"Heading 3\"/><w:rPr><w:b/><w:sz w:val=\"24\"/></w:rPr></w:style></w:styles>""",
        "docProps/core.xml": f"""<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?><cp:coreProperties xmlns:cp=\"http://schemas.openxmlformats.org/package/2006/metadata/core-properties\" xmlns:dc=\"http://purl.org/dc/elements/1.1/\" xmlns:dcterms=\"http://purl.org/dc/terms/\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\"><dc:title>Báo cáo Đồ án chuyên ngành — Nền tảng dữ liệu và benchmark non-IID</dc:title><dc:creator>Zone-Aware GNN team</dc:creator><dcterms:created xsi:type=\"dcterms:W3CDTF\">{timestamp}</dcterms:created><dcterms:modified xsi:type=\"dcterms:W3CDTF\">{timestamp}</dcterms:modified></cp:coreProperties>""",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    print(destination)


if __name__ == "__main__":
    main()
