"""Read body elements from an OOXML document without loading embedded content."""
from xml.etree import ElementTree
from zipfile import ZipFile

MAX_XML_BYTES = 48 * 1024 * 1024


def word_body(source):
    with ZipFile(source) as document:
        member = document.getinfo("word/document.xml")
        if member.file_size > MAX_XML_BYTES:
            raise ValueError("Word XML exceeds the configured size limit")
        xml = document.read(member)
    declarations = xml.replace(b"\x00", b"")
    if b"<!DOCTYPE" in declarations or b"<!ENTITY" in declarations:
        raise ValueError("Word XML declarations are not supported")
    body = ElementTree.fromstring(xml).find("{*}body")
    if body is None:
        raise ValueError("Word document has no body")
    return body


def node_text(node):
    return "".join(part.text or "" for part in node.findall(".//{*}t")).strip()


def paragraph_text(paragraph):
    breaks = {"br": "\n", "cr": "\n", "tab": "\t"}
    pieces = []
    for node in paragraph.iter():
        kind = node.tag.rsplit("}", 1)[-1]
        if kind == "t":
            pieces.append(node.text or "")
        elif kind in breaks:
            pieces.append(breaks[kind])
    return "".join(pieces).strip()


def cell_text(cell):
    return "\n".join(paragraph_text(paragraph) for paragraph in cell.findall(".//{*}p")).strip()
