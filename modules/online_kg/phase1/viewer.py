"""Render a standalone graph explorer from a validated snapshot."""
from pathlib import Path

from .extract import encode


def render_html(snapshot):
    template = Path(__file__).with_name("viewer.html").read_text()
    data = encode(snapshot).replace("<", "\\u003c")
    return template.replace("__GRAPH_DATA__", data)


def render(snapshot, path):
    path.write_text(render_html(snapshot), encoding="utf-8")
