"""Shared HTML parsing, model settings and cancellation for knowledge QA."""
import os

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from dotenv import dotenv_values

from .documents import ROOT
from .mineru import parsed_records
from .model_config import approved_external_endpoint, configured_model, local_endpoint


def html_records(content, info):
    soup = BeautifulSoup(content, "html.parser")
    for node in soup(["script", "style", "template", "noscript", "iframe"]):
        node.decompose()
    headings = {f"h{level}" for level in range(1, 7)}
    paragraphs = {"p", "li", "pre"}
    structure = headings | paragraphs | {"table", "section", "div", "article", "ul", "ol"}

    def blocks(node):
        if node.name == "table":
            return [{"type": "table", "table_body": str(node)}]
        if node.name in headings | paragraphs:
            text = node.get_text(" ", strip=True)
            if not text:
                return []
            block = {"type": "text", "text": text}
            if node.name in headings:
                block["text_level"] = int(node.name[1])
            return [block]

        result, loose = [], []
        inherited_context = False
        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                loose.append(str(child))
            elif isinstance(child, Tag):
                if child.name not in structure and not child.find(structure):
                    loose.append(child.get_text(" ", strip=True))
                    continue
                nested = blocks(child)
                prefix = " ".join(loose).strip()
                loose.clear()
                if prefix and nested and nested[0]["type"] == "text" and not nested[0].get("text_level"):
                    nested[0]["text"] = prefix + "\n" + nested[0]["text"]
                    for remaining in nested[1:]:
                        remaining["context_incomplete"] = True
                elif prefix:
                    result.append({"type": "text", "text": prefix})
                    for remaining in nested:
                        remaining["context_incomplete"] = True
                if inherited_context:
                    for remaining in nested:
                        remaining["context_incomplete"] = True
                inherited_context = inherited_context or bool(prefix)
                result.extend(nested)
        if tail := " ".join(loose).strip():
            if result and result[-1]["type"] == "text" and not result[-1].get("text_level"):
                result[-1]["text"] += "\n" + tail
                for preceding in result[:-1]:
                    preceding["context_incomplete"] = True
            else:
                for preceding in result:
                    preceding["context_incomplete"] = True
                result.append({"type": "text", "text": tail, "context_incomplete": bool(result)})
        return result

    return parsed_records(blocks(soup.body or soup), info, basis="html")


def model_for_online():
    if os.getenv("HAZOP_WEB_RULES_ONLY") == "1":
        return None
    settings = dotenv_values(ROOT / ".env", interpolate=False)
    try:
        model = configured_model(config=settings)
    except ValueError:
        return None
    if local_endpoint(model.openai_api_base) or approved_external_endpoint(model.openai_api_base, model.model_name, settings):
        return model
    return None


class AnswerStreamClosed(Exception):
    """Raised when a browser has stopped reading a streamed answer."""


def check_stream(cancelled):
    if cancelled and cancelled():
        raise AnswerStreamClosed()
