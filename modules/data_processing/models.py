from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass(frozen=True)
class Entity:
    start: int
    end: int
    label: str
    sentence_id: int = 0
    score: Optional[float] = None

    def as_list(self):
        values = [self.start, self.end, self.label]
        if self.score is not None:
            values.append(self.score)
        return values


@dataclass(frozen=True)
class Relation:
    head_start: int
    head_end: int
    tail_start: int
    tail_end: int
    label: str
    sentence_id: int = 0
    score: Optional[float] = None

    def as_list(self):
        return [self.head_start, self.head_end, self.tail_start, self.tail_end, self.label]


@dataclass
class Document:
    doc_key: str
    sentences: list[list[str]]
    entities: list[Entity] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    predicted_entities: list[Entity] = field(default_factory=list)
    predicted_relations: list[Relation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SourceRecord:
    doc_key: str
    sentence_id: int
    sentence_text: str
    trace_status: str
    source_file: Optional[str] = None
    source_sha256: Optional[str] = None
    location_kind: Optional[str] = None
    table_title: Optional[str] = None
    row_1_based: Optional[int] = None
    paragraph_1_based: Optional[int] = None
    source_cell_text: Optional[str] = None
    source_paragraph_text: Optional[str] = None
