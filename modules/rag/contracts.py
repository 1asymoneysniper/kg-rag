"""Shared validation and response shape for read-only retrieval."""
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256, pattern=r"^[^\x00]+$")]
Reference = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128, pattern=r"^[^\s|;]+$")]
ScopeText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
Method = Literal["hybrid", "dense", "keyword"]


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: Reference | None = None
    record_id: Reference | None = None
    document_type: Reference | None = None
    equipment: Reference | None = None
    process_unit: ScopeText | None = None
    source_refs: list[Reference] = Field(default_factory=list, max_length=20)


def result_envelope(status, *, data=None, evidence=None, errors=None):
    return {"status": status, "data": data, "evidence": evidence or [], "errors": errors or []}
