"""Typed submission schemas (the MCP tool inputs). Evidence entries are either an inline ref or a prior E-id."""
from __future__ import annotations

from typing import Literal, Union

from pydantic import BaseModel, Field

from ..verify.refs import EvidenceRef

CATEGORIES = ["dataset_version", "population", "metric_definition", "preprocessing", "baseline",
              "statistical_power", "evaluation_protocol", "erratum"]
ALL_CATEGORIES = CATEGORIES + ["other"]
CONFLICT_TYPES = ["direction", "magnitude", "significance", "ranking", "mechanism"]

RefItem = Union[str, EvidenceRef]


class Conditions(BaseModel):
    population: str = ""
    dataset: str = ""
    dataset_version: str = ""
    preprocessing: str = ""
    metric: str = ""
    baseline: str = ""
    statistical_test: str = ""


class Result(BaseModel):
    value: float
    uncertainty: float | None = None
    unit: str = ""
    n: int | None = None
    sd: float | None = None


class ClaimIn(BaseModel):
    claim_id: str
    paper_id: str
    statement: str
    conditions: Conditions = Field(default_factory=Conditions)
    result: Result | None = None
    evidence_refs: list[RefItem] = Field(min_length=1)


class ContradictionIn(BaseModel):
    contradiction_id: str
    claim_ids: list[str] = Field(min_length=2)
    conflict_type: Literal["direction", "magnitude", "significance", "ranking", "mechanism"]
    rationale: str
    evidence_refs: list[RefItem] = Field(min_length=1)
    model_confidence: float = Field(ge=0, le=1)


class MethodDifferenceIn(BaseModel):
    diff_id: str
    claim_ids: list[str] = Field(min_length=2)
    dimension: str
    description: str
    evidence_refs: list[RefItem] = Field(min_length=1)


class ReconciliationIn(BaseModel):
    reconciliation_id: str
    contradiction_id: str
    category: Literal[tuple(ALL_CATEGORIES)]  # type: ignore[valid-type]
    explanation: str
    holds: bool = False
    no_evidence_found: bool = False
    inspected_anchors: list[str] = Field(default_factory=list)
    evidence_refs: list[RefItem] = Field(default_factory=list)


class CounterEvidenceIn(BaseModel):
    counter_id: str
    reconciliation_id: str
    argument: str
    evidence_refs: list[RefItem] = Field(min_length=1)


class HeldFixed(BaseModel):
    condition: str
    value: str = ""
    evidence_refs: list[RefItem] = Field(min_length=1)


class Prediction(BaseModel):
    hypothesis: str
    prediction: str


class ExperimentIn(BaseModel):
    experiment_id: str
    contradiction_ids: list[str] = Field(min_length=1)
    question: str
    held_fixed: list[HeldFixed] = Field(min_length=1)
    varied: str
    predicted_outcomes: list[Prediction] = Field(min_length=2)
    settles: list[str] = Field(min_length=1)  # claim ids
    data_public: bool = False
    code_public: bool = False


class CorpusCreateIn(BaseModel):
    corpus_dir: str
    query: str | None = None
    seed: str | None = None
    local_folder: str | None = None
    max_papers: int = 20


class CorpusAddSourceIn(BaseModel):
    spec: str  # arxiv:ID | pmc:ID | biorxiv:DOI | medrxiv:DOI | openreview:ID | path/to.pdf


class AnchorIn(BaseModel):
    anchor_id: str
    neighbours: int = 2


class EmptyIn(BaseModel):
    pass


class ReportIn(BaseModel):
    out: str | None = None
