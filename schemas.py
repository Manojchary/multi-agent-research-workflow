"""Validated inputs and outputs shared by all workflow components."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class Question(StrictModel):
    id: str = Field(min_length=1)
    text: str = Field(min_length=4)
    gold_answer: str | None = None
    gold_document_ids: list[str] = Field(default_factory=list)
    type_label: Literal["single-hop-compare", "multi-hop", "numeric", "abstain"] | None = None

class Document(StrictModel):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)

class Passage(StrictModel):
    document_id: str
    title: str
    text: str
    score: float

class RetrievalResult(StrictModel):
    query: str
    passages: list[Passage]
    empty: bool

class RetrievalToolArgs(StrictModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20, strict=True)

class SummaryToolArgs(StrictModel):
    query: str = Field(min_length=1)
    passages: list[Passage]

class Summary(StrictModel):
    text: str
    citations: list[str]

class Claim(StrictModel):
    text: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)

class VerificationToolArgs(StrictModel):
    claims: list[Claim]
    passages: list[Passage]

class ClaimVerdict(StrictModel):
    claim: str
    status: Literal["supported", "unsupported", "contradicted"]
    citations: list[str] = Field(default_factory=list)
    rationale: str = ""

class Verdict(StrictModel):
    claims: list[ClaimVerdict]
    passed: bool
    unsupported_claims: list[str] = Field(default_factory=list)

class Answer(StrictModel):
    text: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    abstained: bool = False

class RunRecord(StrictModel):
    question_id: str
    answer: Answer | None = None
    termination_reason: Literal["answered", "step_limit", "verification_failed", "error"]
    steps: int = Field(ge=0)
    reflected: bool = False
    reflection_changed_answer: bool = False
    answer_before_reflection: Answer | None = None
    error: str | None = None
    latency_seconds: float = Field(ge=0)

class ToolError(StrictModel):
    code: str
    message: str
    retryable: bool = False

class SubtaskRequest(StrictModel):
    message_id: str
    run_id: str
    task: Literal["retrieve", "summarize", "verify"]
    question: str
    payload: dict = Field(default_factory=dict)

class SubtaskResponse(StrictModel):
    message_id: str
    run_id: str
    task: str
    result: dict = Field(default_factory=dict)
    error: ToolError | None = None
