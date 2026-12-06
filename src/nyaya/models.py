from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, computed_field, model_validator


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Chunk(DomainModel):
    id: str = Field(min_length=1)
    act: str = Field(min_length=1)
    year: int = Field(ge=1800, le=2100)
    chapter: str
    section_no: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source_url: HttpUrl
    page_start: int = Field(ge=1)


class Citation(DomainModel):
    act: str = Field(min_length=1)
    section_no: str = Field(min_length=1)


class AskRequest(DomainModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=20)

    @model_validator(mode="after")
    def normalize_question(self) -> "AskRequest":
        self.question = self.question.strip()
        if not self.question:
            raise ValueError("Question must contain non-whitespace text")
        return self


class TraceEvent(DomainModel):
    node: str
    latency_ms: float = Field(default=0, ge=0)
    calls: int = Field(default=0, ge=0)


class AskResponse(DomainModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    sources: list[Chunk] = Field(default_factory=list)
    route: str
    latency_ms: float = Field(ge=0)
    cost_inr: Decimal = Field(ge=0)
    cached: bool = False
    citation_fixed: bool = False
    grounded: bool = False
    rewrites: int = 0
    trace: list[TraceEvent] = Field(default_factory=list)
    mapping_notes: list[str] = Field(default_factory=list)


class TokenUsage(DomainModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)

    @computed_field
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ModelPrice(DomainModel):
    input_inr_per_million: Decimal = Field(ge=0)
    output_inr_per_million: Decimal = Field(ge=0)


class UsageRecord(DomainModel):
    model: str
    usage: TokenUsage
