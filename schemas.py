from pydantic import BaseModel, Field, ConfigDict
from typing import Literal
from pydantic import AliasChoices

RAGStatus = Literal["Success",
                    "NoRelevantChunks",
                    "CompanyNotFound",
                    "NoAnswerFound",
                    "MissingIndex"]


class TokenUsage(BaseModel):
    input_tokens: int | None = 0
    output_tokens: int | None = 0
    total_tokens: int | None = 0

    @classmethod
    def from_api(cls, usage):
        if usage is None:
            return cls(input_tokens=None, output_tokens=None, total_tokens=None)

        return cls(
            input_tokens=usage.prompt_tokens,
            output_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )


class RAGRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1)
    retrieval_method: Literal[
        "dense",
        "bm25",
        "hybrid"
    ] = "dense"

    use_query_rewrite: bool = Field(default=True,strict=True)

    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        strict=True
    )
    expand_context: bool = Field(default=False, strict=True)


class RetrieveRequest(RAGRequest):
    use_query_rewrite: bool = Field(default=False, strict=True)


class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")
    table_refs: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    source_types: list[str] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sha1: str | None = Field(
            default=None,
            pattern=r"^[0-9a-f]{40}$")
    id: int
    text: str = Field(min_length=1)
    page: int = Field(ge=1)
    type: Literal["table", "content"]
    heading: list[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices(
            "heading",
            "headings"
        )
    )
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)


class RetrievedChunk(BaseModel):
    sha1: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{40}$")
    page: int | None
    text: str
    id: int
    score: float | None
    expanded_from: int | None = None

class RAGResponse(BaseModel):
    status: RAGStatus
    rewritten_query: str | None
    message: str | None = None
    final_answer: str | None = None
    company_query_list: list[dict] = Field(default_factory=list)
    indexed_companies: list[dict] = Field(default_factory=list)
    selected_chunks: dict[str, list[RetrievedChunk]] = Field(default_factory=dict)
    rewrite_usage: TokenUsage = Field(default_factory=TokenUsage)
    generation_usage: TokenUsage = Field(default_factory=TokenUsage)


class ChunkUpdateRequest(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid"
    )

    text: str = Field(min_length=1)