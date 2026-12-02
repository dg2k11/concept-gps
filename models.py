"""Pydantic data models for ConceptGPS."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ConceptNode(BaseModel):
    id: str = Field(description="Short snake_case identifier, e.g. 'base_rate_neglect'.")
    title: str = Field(description="Concise human-readable title (2-5 words).")
    summary: str = Field(description="Plain-English 2-3 sentence explanation of the concept.")
    example: str = Field(description="One concrete example from the text illustrating this concept.")
    read_minutes: int = Field(
        ge=1, le=15, description="Estimated minutes needed to learn this concept (1 to 10)."
    )
    importance: float = Field(
        ge=0.1, le=1.0, description="Core importance weight for the document's thesis (0.1 to 1.0)."
    )
    source_location: str = Field(
        description="Page number or section heading, e.g. 'Page 2' or 'Section 3'."
    )
    source_quote: str = Field(
        description="A verbatim 10-30 word quote copied directly from the source text."
    )
    # Populated deterministically after extraction (not required from LLM)
    quote_verified: bool = False
    quote_match_score: float = 0.0


class PrereqEdge(BaseModel):
    source: str = Field(description="ID of the prerequisite concept that comes first.")
    target: str = Field(description="ID of the downstream concept that builds on source.")
    reason: str = Field(description="One short sentence explaining why source helps understand target.")
    confidence: float = Field(
        ge=0.1, le=1.0, description="Confidence that source is a true prerequisite (0.1 to 1.0)."
    )


class DiagnosticQuestion(BaseModel):
    id: str = Field(description="Unique question id, e.g. 'q1'.")
    concept_id: str = Field(description="ID of the ConceptNode this question tests.")
    question: str = Field(description="One crisp conceptual or dependency multiple-choice question.")
    options: list[str] = Field(description="Exactly 4 concise answer choices.")
    correct_index: int = Field(ge=0, le=3, description="0-based index of the single correct option.")
    explanation: str = Field(description="Short 1-2 sentence explanation of why that option is right.")


class ConceptGraphExtraction(BaseModel):
    """Schema returned directly by Gemini structured output."""

    doc_title: str = Field(description="Short descriptive title for the document.")
    doc_thesis: str = Field(description="1-2 sentence summary of the document's main argument.")
    nodes: list[ConceptNode] = Field(description="8 to 12 atomic, non-overlapping concepts.")
    edges: list[PrereqEdge] = Field(description="Directed prerequisite edges forming a DAG.")
    questions: list[DiagnosticQuestion] = Field(
        description="6 to 10 diagnostic multiple-choice questions covering key concepts."
    )
