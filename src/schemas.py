"""
Pydantic schemas for the RAAPID Grounded Clinical RAG Service.
All LLM outputs are validated against these schemas before being returned.
"""
from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A reference to a specific chunk that was used in the answer."""
    doc_id: str = Field(description="Document identifier (e.g., CHART-001)")
    chunk_id: str = Field(description="Chunk identifier within the document")
    text_excerpt: str = Field(description="Relevant excerpt (first 300 chars of chunk)")
    similarity_score: float = Field(ge=0.0, le=1.0, description="Retrieval cosine similarity score")


class ICD10Code(BaseModel):
    """An ICD-10-CM code with metadata."""
    code: str = Field(description="ICD-10-CM code (e.g., E11.65)")
    description: str = Field(description="Official ICD-10 short description")
    hcc_category: Optional[str] = Field(
        default=None,
        description="HCC risk category if applicable (e.g., HCC 18 - Diabetes with Chronic Complications)"
    )


class EligibilityResult(BaseModel):
    """Member eligibility information from the eligibility tool."""
    member_id: str = Field(description="Member identifier")
    is_eligible: bool = Field(description="Whether the member is currently eligible")
    plan_type: str = Field(description="Plan type (e.g., Medicare Advantage)")
    plan_id: str = Field(description="Plan identifier")
    effective_date: str = Field(description="Coverage effective date (YYYY-MM-DD)")
    termination_date: Optional[str] = Field(
        default=None,
        description="Coverage termination date if applicable"
    )


class QueryResponse(BaseModel):
    """
    Schema-enforced JSON output for every RAG query.
    This is the ONLY response format returned by the service.
    """
    answer: str = Field(
        description="Grounded answer with inline [chunk_id] citations. "
                    "Empty string if refused=True."
    )
    citations: list[Citation] = Field(
        description="Source chunks that support the answer, ordered by relevance."
    )
    icd_codes: Optional[list[ICD10Code]] = Field(
        default=None,
        description="ICD-10 codes identified or looked up during query processing."
    )
    eligibility: Optional[EligibilityResult] = Field(
        default=None,
        description="Member eligibility result if the eligibility tool was called."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Confidence that the answer is fully supported by retrieved context. "
            "0.9-1.0=high, 0.6-0.8=medium, 0.3-0.5=partial, 0.0-0.2=low/refused."
        )
    )
    missing_information: Optional[str] = Field(
        default=None,
        description=(
            "Description of information that was NOT found in the corpus but would "
            "be needed for a complete answer. Human reviewer should check this."
        )
    )
    tool_calls_made: list[str] = Field(
        description="Names of tools invoked during query processing (e.g., ['lookup_icd10'])."
    )
    refused: bool = Field(
        description="True if the query was refused because the answer cannot be "
                    "grounded in retrieved context."
    )
    refusal_reason: Optional[str] = Field(
        default=None,
        description="Human-readable explanation of why the query was refused."
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "answer": "Patient John Smith has Type 2 Diabetes with diabetic nephropathy [CHART-001-C1]. The applicable ICD-10 code is E11.65 [GUIDE-001-C2].",
                "citations": [
                    {
                        "doc_id": "CHART-001",
                        "chunk_id": "CHART-001-C1",
                        "text_excerpt": "Type 2 Diabetes Mellitus with diabetic nephropathy...",
                        "similarity_score": 0.87
                    }
                ],
                "icd_codes": [
                    {"code": "E11.65", "description": "Type 2 diabetes mellitus with hyperglycemia", "hcc_category": "HCC 18"}
                ],
                "eligibility": None,
                "confidence": 0.88,
                "missing_information": None,
                "tool_calls_made": ["lookup_icd10"],
                "refused": False,
                "refusal_reason": None
            }
        }
    }
