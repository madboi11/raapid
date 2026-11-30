"""
RAAPID Grounded Clinical RAG Service — Entry Point

Supports two modes:
  1. API mode:  uvicorn main:app --reload
               POST http://localhost:8000/query
  2. CLI mode:  python main.py --query "..." [--member-id MBR-001]

Quick start:
  cp .env.example .env              # Add your ANTHROPIC_API_KEY
  pip install -r requirements.txt
  python main.py --query "What ICD-10 code for diabetic nephropathy?"
"""
from __future__ import annotations
import argparse
import json
import sys
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.rag_service import RAGService
from src.mock_llm import MockRAGService
from src.groq_service import GroqRAGService
from src.schemas import QueryResponse

# ─── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAAPID Grounded Clinical RAG Service",
    description=(
        "Retrieval-augmented generation for HCC risk adjustment coding and clinical "
        "documentation queries. Answers are grounded in an ingested document corpus; "
        "the system refuses to answer questions not supported by retrieved context."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy singleton — initialized on first request to avoid import-time side effects
_service: Optional[RAGService] = None


def get_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService()
    return _service


class QueryRequest(BaseModel):
    query: str = Field(
        ...,
        description="Natural language question about clinical documentation or risk adjustment coding.",
        examples=["What ICD-10 code should be used for Type 2 diabetes with diabetic nephropathy?"],
    )
    member_id: Optional[str] = Field(
        default=None,
        description="Optional member ID (e.g., 'MBR-001'). If provided, enables eligibility tool calls.",
        examples=["MBR-001"],
    )


@app.get("/", tags=["Health"])
def root():
    return {
        "service": "RAAPID Grounded Clinical RAG",
        "version": "1.0.0",
        "status": "healthy",
        "endpoints": {
            "query": "POST /query",
            "health": "GET /health",
            "docs": "GET /docs",
        },
    }


@app.get("/health", tags=["Health"])
def health():
    """Health check — initializes the service on first call."""
    svc = get_service()
    return {
        "status": "healthy",
        "llm_model": svc.model,
        "embedding_backend": svc.vector_store.backend_name,
        "total_chunks": svc._total_chunks,
    }


@app.post("/query", response_model=QueryResponse, tags=["RAG"])
def query(request: QueryRequest):
    """
    Process a clinical documentation or risk adjustment query.

    - Retrieves relevant chunks from the in-memory corpus.
    - Calls ICD-10 lookup and/or eligibility tools as needed.
    - Returns a schema-enforced JSON response with citations and confidence score.
    - Refuses with `refused=true` when the answer is not grounded in retrieved context.
    """
    svc = get_service()
    result = svc.process_query(request.query, request.member_id)
    return result


# ─── CLI entry point ──────────────────────────────────────────────────────────

def run_cli():
    parser = argparse.ArgumentParser(
        description="RAAPID Grounded Clinical RAG — CLI mode",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --query "What ICD-10 code for diabetic nephropathy?"
  python main.py --query "Is member MBR-001 eligible for annual wellness visit?" --member-id MBR-001
  python main.py --query "What is the treatment for lung cancer?" --show-reasoning

Demo queries (covering all pipeline paths):
  1. Standard answer:    "What is the HCC category for congestive heart failure?"
  2. Tool call (ICD-10): "What ICD-10 codes apply to COPD with respiratory failure?"
  3. Tool call (elig.):  "Is MBR-004 eligible for specialist referral?" --member-id MBR-004
  4. Refusal path:       "What is the standard treatment for stage IV lung cancer?"
  5. Low confidence:     "What is the typical outcome for patients with ESRD?"
        """,
    )
    parser.add_argument(
        "--query", "-q",
        required=True,
        help="Natural language query to process.",
    )
    parser.add_argument(
        "--member-id", "-m",
        default=None,
        help="Optional member ID (e.g., MBR-001).",
    )
    parser.add_argument(
        "--pretty", "-p",
        action="store_true",
        default=True,
        help="Pretty-print JSON output (default: True).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        default=False,
        help="Output compact JSON (overrides --pretty).",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        default=False,
        help="Use mock LLM (no API key required). Runs real retrieval + tools, skips Claude API call.",
    )
    parser.add_argument(
        "--groq",
        action="store_true",
        default=False,
        help="Use Groq (Llama 3.3 70B) instead of Claude. Requires GROQ_API_KEY in .env. Free at console.groq.com",
    )

    args = parser.parse_args()
    indent = None if args.compact else 2

    print("=" * 60)
    print("RAAPID Grounded Clinical RAG Service")
    print("=" * 60)

    if args.mock:
        service = MockRAGService()
    elif args.groq:
        service = GroqRAGService()
    else:
        service = RAGService()

    print(f"\nQuery: {args.query}")
    if args.member_id:
        print(f"Member ID: {args.member_id}")
    print("-" * 60)

    result = service.process_query(args.query, args.member_id)

    # Pretty CLI output
    output = result.model_dump()

    print(f"\n{'[ANSWERED]' if not result.refused else '[REFUSED]'}")
    print(f"Confidence: {result.confidence:.2f}")

    if result.refused:
        print(f"Refusal reason: {result.refusal_reason}")
    else:
        print(f"\nAnswer:\n{result.answer}")

    if result.citations:
        print(f"\nCitations ({len(result.citations)}):")
        for c in result.citations:
            print(f"  [{c.chunk_id}] {c.doc_id} (score: {c.similarity_score:.3f})")

    if result.tool_calls_made:
        print(f"\nTools called: {', '.join(result.tool_calls_made)}")

    if result.icd_codes:
        print(f"\nICD-10 Codes:")
        for code in result.icd_codes:
            hcc = f" → {code.hcc_category}" if code.hcc_category else ""
            print(f"  {code.code}: {code.description}{hcc}")

    if result.eligibility:
        e = result.eligibility
        status = "ELIGIBLE" if e.is_eligible else "NOT ELIGIBLE"
        print(f"\nEligibility: {e.member_id} — {status} ({e.plan_type})")
        if e.termination_date:
            print(f"  Terminated: {e.termination_date}")

    if result.missing_information:
        print(f"\n[NOTE] Missing information: {result.missing_information}")

    print("\n" + "=" * 60)
    print("Full JSON output:")
    print("=" * 60)
    print(json.dumps(output, indent=indent, default=str))


if __name__ == "__main__":
    run_cli()
