"""
Mock LLM for offline/no-credit testing.

Runs the FULL pipeline without calling the Anthropic API:
  - Real vector retrieval
  - Real tool execution (ICD-10 lookup, eligibility check)
  - Real Pydantic schema validation
  - Deterministic answers built from retrieved chunk text

This is NOT a replacement for Claude — it's a test harness that proves
every infrastructure component works independently of the LLM API.
"""
from __future__ import annotations
import re
from typing import Optional

from .corpus import DOCUMENTS
from .chunker import Chunk, chunk_all_documents
from .vector_store import VectorStore
from .tools import execute_tool
from .schemas import QueryResponse, Citation, ICD10Code, EligibilityResult


def _should_call_icd10(query: str) -> Optional[str]:
    """Return a condition string if the query warrants an ICD-10 lookup."""
    q = query.lower()
    # Keyword patterns that suggest ICD-10 lookup is needed
    triggers = [
        (r"icd.?10|icd code|diagnosis code|diagnostic code", None),
        (r"diabetes.*nephropathy|nephropathy.*diabetes", "type 2 diabetes nephropathy"),
        (r"type 2 diabetes|t2dm|type2 dm", "type 2 diabetes"),
        (r"heart failure|chf|congestive heart", "congestive heart failure"),
        (r"copd|chronic obstructive|respiratory failure", "copd exacerbation"),
        (r"major depress|mdd|depressive disorder", "major depressive disorder"),
        (r"ckd|chronic kidney|renal failure", "chronic kidney disease"),
        (r"atrial fib|a-fib|afib", "atrial fibrillation"),
        (r"hypertension|high blood pressure", "hypertension"),
    ]
    for pattern, condition in triggers:
        if re.search(pattern, q):
            # Extract condition from query if no override
            if condition is None:
                # Pull condition phrase from query
                match = re.search(
                    r"(type [12] diabetes[\w\s]*|heart failure[\w\s]*|copd[\w\s]*|"
                    r"major depress[\w\s]*|ckd[\w\s]*|chronic kidney[\w\s]*)", q
                )
                return match.group(1).strip() if match else "diabetes"
            return condition
    return None


def _should_call_eligibility(query: str, member_id: Optional[str]) -> Optional[str]:
    """Return member_id if the query warrants an eligibility check."""
    q = query.lower()
    if member_id:
        return member_id
    # Look for inline member ID in query
    match = re.search(r"mbr-?\d+", q, re.IGNORECASE)
    if match:
        return match.group(0).upper().replace("MBR", "MBR-") if "-" not in match.group(0) else match.group(0).upper()
    return None


def _build_answer(query: str, chunks: list[Chunk], tool_results: dict) -> tuple[str, float]:
    """
    Build a grounded answer from retrieved chunks + tool results.
    Returns (answer_text, confidence).
    """
    if not chunks:
        return "", 0.0

    top_chunk = chunks[0]
    confidence = min(top_chunk.score / 0.25, 1.0) * 0.75  # Scale to max ~0.75 for mock

    # Extract the most relevant sentences from the top chunk
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', top_chunk.text) if len(s.strip()) > 30]
    q_words = set(re.findall(r'\b\w{4,}\b', query.lower()))

    # Score sentences by keyword overlap with query
    scored = []
    for sent in sentences:
        sent_words = set(re.findall(r'\b\w{4,}\b', sent.lower()))
        overlap = len(q_words & sent_words)
        scored.append((overlap, sent))
    scored.sort(reverse=True)

    # Pick top 2-3 sentences
    best_sentences = [s for _, s in scored[:3] if _ > 0]
    if not best_sentences:
        best_sentences = sentences[:2]

    answer_parts = []
    answer_parts.append(f"Based on the retrieved documentation [{top_chunk.chunk_id}]: ")
    answer_parts.append(" ".join(best_sentences))

    # Add a second source if available and relevant
    if len(chunks) > 1 and chunks[1].score > 0.15:
        second = chunks[1]
        second_sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', second.text) if len(s.strip()) > 30]
        second_scored = [(len(q_words & set(re.findall(r'\b\w{4,}\b', s.lower()))), s) for s in second_sentences]
        second_scored.sort(reverse=True)
        if second_scored and second_scored[0][0] > 0:
            answer_parts.append(f" Additionally, [{second.chunk_id}] notes: {second_scored[0][1]}")

    # Append tool result summaries
    if "lookup_icd10" in tool_results:
        icd = tool_results["lookup_icd10"]
        if icd.get("found") and icd.get("codes"):
            codes_str = ", ".join(
                f"{c['code']} ({c['description']})" + (f" -> {c['hcc_category']}" if c.get('hcc_category') else "")
                for c in icd["codes"][:2]
            )
            answer_parts.append(f" The applicable ICD-10-CM code(s): {codes_str}.")

    if "check_member_eligibility" in tool_results:
        elig = tool_results["check_member_eligibility"]
        if elig.get("found"):
            answer_parts.append(f" Eligibility check: {elig['message']}")

    return "".join(answer_parts), round(confidence, 2)


class MockRAGService:
    """
    Full RAG pipeline with a mock LLM — no Anthropic API calls.
    Used for offline testing and CI.
    """

    def __init__(self):
        print("Initializing RAAPID Clinical RAG Service (MOCK MODE)...")
        print("  LLM: mock (no API calls)")
        self.vector_store = VectorStore()
        chunks = chunk_all_documents(DOCUMENTS)
        self.vector_store.index_chunks(chunks)
        self._total_chunks = len(chunks)
        self.model = "mock"
        print(
            f"  [OK] Indexed {self._total_chunks} chunks from {len(DOCUMENTS)} documents "
            f"({self.vector_store.backend_name} backend)"
        )
        print("  [OK] Service ready (mock mode).\n")

    def process_query(self, query: str, member_id: Optional[str] = None) -> QueryResponse:
        # 1. Retrieve
        chunks = self.vector_store.search(query, top_k=5)

        # 2. Guard: refuse if no context
        if not chunks:
            return QueryResponse(
                answer="",
                citations=[],
                confidence=0.0,
                tool_calls_made=[],
                refused=True,
                refusal_reason=(
                    "[MOCK] No relevant context found in the corpus for this query. "
                    "In production, Claude would also refuse this query."
                ),
                missing_information="Query topic not covered by the available documents.",
            )

        # 3. Determine and execute tools
        tool_calls_made = []
        tool_results = {}

        icd_condition = _should_call_icd10(query)
        if icd_condition:
            result = execute_tool("lookup_icd10", {"condition": icd_condition})
            tool_calls_made.append("lookup_icd10")
            tool_results["lookup_icd10"] = result

        elig_member = _should_call_eligibility(query, member_id)
        if elig_member:
            service_type = "annual_wellness_visit" if "wellness" in query.lower() else "specialist_referral"
            result = execute_tool("check_member_eligibility", {"member_id": elig_member, "service_type": service_type})
            tool_calls_made.append("check_member_eligibility")
            tool_results["check_member_eligibility"] = result

        # 4. Build answer from chunks + tool results
        answer, confidence = _build_answer(query, chunks, tool_results)

        # 5. Build citations from real retrieved chunks
        citations = [
            Citation(
                doc_id=c.doc_id,
                chunk_id=c.chunk_id,
                text_excerpt=c.text[:300],
                similarity_score=round(c.score, 4),
            )
            for c in chunks[:3]
        ]

        # 6. Build ICD codes from tool result
        icd_codes = None
        if "lookup_icd10" in tool_results and tool_results["lookup_icd10"].get("found"):
            icd_codes = [
                ICD10Code(
                    code=c["code"],
                    description=c["description"],
                    hcc_category=c.get("hcc_category"),
                )
                for c in tool_results["lookup_icd10"].get("codes", [])
            ]

        # 7. Build eligibility from tool result
        eligibility = None
        if "check_member_eligibility" in tool_results:
            er = tool_results["check_member_eligibility"]
            if er.get("found") and not er.get("error"):
                eligibility = EligibilityResult(
                    member_id=er["member_id"],
                    is_eligible=er["is_eligible"],
                    plan_type=er["plan_type"],
                    plan_id=er["plan_id"],
                    effective_date=er["effective_date"],
                    termination_date=er.get("termination_date"),
                )

        # 8. Missing info flag for terminated member
        missing = None
        if eligibility and not eligibility.is_eligible:
            missing = (
                f"NOTE: Member {eligibility.member_id} is NOT ELIGIBLE "
                f"(coverage terminated {eligibility.termination_date})."
            )

        return QueryResponse(
            answer=answer,
            citations=citations,
            icd_codes=icd_codes,
            eligibility=eligibility,
            confidence=confidence,
            missing_information=missing,
            tool_calls_made=list(set(tool_calls_made)),
            refused=False,
        )
