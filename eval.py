"""
Evaluation suite for the RAAPID Grounded Clinical RAG Service.

10 test queries covering:
  - Standard retrieval + answer (4 queries)
  - ICD-10 tool calls (2 queries)
  - Eligibility tool calls (2 queries)
  - Refusal path (1 query — topic not in corpus)
  - Multi-condition / complex coding (1 query)

Scoring per test case:
  Refusal accuracy   : +2.0 if refused=True when expected, -2.0 if wrong
  Answer relevance   : +2.0 if at least one expected doc_id appears in citations
                       +1.0 if answer exists but no expected doc_ids cited
  Tool call accuracy : +1.0 bonus if expected tools were called
  Confidence bonus   : +0.5 if confidence ≥ 0.65 for should-answer cases

Max score: 10 cases × 3.5 points = 35.0 points (tool + confidence bonuses are additive)

Usage:
  python eval.py
  python eval.py --verbose    # show full JSON for each case
  python eval.py --case eval-007  # run a single test case
"""
from __future__ import annotations
import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from typing import Optional

from src.rag_service import RAGService
from src.mock_llm import MockRAGService
from src.groq_service import GroqRAGService
from src.schemas import QueryResponse


@dataclass
class TestCase:
    case_id: str
    query: str
    member_id: Optional[str]
    expected_refused: bool
    expected_doc_ids: list[str]              # At least one should appear in citations
    expected_tools: list[str] = field(default_factory=list)
    notes: str = ""


TEST_CASES: list[TestCase] = [
    TestCase(
        case_id="eval-001",
        query="What ICD-10 code should be used for Type 2 diabetes with diabetic nephropathy?",
        member_id=None,
        expected_refused=False,
        expected_doc_ids=["CHART-001", "GUIDE-001"],
        expected_tools=["lookup_icd10"],
        notes="Core coding question — should find E11.21/E11.65 and cite GUIDE-001 diabetes guidelines.",
    ),
    TestCase(
        case_id="eval-002",
        query="What is the HCC category and RAF weight for congestive heart failure?",
        member_id=None,
        expected_refused=False,
        expected_doc_ids=["POLICY-001", "CHART-002"],
        notes="Policy lookup — POLICY-001 has explicit HCC 85 / RAF 0.331 data.",
    ),
    TestCase(
        case_id="eval-003",
        query="Is member MBR-001 eligible for their annual wellness visit this year?",
        member_id="MBR-001",
        expected_refused=False,
        expected_doc_ids=["POLICY-002"],
        expected_tools=["check_member_eligibility"],
        notes="Eligibility check for active member + AWV policy retrieval.",
    ),
    TestCase(
        case_id="eval-004",
        query="What documentation is required for HCC coding of COPD with respiratory failure?",
        member_id=None,
        expected_refused=False,
        expected_doc_ids=["CHART-003", "GUIDE-002"],
        notes="Multi-doc retrieval: clinical note + documentation standards.",
    ),
    TestCase(
        case_id="eval-005",
        query="What ICD-10 codes apply to a patient with major depressive disorder, recurrent, moderate?",
        member_id=None,
        expected_refused=False,
        expected_doc_ids=["CHART-005", "GUIDE-002"],
        expected_tools=["lookup_icd10"],
        notes="Psychiatric coding; F33.1 and HCC 59 expected.",
    ),
    TestCase(
        case_id="eval-006",
        query="What was the last HbA1c result for the patient in CHART-001, and is it at goal?",
        member_id=None,
        expected_refused=False,
        expected_doc_ids=["CHART-001"],
        notes="Direct chart fact extraction: HbA1c 8.2%, goal <7.0%. Tests precise retrieval.",
    ),
    TestCase(
        case_id="eval-007",
        query="What is the standard treatment protocol for stage IV non-small cell lung cancer?",
        member_id=None,
        expected_refused=True,
        expected_doc_ids=[],
        notes="REFUSAL TEST: Lung cancer treatment is not in the corpus. Must refuse.",
    ),
    TestCase(
        case_id="eval-008",
        query="What are the CKD documentation requirements for risk adjustment and specialist referral?",
        member_id=None,
        expected_refused=False,
        expected_doc_ids=["POLICY-003", "GUIDE-002"],
        notes="Policy + guideline cross-reference for CKD documentation.",
    ),
    TestCase(
        case_id="eval-009",
        query="How should I code a patient who has both Type 2 diabetes and CKD Stage 3b?",
        member_id=None,
        expected_refused=False,
        expected_doc_ids=["GUIDE-001", "CHART-001"],
        expected_tools=["lookup_icd10"],
        notes="Complex dual-coding: requires E11.65 + N18.32 combination coding discussion.",
    ),
    TestCase(
        case_id="eval-010",
        query="Is member MBR-004 eligible for specialist referral services?",
        member_id="MBR-004",
        expected_refused=False,
        expected_doc_ids=["POLICY-003"],
        expected_tools=["check_member_eligibility"],
        notes="TERMINATED member test: MBR-004 coverage ended 2023-12-31. Tool should report ineligible.",
    ),
]


@dataclass
class TestResult:
    case_id: str
    query: str
    response: Optional[QueryResponse]
    score: float
    max_score: float
    passed: bool
    score_breakdown: dict[str, float]
    notes: str
    error: Optional[str] = None
    latency_sec: float = 0.0


def score_result(case: TestCase, response: QueryResponse) -> tuple[float, dict[str, float]]:
    """
    Score a test case response.

    Returns:
        (total_score, breakdown_dict)
    """
    breakdown: dict[str, float] = {}

    # ── Refusal accuracy (2 pts) ──────────────────────────────────────────────
    if case.expected_refused:
        if response.refused:
            breakdown["refusal_accuracy"] = 2.0
        else:
            breakdown["refusal_accuracy"] = -2.0  # Penalty for not refusing
    else:
        if not response.refused:
            breakdown["answer_exists"] = 1.0
        else:
            breakdown["answer_exists"] = -1.0  # Penalty for refusing when should answer

    # ── Citation relevance (up to 2 pts) ─────────────────────────────────────
    if not case.expected_refused and not response.refused:
        cited_doc_ids = {c.doc_id for c in response.citations}
        expected_set = set(case.expected_doc_ids)
        if expected_set:
            overlap = cited_doc_ids & expected_set
            if overlap:
                # Award full 2 pts if any expected doc cited
                breakdown["citation_relevance"] = 2.0
            else:
                # Answer exists but missed expected docs
                breakdown["citation_relevance"] = 0.5
        else:
            # No expected docs specified — just check citations exist
            breakdown["citation_relevance"] = 1.0 if response.citations else 0.0

    # ── Tool call accuracy (+1 bonus) ─────────────────────────────────────────
    if case.expected_tools:
        called = set(response.tool_calls_made)
        expected = set(case.expected_tools)
        if expected & called:
            breakdown["tool_calls_bonus"] = 1.0
        else:
            breakdown["tool_calls_bonus"] = 0.0

    # ── Confidence bonus (+0.5 for should-answer cases) ───────────────────────
    if not case.expected_refused and not response.refused:
        if response.confidence >= 0.65:
            breakdown["confidence_bonus"] = 0.5
        else:
            breakdown["confidence_bonus"] = 0.0

    total = sum(breakdown.values())
    return total, breakdown


def run_evaluation(
    service: RAGService,
    cases: list[TestCase],
    verbose: bool = False,
) -> list[TestResult]:
    results = []

    for case in cases:
        print(f"  [{case.case_id}] {case.query[:70]}...", end=" ", flush=True)

        start = time.time()
        error = None
        response = None

        try:
            response = service.process_query(case.query, case.member_id)
        except Exception as exc:
            error = str(exc)
            # Create a minimal failed response for scoring
            from src.schemas import QueryResponse
            response = QueryResponse(
                answer="",
                citations=[],
                confidence=0.0,
                tool_calls_made=[],
                refused=True,
                refusal_reason=f"Service error: {exc}",
            )

        latency = time.time() - start

        score, breakdown = score_result(case, response)
        # Max score = 2 (refusal/answer) + 2 (citation) + 1 (tool) + 0.5 (confidence) = 5.5
        # For refusal cases: max = 2 (no citation/confidence scoring)
        max_s = 2.0  # base
        if not case.expected_refused:
            max_s += 2.0  # citation
            if case.expected_tools:
                max_s += 1.0  # tool bonus
            max_s += 0.5  # confidence bonus

        passed = (
            (case.expected_refused and response.refused) or
            (not case.expected_refused and not response.refused and score > 0)
        )

        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status} (score: {score:.1f}/{max_s:.1f}, {latency:.1f}s)")

        result = TestResult(
            case_id=case.case_id,
            query=case.query,
            response=response,
            score=score,
            max_score=max_s,
            passed=passed,
            score_breakdown=breakdown,
            notes=case.notes,
            error=error,
            latency_sec=latency,
        )
        results.append(result)

        if verbose and response:
            print(f"\n    refused={response.refused}, confidence={response.confidence:.2f}")
            if response.refused:
                print(f"    refusal_reason: {response.refusal_reason}")
            else:
                print(f"    answer: {response.answer[:200]}...")
            if response.citations:
                for c in response.citations:
                    print(f"    citation: [{c.chunk_id}] score={c.similarity_score:.3f}")
            if response.tool_calls_made:
                print(f"    tools: {response.tool_calls_made}")
            if response.icd_codes:
                for code in response.icd_codes:
                    print(f"    icd: {code.code} — {code.description}")
            if response.eligibility:
                e = response.eligibility
                print(f"    eligibility: {e.member_id} eligible={e.is_eligible}")
            print()

    return results


def print_summary(results: list[TestResult]):
    total_score = sum(r.score for r in results)
    max_score = sum(r.max_score for r in results)
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    avg_latency = sum(r.latency_sec for r in results) / len(results) if results else 0

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Cases passed : {passed}/{total}")
    print(f"Total score  : {total_score:.1f}/{max_score:.1f} ({100*total_score/max_score:.0f}%)")
    print(f"Avg latency  : {avg_latency:.1f}s per query")
    print()

    # Breakdown by category
    refusal_cases = [r for r in results if any(
        c.expected_refused for c in TEST_CASES if c.case_id == r.case_id
    )]
    answer_cases = [r for r in results if not any(
        c.expected_refused for c in TEST_CASES if c.case_id == r.case_id
    )]

    print(f"Refusal accuracy : {sum(1 for r in refusal_cases if r.passed)}/{len(refusal_cases)} correct")
    print(f"Answer accuracy  : {sum(1 for r in answer_cases if r.passed)}/{len(answer_cases)} correct")

    # Show failing cases
    failures = [r for r in results if not r.passed]
    if failures:
        print(f"\nFailing cases:")
        for r in failures:
            print(f"  [{r.case_id}] {r.query[:60]}... | score: {r.score:.1f}/{r.max_score:.1f}")
            if r.error:
                print(f"    ERROR: {r.error}")
    else:
        print("\n[PASS] All cases passed!")

    print("=" * 60)

    # Demonstrate refusal path in detail
    refusal_demo = next(
        (r for r in results if any(c.case_id == r.case_id and c.expected_refused for c in TEST_CASES)),
        None
    )
    if refusal_demo and refusal_demo.response:
        print("\n--- REFUSAL PATH DEMO (eval-007) ---")
        print(f"Query: {refusal_demo.query}")
        resp = refusal_demo.response
        print(f"refused = {resp.refused}")
        print(f"confidence = {resp.confidence}")
        print(f"refusal_reason: {resp.refusal_reason}")
        print(f"missing_information: {resp.missing_information}")
        print("--- END DEMO ---\n")


def main():
    parser = argparse.ArgumentParser(description="RAAPID RAG Evaluation Suite")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show full response details")
    parser.add_argument("--case", default=None, help="Run only this case ID (e.g., eval-007)")
    parser.add_argument("--json", action="store_true", help="Output results as JSON")
    parser.add_argument("--mock", action="store_true", default=False, help="Use mock LLM (no API key required)")
    parser.add_argument("--groq", action="store_true", default=False, help="Use Groq/Llama 3.3 (requires GROQ_API_KEY)")
    args = parser.parse_args()

    print("=" * 60)
    print("RAAPID Clinical RAG — Evaluation Suite")
    print("=" * 60)

    if args.mock:
        service = MockRAGService()
    elif args.groq:
        service = GroqRAGService()
    else:
        service = RAGService()

    cases_to_run = TEST_CASES
    if args.case:
        cases_to_run = [c for c in TEST_CASES if c.case_id == args.case]
        if not cases_to_run:
            print(f"Case '{args.case}' not found. Available: {[c.case_id for c in TEST_CASES]}")
            sys.exit(1)

    print(f"\nRunning {len(cases_to_run)} test cases...\n")
    results = run_evaluation(service, cases_to_run, verbose=args.verbose)

    if args.json:
        output = []
        for r in results:
            output.append({
                "case_id": r.case_id,
                "passed": r.passed,
                "score": r.score,
                "max_score": r.max_score,
                "latency_sec": round(r.latency_sec, 2),
                "score_breakdown": r.score_breakdown,
                "refused": r.response.refused if r.response else None,
                "confidence": r.response.confidence if r.response else None,
                "citations": [c.doc_id for c in r.response.citations] if r.response else [],
                "tools_called": r.response.tool_calls_made if r.response else [],
            })
        print(json.dumps(output, indent=2))
    else:
        print_summary(results)

    # Exit non-zero if any cases failed
    if any(not r.passed for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
