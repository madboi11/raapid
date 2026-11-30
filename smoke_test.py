"""
Smoke test: validates corpus, chunker, tools, vector store, and schemas
without requiring an ANTHROPIC_API_KEY.
Run: python smoke_test.py
"""
import sys
sys.path.insert(0, ".")

print("=== Testing corpus ===")
from src.corpus import DOCUMENTS
print(f"Documents loaded: {len(DOCUMENTS)}")
for doc_id, doc in DOCUMENTS.items():
    print(f"  {doc_id}: {doc.title[:55]}")

print()
print("=== Testing chunker ===")
from src.chunker import chunk_all_documents
chunks = chunk_all_documents(DOCUMENTS)
print(f"Total chunks: {len(chunks)}")
for doc_id in list(DOCUMENTS.keys())[:5]:
    doc_chunks = [c for c in chunks if c.doc_id == doc_id]
    sample = doc_chunks[0] if doc_chunks else None
    wc = len(sample.text.split()) if sample else 0
    print(f"  {doc_id}: {len(doc_chunks)} chunks (first chunk ~{wc} words)")

print()
print("=== Testing tools (mock, no API) ===")
from src.tools import lookup_icd10, check_member_eligibility

r1 = lookup_icd10("type 2 diabetes nephropathy")
codes = [c["code"] for c in r1["codes"]]
print(f"ICD lookup DM+nephropathy: found={r1['found']}, codes={codes}")

r2 = check_member_eligibility("MBR-001", "annual_wellness_visit")
print(f"Eligibility MBR-001: eligible={r2['is_eligible']}, covered={r2['service_covered']}")

r3 = check_member_eligibility("MBR-004", "specialist_referral")
print(f"Eligibility MBR-004: eligible={r3['is_eligible']}, terminated={r3['termination_date']}")

r4 = check_member_eligibility("MBR-999", "general")
print(f"Eligibility MBR-999 (not found): found={r4['found']}, eligible={r4['is_eligible']}")

print()
print("=== Testing schemas ===")
from src.schemas import QueryResponse, Citation
c = Citation(doc_id="CHART-001", chunk_id="CHART-001-C1", text_excerpt="test", similarity_score=0.85)
q = QueryResponse(
    answer="test answer [CHART-001-C1]",
    citations=[c],
    confidence=0.85,
    tool_calls_made=["lookup_icd10"],
    refused=False
)
print(f"QueryResponse validated: confidence={q.confidence}, refused={q.refused}")
print(f"JSON preview: {q.model_dump_json()[:120]}...")

print()
print("=== Testing vector store (TF-IDF mode, no model download) ===")
import os
os.environ["EMBEDDING_BACKEND"] = "tfidf"
from src.vector_store import VectorStore
vs = VectorStore()
vs.index_chunks(chunks)
results = vs.search("type 2 diabetes HCC coding", top_k=3)
print(f"Search results for 'type 2 diabetes HCC coding': {len(results)} chunks")
for r in results:
    print(f"  [{r.chunk_id}] {r.doc_id} score={r.score:.3f} | {r.text[:80]}...")

print()
print("=== SMOKE TEST PASSED ===")
