# RAAPID Applied AI Engineer — Take-Home Assignment

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2a. Use Anthropic Claude (paid)
cp .env.example .env
# Edit .env: ANTHROPIC_API_KEY=sk-ant-...

# 2b. Use Groq — free, Llama 3.3 70B (console.groq.com, ~2 min signup)
# Edit .env: GROQ_API_KEY=gsk_...  EMBEDDING_BACKEND=tfidf

# 3. Run a query (CLI)
python main.py --query "What ICD-10 code for Type 2 diabetes with diabetic nephropathy?"
python main.py --groq --query "..."          # Groq / Llama 3.3
python main.py --mock --query "..."          # No API key required

# 4. Try the refusal path
python main.py --groq --query "What is the treatment protocol for stage IV lung cancer?"

# 5. Try with eligibility tool
python main.py --groq --query "Is member MBR-004 eligible for specialist referral?" --member-id MBR-004

# 6. Run the full eval suite (10 queries)
python eval.py --groq --verbose              # live LLM
python eval.py --mock --verbose              # offline, no API key

# 7. Smoke-test all components (no API key)
python smoke_test.py

# 8. Start the FastAPI server
uvicorn main:app --reload
# Then: POST http://localhost:8000/query
```

## Demo Queries (5 key paths)

| # | Query | Expected behavior |
|---|-------|------------------|
| 1 | `"What is the HCC category and RAF weight for congestive heart failure?"` | Answer from POLICY-001, cites HCC 85 / RAF 0.331 |
| 2 | `"What ICD-10 codes apply to COPD with respiratory failure?"` | Calls `lookup_icd10`, returns J44.1 + J96.11 |
| 3 | `"Is MBR-001 eligible for annual wellness visit?" --member-id MBR-001` | Calls `check_member_eligibility`, eligible |
| 4 | `"Is MBR-004 eligible for specialist referral?" --member-id MBR-004` | Tool finds terminated member (2023-12-31) |
| 5 | `"What is the treatment for stage IV lung cancer?"` | **REFUSED** — not in corpus |

## Project Structure

```
raapid/
├── src/
│   ├── corpus.py          # 10 mock HCC clinical/policy documents
│   ├── chunker.py         # Paragraph-aware chunking (300w, 50w overlap)
│   ├── vector_store.py    # sentence-transformers + pure-NumPy TF-IDF fallback
│   ├── tools.py           # Mock ICD-10 lookup + member eligibility tools
│   ├── prompts.py         # System prompt v1 → v2 with change log
│   ├── schemas.py         # Pydantic v2 output schemas
│   ├── rag_service.py     # Main RAG pipeline — Claude / Anthropic backend
│   ├── groq_service.py    # Groq / Llama 3.3 70B backend (OpenAI-compatible)
│   └── mock_llm.py        # Offline mock — real retrieval + tools, no LLM API
├── main.py                # FastAPI endpoint + CLI (--groq / --mock flags)
├── eval.py                # 10-query evaluation suite (--groq / --mock flags)
├── smoke_test.py          # No-API-key validation of all components
├── ARCHITECTURE.md        # Architecture + design decisions (Task 1 note)
└── TASK2_ANSWERS.md       # Written answers (Task 2)
```

## Offline / No-Download Mode

If you don't want to download the sentence-transformers model (~90MB):

```bash
# In .env:
EMBEDDING_BACKEND=tfidf
```

This uses a pure-NumPy TF-IDF implementation — no extra dependencies.

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ANTHROPIC_API_KEY` | — | Anthropic API key (for `--claude` / default mode) |
| `GROQ_API_KEY` | — | Groq API key (for `--groq` mode; free at console.groq.com) |
| `LLM_MODEL` | `claude-sonnet-4-6` | Claude model override |
| `GROQ_MODEL` | `qwen/qwen3.8-27b` | Groq model override |
| `EMBEDDING_BACKEND` | `sentence-transformers` | `sentence-transformers` or `tfidf` |
