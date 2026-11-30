"""
Groq-backed RAG service using Groq's OpenAI-compatible API (free tier).

Groq runs Llama 3.3 70B on specialized LPU hardware — very fast and free.
Sign up at console.groq.com to get a key (takes ~2 min).

This module mirrors rag_service.py exactly but uses the openai SDK
pointed at Groq's base URL instead of the anthropic SDK.

Tool calling works identically to production — the only difference is
the wire format (OpenAI JSON vs Anthropic JSON), which this module handles.
"""
from __future__ import annotations
import json
import os
import time
from typing import Optional

from openai import OpenAI
from pydantic import ValidationError
from dotenv import load_dotenv

from .corpus import DOCUMENTS
from .chunker import Chunk, chunk_all_documents
from .vector_store import VectorStore
from .tools import TOOL_DEFINITIONS, execute_tool
from .prompts import SYSTEM_PROMPT_V2, OUTPUT_SCHEMA_TOOL
from .schemas import QueryResponse, Citation, ICD10Code, EligibilityResult

load_dotenv()

MAX_TOOL_LOOPS = 6
MAX_REPAIR_ATTEMPTS = 3
MAX_API_RETRIES = 3


def _to_openai_tools(anthropic_tools: list[dict]) -> list[dict]:
    """Convert Anthropic tool schema format to OpenAI function format."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in anthropic_tools
    ]


def _to_openai_submit_tool(anthropic_tool: dict) -> dict:
    """Convert the submit_answer tool to OpenAI format."""
    return {
        "type": "function",
        "function": {
            "name": anthropic_tool["name"],
            "description": anthropic_tool["description"],
            "parameters": anthropic_tool["input_schema"],
        },
    }


class GroqRAGService:
    """
    Full RAG pipeline backed by Groq (llama-3.3-70b-versatile).
    Free tier: ~14,400 requests/day, 6,000 tokens/min.
    """

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_API_KEY is not set.\n"
                "1. Sign up free at console.groq.com\n"
                "2. Create an API key\n"
                "3. Add GROQ_API_KEY=gsk_... to your .env file"
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1",
        )
        self.model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

        print("Initializing RAAPID Clinical RAG Service (Groq / Llama 3.3 70B)...")
        print(f"  LLM: {self.model} via Groq")
        self.vector_store = VectorStore()
        self._init_corpus()
        print("  [OK] Service ready.\n")

    def _init_corpus(self):
        all_chunks = chunk_all_documents(DOCUMENTS)
        self.vector_store.index_chunks(all_chunks)
        self._total_chunks = len(all_chunks)
        print(
            f"  [OK] Indexed {self._total_chunks} chunks from {len(DOCUMENTS)} documents "
            f"({self.vector_store.backend_name} backend)"
        )

    # ── Public API ─────────────────────────────────────────────────────────────

    def process_query(self, query: str, member_id: Optional[str] = None) -> QueryResponse:
        try:
            return self._process_internal(query, member_id)
        except Exception as exc:
            return QueryResponse(
                answer="",
                citations=[],
                confidence=0.0,
                tool_calls_made=[],
                refused=True,
                refusal_reason=f"Service error: {type(exc).__name__}: {exc}",
            )

    # ── Pipeline steps ─────────────────────────────────────────────────────────

    def _process_internal(self, query: str, member_id: Optional[str]) -> QueryResponse:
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
                    "No relevant context found in the document corpus for this query. "
                    "The query may concern a topic not covered by the available documents."
                ),
                missing_information="Query topic not represented in current corpus.",
            )

        # 3. Reason with tools
        messages, tool_calls_made, tool_results = self._reason_with_tools(query, chunks, member_id)

        # 4. Extract structured output
        result = self._extract_structured_output(messages, chunks, tool_calls_made, tool_results)

        # 5. Post-process
        result = self._post_process(result, chunks, tool_results)
        return result

    def _build_context_block(self, chunks: list[Chunk]) -> str:
        parts = []
        for chunk in chunks:
            parts.append(
                f"[{chunk.chunk_id}] Source: {chunk.doc_id} | {chunk.doc_title} "
                f"(type: {chunk.doc_type}, similarity: {chunk.score:.3f})\n{chunk.text}"
            )
        return "\n\n" + ("─" * 60 + "\n\n").join(parts) + "\n\n" + "─" * 60

    def _reason_with_tools(
        self, query: str, chunks: list[Chunk], member_id: Optional[str]
    ) -> tuple[list[dict], list[str], dict]:
        context_block = self._build_context_block(chunks)
        member_hint = f"\nMember ID provided: {member_id}" if member_id else ""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {
                "role": "user",
                "content": (
                    f"RETRIEVED CONTEXT:\n{context_block}\n\n"
                    f"QUERY: {query}{member_hint}\n\n"
                    f"Answer the query using only the retrieved context above. "
                    f"Use tools as appropriate."
                ),
            },
        ]

        openai_tools = _to_openai_tools(TOOL_DEFINITIONS)
        tool_calls_made: list[str] = []
        tool_results_by_name: dict = {}

        for _ in range(MAX_TOOL_LOOPS):
            response = self._api_call_with_retry(
                model=self.model,
                messages=messages,
                tools=openai_tools,
                max_tokens=2048,
                temperature=0.1,
            )
            choice = response.choices[0]

            if choice.finish_reason == "tool_calls" and choice.message.tool_calls:
                # Append assistant message with tool calls
                messages.append({
                    "role": "assistant",
                    "content": choice.message.content,
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                        }
                        for tc in choice.message.tool_calls
                    ],
                })
                # Execute each tool and append results
                for tc in choice.message.tool_calls:
                    try:
                        args = json.loads(tc.function.arguments)
                    except json.JSONDecodeError:
                        args = {}
                    result = execute_tool(tc.function.name, args)
                    tool_calls_made.append(tc.function.name)
                    tool_results_by_name[tc.function.name] = result

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result),
                    })
            else:
                # end_turn or stop
                messages.append({
                    "role": "assistant",
                    "content": choice.message.content or "",
                })
                break

        return messages, tool_calls_made, tool_results_by_name

    def _extract_structured_output(
        self,
        reasoning_messages: list[dict],
        chunks: list[Chunk],
        tool_calls_made: list[str],
        tool_results: dict,
    ) -> QueryResponse:
        chunk_summary = "\n".join(
            f"  {c.chunk_id}: similarity={c.score:.3f}, doc={c.doc_id}"
            for c in chunks
        )
        tool_summary = ""
        if tool_results:
            tool_summary = "\n\nTOOL RESULTS:\n" + json.dumps(tool_results, indent=2)

        extraction_messages = reasoning_messages + [
            {
                "role": "user",
                "content": (
                    f"Submit the final structured answer using the submit_answer function.\n\n"
                    f"Available chunk IDs for citation:\n{chunk_summary}{tool_summary}"
                ),
            }
        ]

        openai_submit_tool = _to_openai_submit_tool(OUTPUT_SCHEMA_TOOL)
        last_error = None

        for attempt in range(1, MAX_REPAIR_ATTEMPTS + 1):
            response = self._api_call_with_retry(
                model=self.model,
                messages=extraction_messages,
                tools=[openai_submit_tool],
                tool_choice={"type": "function", "function": {"name": "submit_answer"}},
                max_tokens=2048,
                temperature=0.0,
            )

            choice = response.choices[0]
            tool_call = None
            if choice.message.tool_calls:
                tool_call = choice.message.tool_calls[0]

            if not tool_call:
                last_error = "Model did not call submit_answer"
                extraction_messages.append({"role": "assistant", "content": choice.message.content or ""})
                extraction_messages.append({
                    "role": "user",
                    "content": f"You must call submit_answer. Attempt {attempt}/{MAX_REPAIR_ATTEMPTS}."
                })
                continue

            try:
                tool_input = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError as exc:
                last_error = str(exc)
                extraction_messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": tool_call.id, "type": "function", "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments}}
                ]})
                extraction_messages.append({
                    "role": "tool", "tool_call_id": tool_call.id,
                    "content": f"JSON parse error: {exc}. Fix and retry."
                })
                continue

            # Inject real citation data
            augmented = self._augment_citations(tool_input, chunks, tool_results, tool_calls_made)

            try:
                return QueryResponse.model_validate(augmented)
            except ValidationError as exc:
                last_error = str(exc)
                extraction_messages.append({"role": "assistant", "content": None, "tool_calls": [
                    {"id": tool_call.id, "type": "function", "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments}}
                ]})
                extraction_messages.append({
                    "role": "tool", "tool_call_id": tool_call.id,
                    "content": f"Validation error (attempt {attempt}/{MAX_REPAIR_ATTEMPTS}): {exc}. Fix and retry."
                })

        # Fallback
        return QueryResponse(
            answer="Structured output failed after retries.",
            citations=[Citation(doc_id=c.doc_id, chunk_id=c.chunk_id, text_excerpt=c.text[:200], similarity_score=round(c.score, 4)) for c in chunks[:3]],
            confidence=0.1,
            tool_calls_made=list(set(tool_calls_made)),
            refused=True,
            refusal_reason=f"Structured output validation failed: {last_error}",
        )

    def _augment_citations(self, tool_input: dict, chunks: list[Chunk], tool_results: dict, tool_calls_made: list[str]) -> dict:
        augmented = dict(tool_input)
        chunk_map = {c.chunk_id: c for c in chunks}

        cited_ids = augmented.get("citations_used", [])
        valid_ids = [cid for cid in cited_ids if cid in chunk_map]

        citations = []
        for cid in valid_ids[:5]:
            c = chunk_map[cid]
            citations.append({"doc_id": c.doc_id, "chunk_id": c.chunk_id, "text_excerpt": c.text[:300], "similarity_score": round(c.score, 4)})
        if not citations:
            for c in chunks[:3]:
                citations.append({"doc_id": c.doc_id, "chunk_id": c.chunk_id, "text_excerpt": c.text[:300], "similarity_score": round(c.score, 4)})

        augmented["citations"] = citations
        augmented["tool_calls_made"] = list(set(tool_calls_made))

        if "check_member_eligibility" in tool_results:
            er = tool_results["check_member_eligibility"]
            if er.get("found") and not er.get("error"):
                augmented["eligibility"] = {
                    "member_id": er.get("member_id", ""),
                    "is_eligible": er.get("is_eligible", False),
                    "plan_type": er.get("plan_type", ""),
                    "plan_id": er.get("plan_id", ""),
                    "effective_date": er.get("effective_date", ""),
                    "termination_date": er.get("termination_date"),
                }

        if "lookup_icd10" in tool_results:
            icd = tool_results["lookup_icd10"]
            if icd.get("found"):
                augmented["icd_codes"] = [
                    {"code": c["code"], "description": c["description"], "hcc_category": c.get("hcc_category")}
                    for c in icd.get("codes", [])
                ]

        return augmented

    def _post_process(self, result: QueryResponse, chunks: list[Chunk], tool_results: dict) -> QueryResponse:
        result = result.model_copy(deep=True)
        if not result.refused and result.confidence < 0.35:
            result.missing_information = f"[LOW CONFIDENCE — HUMAN REVIEW REQUIRED] {result.missing_information or ''}".strip()

        er = tool_results.get("check_member_eligibility")
        if er and er.get("found") and not er.get("is_eligible"):
            result.missing_information = (
                f"NOTE: Member {er.get('member_id')} is NOT ELIGIBLE "
                f"(coverage terminated {er.get('termination_date')}). "
                + (result.missing_information or "")
            ).strip()

        if result.refused:
            result.answer = ""
        return result

    # ── API call with retry ────────────────────────────────────────────────────

    def _api_call_with_retry(self, **kwargs):
        from openai import RateLimitError, APIStatusError
        delays = [1.0, 2.0, 4.0]
        last_exc = None
        for attempt, delay in enumerate(delays):
            try:
                return self.client.chat.completions.create(**kwargs)
            except RateLimitError as exc:
                last_exc = exc
                if attempt < len(delays) - 1:
                    print(f"  Rate limited. Retrying in {delay}s...")
                    time.sleep(delay)
            except APIStatusError as exc:
                if exc.status_code >= 500:
                    last_exc = exc
                    if attempt < len(delays) - 1:
                        time.sleep(delay)
                else:
                    raise
        raise last_exc or RuntimeError("API call failed after retries")
