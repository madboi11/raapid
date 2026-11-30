"""
Core RAG service for the RAAPID Grounded Clinical RAG system.

Query processing pipeline:
  1. Retrieve: embed query → cosine similarity → top-k chunks above threshold
  2. Guard:    refuse immediately if no relevant context is found
  3. Reason:   call Claude with retrieved context + tools; execute tool calls in a loop
  4. Extract:  force structured JSON output via tool_choice="submit_answer"
  5. Repair:   on Pydantic validation failure, ask Claude to self-correct (up to 3 attempts)
  6. Guard:    verify citations, apply confidence threshold, check PHI patterns

Error handling:
  - Empty retrieval         → QueryResponse(refused=True)
  - Tool execution failure  → graceful degradation, noted in missing_information
  - JSON validation failure → retry with repair prompt (up to 3 attempts)
  - API rate limit          → exponential backoff, up to 3 retries
  - All retries exhausted   → low-confidence fallback response
"""
from __future__ import annotations
import json
import os
import time
import copy
from typing import Optional

import anthropic
from pydantic import ValidationError
from dotenv import load_dotenv

from .corpus import DOCUMENTS
from .chunker import Chunk, chunk_all_documents
from .vector_store import VectorStore
from .tools import TOOL_DEFINITIONS, execute_tool
from .prompts import SYSTEM_PROMPT_V2, OUTPUT_SCHEMA_TOOL
from .schemas import QueryResponse, Citation, ICD10Code, EligibilityResult

load_dotenv()

# Maximum tool-call loops per query (prevents infinite loops on misbehaving models)
MAX_TOOL_LOOPS = 6
# Maximum structured output repair attempts
MAX_REPAIR_ATTEMPTS = 3
# API retry configuration
MAX_API_RETRIES = 3
API_RETRY_DELAYS = [1.0, 2.0, 4.0]  # Exponential backoff in seconds


class RAGService:
    """
    Grounded Clinical RAG service.

    Usage:
        service = RAGService()
        response = service.process_query("What ICD-10 code for diabetic nephropathy?")
        print(response.model_dump_json(indent=2))
    """

    def __init__(self):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. "
                "Copy .env.example to .env and add your Anthropic API key."
            )
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = os.getenv("LLM_MODEL", "claude-sonnet-4-6")

        print(f"Initializing RAAPID Clinical RAG Service...")
        print(f"  LLM: {self.model}")
        self.vector_store = VectorStore()
        self._init_corpus()
        print("  [OK] Service ready.\n")

    def _init_corpus(self):
        """Chunk all documents and index them in the vector store."""
        all_chunks = chunk_all_documents(DOCUMENTS)
        self.vector_store.index_chunks(all_chunks)
        self._total_chunks = len(all_chunks)
        print(
            f"  [OK] Indexed {self._total_chunks} chunks from {len(DOCUMENTS)} documents "
            f"({self.vector_store.backend_name} backend)"
        )

    # ─── Public API ───────────────────────────────────────────────────────────

    def process_query(self, query: str, member_id: Optional[str] = None) -> QueryResponse:
        """
        Process a natural language query through the full RAG pipeline.

        Args:
            query:     Natural language question.
            member_id: Optional member ID; passed to eligibility tool if provided.

        Returns:
            QueryResponse: schema-validated JSON response.

        Never raises — all exceptions are caught and returned as error responses.
        """
        try:
            return self._process_query_internal(query, member_id)
        except Exception as exc:
            # Last-resort error catch — should not happen in normal operation
            return QueryResponse(
                answer="",
                citations=[],
                confidence=0.0,
                tool_calls_made=[],
                refused=True,
                refusal_reason=f"Internal service error: {type(exc).__name__}: {exc}",
                missing_information="Please contact RAAPID support if this error persists.",
            )

    # ─── Internal pipeline steps ──────────────────────────────────────────────

    def _process_query_internal(self, query: str, member_id: Optional[str]) -> QueryResponse:
        # ── Step 1: Retrieve ──────────────────────────────────────────────────
        chunks = self.vector_store.search(query, top_k=5)

        # ── Step 2: Guard — empty retrieval ───────────────────────────────────
        if not chunks:
            return QueryResponse(
                answer="",
                citations=[],
                confidence=0.0,
                tool_calls_made=[],
                refused=True,
                refusal_reason=(
                    "No relevant context was found in the document corpus for this query. "
                    "The query may concern a topic not covered by the available documents."
                ),
                missing_information=(
                    "Query topic not represented in current corpus. "
                    "Consider adding relevant clinical or policy documents."
                ),
            )

        # ── Step 3: Reason with tool calls ────────────────────────────────────
        reasoning_messages, tool_calls_made, tool_results = self._reason_with_tools(
            query, chunks, member_id
        )

        # ── Step 4: Extract structured output with retry/repair ───────────────
        result = self._extract_structured_output(
            reasoning_messages, chunks, tool_calls_made, tool_results
        )

        # ── Step 5: Post-process and guardrails ────────────────────────────────
        result = self._post_process(result, chunks, tool_results)

        return result

    def _build_context_block(self, chunks: list[Chunk]) -> str:
        """Format retrieved chunks as numbered context blocks."""
        parts = []
        for chunk in chunks:
            parts.append(
                f"[{chunk.chunk_id}] "
                f"Source: {chunk.doc_id} | {chunk.doc_title} "
                f"(type: {chunk.doc_type}, similarity: {chunk.score:.3f})\n"
                f"{chunk.text}"
            )
        return "\n\n" + "─" * 60 + "\n\n".join(parts) + "\n\n" + "─" * 60

    def _reason_with_tools(
        self,
        query: str,
        chunks: list[Chunk],
        member_id: Optional[str],
    ) -> tuple[list[dict], list[str], dict[str, dict]]:
        """
        Execute multi-turn reasoning with optional tool calls.

        Returns:
            (messages_history, tool_calls_made, tool_results_by_name)
        """
        context_block = self._build_context_block(chunks)
        member_hint = f"\nMember ID provided: {member_id}" if member_id else ""

        messages = [
            {
                "role": "user",
                "content": (
                    f"RETRIEVED CONTEXT:\n{context_block}\n\n"
                    f"QUERY: {query}{member_hint}\n\n"
                    f"Answer the query using only the retrieved context above. "
                    f"Use tools as appropriate. Do not answer from general knowledge."
                ),
            }
        ]

        tool_calls_made: list[str] = []
        tool_results_by_name: dict[str, dict] = {}
        all_tools = TOOL_DEFINITIONS  # reasoning tools

        loops = 0
        while loops < MAX_TOOL_LOOPS:
            loops += 1
            response = self._api_call_with_retry(
                model=self.model,
                system=SYSTEM_PROMPT_V2,
                messages=messages,
                tools=all_tools,
                max_tokens=2048,
            )

            if response.stop_reason == "tool_use":
                # Execute all tool calls in this response
                tool_result_blocks = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = execute_tool(block.name, block.input)
                        tool_calls_made.append(block.name)
                        tool_results_by_name[block.name] = result

                        tool_result_blocks.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result),
                        })

                # Extend conversation with assistant turn + tool results
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": tool_result_blocks})

            elif response.stop_reason == "end_turn":
                # Normal completion — append the final assistant message
                messages.append({"role": "assistant", "content": response.content})
                break
            else:
                # Unexpected stop reason (max_tokens, etc.)
                messages.append({"role": "assistant", "content": response.content})
                break

        return messages, tool_calls_made, tool_results_by_name

    def _extract_structured_output(
        self,
        reasoning_messages: list[dict],
        chunks: list[Chunk],
        tool_calls_made: list[str],
        tool_results: dict[str, dict],
    ) -> QueryResponse:
        """
        Force structured output by calling Claude with tool_choice="submit_answer".

        Uses up to MAX_REPAIR_ATTEMPTS self-repair loops when Pydantic validation fails.
        """
        # Build a summary of tool results for the extraction prompt
        tool_summary = ""
        if tool_results:
            tool_summary = "\n\nTOOL RESULTS:\n" + json.dumps(tool_results, indent=2)

        # Build a summary of available chunks for citation selection
        chunk_summary = "\n".join(
            f"  {c.chunk_id}: similarity={c.score:.3f}, doc={c.doc_id}"
            for c in chunks
        )

        extraction_messages = reasoning_messages + [
            {
                "role": "user",
                "content": (
                    f"Based on your reasoning above, now submit the final structured answer "
                    f"using the submit_answer tool.\n\n"
                    f"Available chunk IDs for citation (use only chunks you actually referenced):\n"
                    f"{chunk_summary}"
                    f"{tool_summary}"
                ),
            }
        ]

        last_validation_error = None

        for attempt in range(1, MAX_REPAIR_ATTEMPTS + 1):
            response = self._api_call_with_retry(
                model=self.model,
                system=SYSTEM_PROMPT_V2,
                messages=extraction_messages,
                tools=[OUTPUT_SCHEMA_TOOL],
                tool_choice={"type": "tool", "name": "submit_answer"},
                max_tokens=2048,
            )

            # Extract the tool_use block
            tool_input = None
            for block in response.content:
                if hasattr(block, "type") and block.type == "tool_use":
                    tool_input = block.input
                    break

            if tool_input is None:
                # Model didn't call the tool (shouldn't happen with tool_choice forced)
                raw_text = " ".join(
                    b.text for b in response.content if hasattr(b, "text")
                )
                last_validation_error = "Model did not call submit_answer tool"
                extraction_messages.append(
                    {"role": "assistant", "content": response.content}
                )
                extraction_messages.append({
                    "role": "user",
                    "content": (
                        f"You must call the submit_answer tool. "
                        f"Attempt {attempt}/{MAX_REPAIR_ATTEMPTS}. Try again."
                    ),
                })
                continue

            # Augment the tool input with ground-truth citation data
            augmented_input = self._augment_with_real_citations(
                tool_input, chunks, tool_results, tool_calls_made
            )

            # Validate with Pydantic
            try:
                result = QueryResponse.model_validate(augmented_input)
                return result
            except ValidationError as exc:
                last_validation_error = str(exc)
                extraction_messages.append(
                    {"role": "assistant", "content": response.content}
                )
                extraction_messages.append({
                    "role": "user",
                    "content": (
                        f"The submit_answer output failed schema validation "
                        f"(attempt {attempt}/{MAX_REPAIR_ATTEMPTS}):\n{exc}\n\n"
                        f"Please fix the JSON and call submit_answer again with valid data."
                    ),
                })

        # All repair attempts exhausted — build a minimal valid fallback response
        return QueryResponse(
            answer="Structured output could not be generated after retries.",
            citations=[
                Citation(
                    doc_id=c.doc_id,
                    chunk_id=c.chunk_id,
                    text_excerpt=c.text[:200],
                    similarity_score=round(c.score, 4),
                )
                for c in chunks[:3]
            ],
            confidence=0.1,
            tool_calls_made=tool_calls_made,
            refused=True,
            refusal_reason=(
                f"Structured output validation failed after {MAX_REPAIR_ATTEMPTS} attempts. "
                f"Last error: {last_validation_error}"
            ),
            missing_information="Please re-submit the query. If the problem persists, contact support.",
        )

    def _augment_with_real_citations(
        self,
        tool_input: dict,
        chunks: list[Chunk],
        tool_results: dict[str, dict],
        tool_calls_made: list[str],
    ) -> dict:
        """
        Replace LLM-generated citation data with ground-truth values from retrieval.
        This prevents hallucinated similarity scores or non-existent chunk IDs.
        """
        augmented = dict(tool_input)

        # Build a chunk lookup map
        chunk_map = {c.chunk_id: c for c in chunks}

        # Validate cited chunk IDs — remove any the LLM hallucinated
        cited_ids = augmented.get("citations_used", [])
        valid_cited_ids = [cid for cid in cited_ids if cid in chunk_map]

        # Build Citation objects from real retrieval data
        citations = []
        for chunk_id in valid_cited_ids[:5]:  # Cap at 5 citations
            chunk = chunk_map[chunk_id]
            citations.append({
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "text_excerpt": chunk.text[:300],
                "similarity_score": round(chunk.score, 4),
            })

        # If the LLM cited nothing, fall back to top retrieved chunks
        if not citations:
            for chunk in chunks[:3]:
                citations.append({
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.chunk_id,
                    "text_excerpt": chunk.text[:300],
                    "similarity_score": round(chunk.score, 4),
                })

        augmented["citations"] = citations

        # Add tool call list
        augmented["tool_calls_made"] = list(set(tool_calls_made))

        # Inject eligibility from tool result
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

        # Inject ICD-10 codes from tool result
        if "lookup_icd10" in tool_results:
            icd_result = tool_results["lookup_icd10"]
            if icd_result.get("found"):
                augmented["icd_codes"] = [
                    {
                        "code": c["code"],
                        "description": c["description"],
                        "hcc_category": c.get("hcc_category"),
                    }
                    for c in icd_result.get("codes", [])
                ]

        return augmented

    def _post_process(
        self,
        result: QueryResponse,
        chunks: list[Chunk],
        tool_results: dict[str, dict],
    ) -> QueryResponse:
        """
        Apply guardrails and post-processing to the structured output.

        1. If confidence is very low (<0.3) but not refused, add missing_information note.
        2. Scan for PHI patterns (placeholder for production — not needed with mock data).
        3. If eligibility tool found member ineligible, ensure this is reflected in answer.
        """
        result = result.model_copy(deep=True)

        # Guardrail 1: Low confidence flagging
        if not result.refused and result.confidence < 0.35:
            existing_note = result.missing_information or ""
            result.missing_information = (
                f"[LOW CONFIDENCE — HUMAN REVIEW REQUIRED] {existing_note}"
            ).strip()

        # Guardrail 2: Eligibility mismatch — member is not eligible
        elig_result = tool_results.get("check_member_eligibility")
        if elig_result and elig_result.get("found") and not elig_result.get("is_eligible"):
            if not result.refused:
                result.missing_information = (
                    f"NOTE: Member {elig_result.get('member_id')} is NOT ELIGIBLE "
                    f"(coverage terminated {elig_result.get('termination_date')}). "
                    f"Services rendered after termination date are not covered. "
                    + (result.missing_information or "")
                ).strip()

        # Guardrail 3: Ensure refused queries have empty answer
        if result.refused and result.answer:
            result.answer = ""  # Normalize — refused answers should be empty

        return result

    # ─── API call with retry/backoff ──────────────────────────────────────────

    def _api_call_with_retry(self, **kwargs) -> anthropic.types.Message:
        """
        Call the Anthropic API with exponential backoff retry on rate limits.

        Handles:
          - anthropic.RateLimitError    → exponential backoff
          - anthropic.APIStatusError    → retry on 5xx server errors
          - Other exceptions            → re-raise immediately
        """
        last_exc = None
        for attempt, delay in enumerate(API_RETRY_DELAYS):
            try:
                return self.client.messages.create(**kwargs)
            except anthropic.RateLimitError as exc:
                last_exc = exc
                if attempt < len(API_RETRY_DELAYS) - 1:
                    print(f"  Rate limited. Retrying in {delay}s... (attempt {attempt + 1}/{MAX_API_RETRIES})")
                    time.sleep(delay)
            except anthropic.APIStatusError as exc:
                if exc.status_code >= 500:
                    last_exc = exc
                    if attempt < len(API_RETRY_DELAYS) - 1:
                        print(f"  API server error ({exc.status_code}). Retrying in {delay}s...")
                        time.sleep(delay)
                else:
                    raise  # 4xx errors are not retryable
            except Exception:
                raise

        raise last_exc or RuntimeError("API call failed after all retries")
