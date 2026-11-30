"""
Document chunking module for the RAAPID RAG service.

CHUNKING STRATEGY:
  - Target chunk size: ~300 words (~400 tokens) with 50-word overlap.
  - Paragraph-first splitting: respect paragraph boundaries (double newlines).
  - Sentence-aware fallback: if a paragraph exceeds the target, split at sentence
    boundaries using a simple regex; avoids mid-sentence cuts.
  - Overlap: carry the last sentence of a chunk into the next chunk to preserve
    cross-boundary context (e.g., a diagnosis mentioned at the end of one paragraph
    and elaborated in the next).
  - Minimum chunk size: 40 words; small paragraphs are merged with the next chunk
    to avoid overly fragmented retrieval results.

WHY THESE SIZES:
  - 300 words ≈ 400 tokens: fits comfortably in Claude's context alongside 5 chunks
    (~2,000 tokens context), leaving plenty of budget for the LLM's reasoning.
  - 50-word overlap: enough to capture diagnostic conclusions that often appear at
    the end of a paragraph and are referenced in the next.

PLAN FOR LARGE DOCUMENTS (>100K tokens):
  For documents exceeding the context window (which Claude 3 handles up to 200K tokens,
  but cost and latency scale with length):
  1. Hierarchical chunking: produce document-level summaries first (via LLM), then
     section-level summaries, then paragraph-level chunks.
  2. Retrieval is done at the paragraph level (fine-grained).
  3. For generation, expand retrieved paragraphs to their parent section to give the
     LLM sufficient context.
  4. For corpus-wide summarization tasks, use a MapReduce pattern:
     map (summarize each chunk) → reduce (combine summaries) with intermediate caching.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .corpus import Document


@dataclass
class Chunk:
    """A single retrievable text chunk from a document."""
    chunk_id: str           # e.g., "CHART-001-C3"
    doc_id: str             # e.g., "CHART-001"
    doc_title: str
    doc_type: str
    text: str
    start_word: int         # Approximate word offset in original document
    end_word: int
    metadata: dict = field(default_factory=dict)
    score: float = 0.0      # Filled in during retrieval


# ─── Sentence splitter (no NLTK dependency) ──────────────────────────────────

_SENTENCE_END = re.compile(r'(?<=[.!?])\s+')


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences using punctuation boundaries."""
    sentences = _SENTENCE_END.split(text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _word_count(text: str) -> int:
    return len(text.split())


# ─── Main chunking function ───────────────────────────────────────────────────

def chunk_document(
    doc: "Document",
    target_words: int = 300,
    overlap_words: int = 50,
    min_words: int = 40,
) -> list[Chunk]:
    """
    Split a Document into overlapping chunks.

    Args:
        doc:          Document to chunk.
        target_words: Target chunk size in words.
        overlap_words: Number of words from the previous chunk to prepend
                       to the next (creates semantic overlap).
        min_words:    Minimum chunk size; tiny chunks are merged upward.

    Returns:
        List of Chunk objects, in document order.
    """
    # Step 1: split on paragraph boundaries
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', doc.content) if p.strip()]

    # Step 2: group paragraphs into target-sized chunks
    raw_chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    for para in paragraphs:
        para_words = _word_count(para)

        # If a single paragraph is larger than target, split it by sentences
        if para_words > target_words:
            sentences = _split_sentences(para)
            for sent in sentences:
                sent_words = _word_count(sent)
                if current_words + sent_words > target_words and current_parts:
                    raw_chunks.append(" ".join(current_parts))
                    # Carry overlap: last N words of previous chunk
                    overlap_text = " ".join(current_parts[-3:])  # ~last 3 sentences
                    current_parts = [overlap_text, sent] if overlap_text else [sent]
                    current_words = _word_count(" ".join(current_parts))
                else:
                    current_parts.append(sent)
                    current_words += sent_words
        else:
            # Normal paragraph fits or extends current chunk
            if current_words + para_words > target_words and current_parts:
                raw_chunks.append(" ".join(current_parts))
                # Carry overlap: last paragraph as context seed
                overlap_text = current_parts[-1] if current_parts else ""
                overlap_wc = _word_count(overlap_text)
                if overlap_wc > overlap_words:
                    # Trim overlap to target word count
                    words = overlap_text.split()
                    overlap_text = " ".join(words[-overlap_words:])
                current_parts = [overlap_text, para] if overlap_text else [para]
                current_words = _word_count(" ".join(current_parts))
            else:
                current_parts.append(para)
                current_words += para_words

    # Flush the last group
    if current_parts:
        raw_chunks.append(" ".join(current_parts))

    # Step 3: merge tiny chunks into the previous one
    merged: list[str] = []
    for chunk_text in raw_chunks:
        if _word_count(chunk_text) < min_words and merged:
            merged[-1] = merged[-1] + " " + chunk_text
        else:
            merged.append(chunk_text)

    # Step 4: build Chunk objects with IDs and word offsets
    chunks: list[Chunk] = []
    word_cursor = 0
    for idx, text in enumerate(merged, start=1):
        wc = _word_count(text)
        chunks.append(
            Chunk(
                chunk_id=f"{doc.doc_id}-C{idx}",
                doc_id=doc.doc_id,
                doc_title=doc.title,
                doc_type=doc.doc_type,
                text=text,
                start_word=word_cursor,
                end_word=word_cursor + wc,
                metadata=doc.metadata.copy(),
            )
        )
        word_cursor += wc

    return chunks


def chunk_all_documents(documents: dict) -> list[Chunk]:
    """Chunk all documents in the corpus and return a flat list."""
    all_chunks: list[Chunk] = []
    for doc in documents.values():
        doc_chunks = chunk_document(doc)
        all_chunks.extend(doc_chunks)
    return all_chunks
