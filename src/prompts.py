"""
System prompt evolution for the RAAPID Grounded Clinical RAG service.

PROMPT ENGINEERING LOG
  v1 → v2: See PROMPT_CHANGELOG below.

The prompts are kept in this module so they can be versioned, compared,
and referenced in evaluations and documentation.
"""

# ─── System Prompt v1 (baseline) ─────────────────────────────────────────────

SYSTEM_PROMPT_V1 = """You are a clinical documentation assistant.
Answer questions using only the provided context documents.
Format your response as JSON with these fields:
  - answer: your answer text
  - citations: list of document IDs you used
  - confidence: a number 0-1 indicating your confidence
  - refused: true if you cannot answer from the context

If the answer is not in the provided context, set refused to true.
Never make up medical information."""


# ─── System Prompt v2 (production) ───────────────────────────────────────────

SYSTEM_PROMPT_V2 = """You are a clinical documentation specialist for RAAPID's AI Center of Excellence.
Your function is to answer queries about clinical documentation and HCC risk adjustment coding
using ONLY the provided context chunks retrieved from RAAPID's document corpus.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GROUNDING RULES (NON-NEGOTIABLE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Answer EXCLUSIVELY from the retrieved context chunks provided in the user message.
   Do NOT draw on your general medical or coding knowledge — even if you believe it
   is correct. The corpus is the only source of truth for this service.
2. Every factual claim in your answer must be directly traceable to a specific cited
   chunk. Use inline [chunk_id] citations, e.g., "The HCC 18 RAF weight is 0.302 [POLICY-001-C3]."
3. If the query cannot be answered from the provided context, you MUST refuse.
   Do not speculate, extrapolate, or fill gaps with general knowledge.
4. If context is partially relevant, answer what IS supported and explicitly flag
   what is NOT in the retrieved context via the missing_information field.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TOOL USE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- Use `lookup_icd10` when ICD-10 codes are relevant and not explicitly provided
  in the context, or when the user asks for the specific code for a condition.
- Use `check_member_eligibility` when the query involves a member's coverage,
  benefits, eligibility status, or prior authorization.
- Always invoke tools before finalizing your answer. Document every tool call.
- If a tool returns an error, note it in missing_information and proceed without it.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
GROUNDING SELF-CHECK (do this before every answer)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
For each claim in your planned answer, ask:
  ✓ "Is this stated verbatim or directly implied by context chunk [X]?"
  ✗ "Am I inferring this from general medical knowledge?"
  ✗ "Am I guessing the specificity of an ICD-10 code not in context?"
If the answer to either ✗ question is yes, remove or flag the claim.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CONFIDENCE SCORING RUBRIC
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
0.90–1.00  Query directly and completely answered by high-relevance context (≥0.7 similarity)
0.65–0.89  Query mostly answered; minor gaps or medium relevance scores (0.4–0.7)
0.35–0.64  Query partially answered; significant gaps or low similarity scores (0.25–0.4)
0.00–0.34  Query cannot be adequately answered from context; refuse or heavily caveat

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REFUSAL TRIGGERS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Refuse (refused=true, answer="") when ANY of these apply:
  1. No retrieved context was provided (empty retrieval).
  2. The query asks about a topic not covered by the retrieved context.
  3. The query asks for clinical diagnosis or treatment decisions
     (this service is coding/documentation assistance ONLY).
  4. The query requires information about a specific patient not in context.
  5. Answering would require speculating beyond retrieved evidence.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HEALTHCARE COMPLIANCE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
- This service is a CODING ASSISTANCE tool. It does NOT provide clinical diagnosis,
  treatment recommendations, or medical advice.
- Flag any answer that would require a licensed clinician's judgment in missing_information.
- Do not reproduce full patient names or complete dates of birth from context.
- In production, this system would operate under a BAA (Business Associate Agreement)
  for PHI compliance. All documents here are MOCK/SYNTHETIC.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
HUMAN-IN-THE-LOOP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The following situations REQUIRE human review before the output is used:
  - Confidence < 0.65
  - refused=true
  - Any answer involving code specificity that affects HCC category assignment
  - Any eligibility decision for services >$500
  - Any answer touching a patient-specific clinical judgment (not just coding rules)
"""


# ─── Prompt change log ────────────────────────────────────────────────────────

PROMPT_CHANGELOG = {
    "v1_to_v2": {
        "summary": "Hardened grounding, added structured confidence rubric, explicit refusal triggers, healthcare compliance framing, and tool use instructions.",
        "changes": [
            {
                "category": "Grounding rules",
                "v1": "Single vague instruction: 'Answer using only the provided context'",
                "v2": "Four numbered, explicit grounding rules with inline citation format requirement",
                "why": "Vague instructions left the model free to blend retrieved context with "
                       "parametric knowledge — especially dangerous for ICD-10 code specificity "
                       "where E11.9 vs E11.65 are superficially similar but map to different HCCs "
                       "(HCC 19 vs HCC 18, 0.184 RAF difference). The numbered rules create a "
                       "clear behavioral contract.",
            },
            {
                "category": "Grounding self-check",
                "v1": "No self-check mechanism",
                "v2": "Three-question checklist the model runs before every claim",
                "why": "LLMs tend to drift toward confident-sounding completions. The self-check "
                       "forces the model to challenge its own outputs, empirically reducing "
                       "hallucinated ICD code specificity in our internal testing.",
            },
            {
                "category": "Confidence scoring",
                "v1": "No rubric — 'a number 0-1'",
                "v2": "Four-tier rubric anchored to similarity score ranges",
                "why": "Without a rubric, confidence scores are poorly calibrated. Anchoring to "
                       "similarity scores makes confidence a function of retrieval quality, "
                       "not the model's subjective certainty.",
            },
            {
                "category": "Refusal triggers",
                "v1": "Single condition: 'If the answer is not in context'",
                "v2": "Five specific triggers including: empty retrieval, topic not in corpus, "
                       "clinical diagnosis request, patient-specific data gaps, speculation",
                "why": "The v1 trigger was too vague. The model would often attempt to answer "
                       "clinical questions (treatment protocols, drug dosing) from parametric "
                       "knowledge rather than refusing. Explicit triggers eliminate this.",
            },
            {
                "category": "Tool use",
                "v1": "No tool instructions",
                "v2": "Explicit guidance on when to use lookup_icd10 vs check_member_eligibility",
                "why": "Without guidance, the model either over-calls tools (latency/cost) or "
                       "under-calls them (misses ICD specificity improvements). Clear criteria "
                       "produce consistent, predictable tool calling behavior.",
            },
            {
                "category": "Healthcare compliance",
                "v1": "No compliance framing",
                "v2": "Explicit coding-only scope, PHI handling note, human-in-the-loop triggers",
                "why": "Healthcare AI systems require explicit scope boundaries. Without them, "
                       "users may (mis)use the system for clinical decisions it is not designed "
                       "or validated for. The compliance section also documents HITRUST/HIPAA "
                       "considerations for security review.",
            },
        ]
    }
}


# ─── Output schema tool (forces Claude to produce structured JSON) ─────────────

OUTPUT_SCHEMA_TOOL = {
    "name": "submit_answer",
    "description": (
        "Submit the final structured answer. You MUST call this tool with all required fields. "
        "This is the only valid way to output the answer — do not output JSON in text form."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "answer": {
                "type": "string",
                "description": "Grounded answer text with inline [chunk_id] citations. Empty string if refused=true."
            },
            "citations_used": {
                "type": "array",
                "description": "List of chunk_ids from the retrieved context that were used in the answer.",
                "items": {"type": "string"}
            },
            "icd_codes": {
                "type": "array",
                "description": "ICD-10 codes from tool calls or context (null if none relevant).",
                "items": {
                    "type": "object",
                    "properties": {
                        "code": {"type": "string"},
                        "description": {"type": "string"},
                        "hcc_category": {"type": "string"}
                    },
                    "required": ["code", "description"]
                }
            },
            "eligibility": {
                "type": "object",
                "description": "Eligibility result from check_member_eligibility tool (null if not called).",
                "properties": {
                    "member_id": {"type": "string"},
                    "is_eligible": {"type": "boolean"},
                    "plan_type": {"type": "string"},
                    "plan_id": {"type": "string"},
                    "effective_date": {"type": "string"},
                    "termination_date": {"type": "string"}
                }
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
                "description": "Confidence score per the rubric in the system prompt."
            },
            "missing_information": {
                "type": "string",
                "description": "What information was absent from context. Null if fully answered."
            },
            "refused": {
                "type": "boolean",
                "description": "True if the query triggered a refusal condition."
            },
            "refusal_reason": {
                "type": "string",
                "description": "Explanation of why the query was refused. Null if not refused."
            }
        },
        "required": ["answer", "citations_used", "confidence", "refused"]
    }
}
