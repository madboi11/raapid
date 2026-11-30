"""
Mock tool implementations for the RAAPID RAG service.

These are MOCK tools — they return deterministic synthetic data.
In production, these would call:
  - A real ICD-10-CM API or internal code reference database
  - The plan's eligibility/enrollment system (EDI 270/271 or REST)
  - A clinical calculator service

Tool implementations are separated from their Claude tool definitions
so that the RAG service can:
  1. Register the schemas with Claude (for tool calling)
  2. Route Claude's tool_use blocks to the Python implementations
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import time


# ─── Mock ICD-10 Database ────────────────────────────────────────────────────

@dataclass
class ICD10Entry:
    code: str
    description: str
    hcc_category: Optional[str] = None
    raf_weight: Optional[float] = None


# Key HCC-relevant codes in the CMS-HCC v28 model
_ICD10_DATABASE: dict[str, ICD10Entry] = {
    # Diabetes family
    "E11.9":   ICD10Entry("E11.9",   "Type 2 diabetes mellitus without complications",          "HCC 19", 0.118),
    "E11.65":  ICD10Entry("E11.65",  "Type 2 diabetes mellitus with hyperglycemia",             "HCC 18", 0.302),
    "E11.21":  ICD10Entry("E11.21",  "Type 2 diabetes mellitus with diabetic nephropathy",      "HCC 18", 0.302),
    "E11.40":  ICD10Entry("E11.40",  "Type 2 diabetes mellitus with diabetic neuropathy, unspecified", "HCC 18", 0.302),
    "E11.51":  ICD10Entry("E11.51",  "Type 2 diabetes mellitus with diabetic peripheral angiopathy without gangrene", "HCC 18", 0.302),
    "E10.9":   ICD10Entry("E10.9",   "Type 1 diabetes mellitus without complications",          "HCC 19", 0.118),
    "E10.65":  ICD10Entry("E10.65",  "Type 1 diabetes mellitus with hyperglycemia",             "HCC 18", 0.302),

    # Heart failure
    "I50.20":  ICD10Entry("I50.20",  "Unspecified systolic (congestive) heart failure",         "HCC 85", 0.331),
    "I50.21":  ICD10Entry("I50.21",  "Acute systolic (congestive) heart failure",               "HCC 85", 0.331),
    "I50.22":  ICD10Entry("I50.22",  "Chronic systolic (congestive) heart failure",             "HCC 85", 0.331),
    "I50.9":   ICD10Entry("I50.9",   "Heart failure, unspecified",                              "HCC 85", 0.331),

    # Atrial fibrillation / arrhythmias
    "I48.0":   ICD10Entry("I48.0",   "Paroxysmal atrial fibrillation",                         "HCC 96", 0.179),
    "I48.11":  ICD10Entry("I48.11",  "Longstanding persistent atrial fibrillation",             "HCC 96", 0.179),
    "I48.19":  ICD10Entry("I48.19",  "Other persistent atrial fibrillation",                    "HCC 96", 0.179),
    "I48.91":  ICD10Entry("I48.91",  "Unspecified atrial fibrillation",                         "HCC 96", 0.179),

    # COPD / Respiratory
    "J44.0":   ICD10Entry("J44.0",   "COPD with acute lower respiratory infection",             "HCC 111", 0.335),
    "J44.1":   ICD10Entry("J44.1",   "COPD with (acute) exacerbation",                         "HCC 111", 0.335),
    "J44.9":   ICD10Entry("J44.9",   "COPD, unspecified",                                      "HCC 111", 0.335),
    "J96.10":  ICD10Entry("J96.10",  "Chronic respiratory failure, unspecified whether with hypoxia or hypercapnia", "HCC 84", 0.389),
    "J96.11":  ICD10Entry("J96.11",  "Chronic respiratory failure with hypoxia",               "HCC 84", 0.389),
    "J96.12":  ICD10Entry("J96.12",  "Chronic respiratory failure with hypercapnia",            "HCC 84", 0.389),

    # Chronic kidney disease
    "N18.1":   ICD10Entry("N18.1",   "Chronic kidney disease, stage 1",                        None, None),
    "N18.2":   ICD10Entry("N18.2",   "Chronic kidney disease, stage 2 (mild)",                 None, None),
    "N18.31":  ICD10Entry("N18.31",  "Chronic kidney disease, stage 3a",                       "HCC 137", 0.289),
    "N18.32":  ICD10Entry("N18.32",  "Chronic kidney disease, stage 3b",                       "HCC 137", 0.289),
    "N18.4":   ICD10Entry("N18.4",   "Chronic kidney disease, stage 4 (severe)",               "HCC 137", 0.289),
    "N18.5":   ICD10Entry("N18.5",   "Chronic kidney disease, stage 5",                        "HCC 137", 0.289),
    "N18.6":   ICD10Entry("N18.6",   "End-stage renal disease",                                "HCC 136", 0.432),

    # Mental health
    "F33.0":   ICD10Entry("F33.0",   "Major depressive disorder, recurrent, mild",             "HCC 59", 0.309),
    "F33.1":   ICD10Entry("F33.1",   "Major depressive disorder, recurrent, moderate",         "HCC 59", 0.309),
    "F33.2":   ICD10Entry("F33.2",   "Major depressive disorder, recurrent severe without psychotic features", "HCC 59", 0.309),
    "F41.1":   ICD10Entry("F41.1",   "Generalized anxiety disorder",                           None, None),
    "G47.00":  ICD10Entry("G47.00",  "Insomnia, unspecified",                                  None, None),

    # Hypertension
    "I10":     ICD10Entry("I10",     "Essential (primary) hypertension",                       "HCC 136", 0.289),
    "I12.9":   ICD10Entry("I12.9",   "Hypertensive chronic kidney disease with stage 1-4 CKD", "HCC 137", 0.289),
    "I13.10":  ICD10Entry("I13.10",  "Hypertensive heart and CKD without heart failure, stage 1-4", "HCC 137", 0.289),

    # Anemia
    "D63.1":   ICD10Entry("D63.1",   "Anemia in chronic kidney disease",                      "HCC 46", 0.179),
    "D64.9":   ICD10Entry("D64.9",   "Anemia, unspecified",                                   None, None),
}

# Keyword → code mapping for natural language lookup
_CONDITION_TO_CODE: dict[str, list[str]] = {
    "type 2 diabetes": ["E11.9", "E11.65"],
    "type 2 diabetes nephropathy": ["E11.21", "E11.65"],
    "diabetic nephropathy": ["E11.21", "E11.65"],
    "type 1 diabetes": ["E10.9"],
    "heart failure": ["I50.20", "I50.22"],
    "congestive heart failure": ["I50.20", "I50.22"],
    "hfref": ["I50.22"],
    "atrial fibrillation": ["I48.0", "I48.11", "I48.91"],
    "a-fib": ["I48.91"],
    "copd": ["J44.9", "J44.1"],
    "copd exacerbation": ["J44.1"],
    "respiratory failure": ["J96.10", "J96.11"],
    "respiratory failure hypoxia": ["J96.11"],
    "chronic kidney disease": ["N18.31", "N18.32"],
    "ckd stage 3": ["N18.31", "N18.32"],
    "ckd stage 4": ["N18.4"],
    "ckd stage 5": ["N18.5"],
    "end stage renal disease": ["N18.6"],
    "esrd": ["N18.6"],
    "major depression": ["F33.1"],
    "major depressive disorder": ["F33.1"],
    "mdd": ["F33.1"],
    "anxiety": ["F41.1"],
    "generalized anxiety disorder": ["F41.1"],
    "hypertension": ["I10"],
    "high blood pressure": ["I10"],
    "anemia ckd": ["D63.1"],
}


def lookup_icd10(condition: str, specificity: str = "specific") -> dict:
    """
    Mock ICD-10-CM code lookup.

    Args:
        condition: Natural language description of the condition.
        specificity: "specific" returns the most specific code available;
                     "general" returns the unspecified (NOS) code.

    Returns:
        dict with keys: codes (list), found (bool), message (str)

    Raises:
        ValueError: If condition is empty.

    MOCK BEHAVIOR: Simulates a 20ms API call. In production this would
    call an ICD-10-CM API or query an internal code reference table.
    """
    if not condition or not condition.strip():
        raise ValueError("condition must not be empty")

    time.sleep(0.02)  # Simulate network latency

    condition_lower = condition.lower().strip()
    matched_codes = []

    # Try direct keyword match
    for keyword, codes in _CONDITION_TO_CODE.items():
        if keyword in condition_lower or condition_lower in keyword:
            if specificity == "specific":
                matched_codes = codes
            else:
                matched_codes = [codes[-1]]  # Last code is typically most general
            break

    # Try direct code lookup (if user passes a code directly)
    if not matched_codes and condition_lower.upper() in _ICD10_DATABASE:
        matched_codes = [condition_lower.upper()]

    if matched_codes:
        result_entries = []
        for code in matched_codes:
            entry = _ICD10_DATABASE.get(code)
            if entry:
                result_entries.append({
                    "code": entry.code,
                    "description": entry.description,
                    "hcc_category": entry.hcc_category,
                    "raf_weight": entry.raf_weight,
                })

        return {
            "found": True,
            "query": condition,
            "codes": result_entries,
            "message": f"Found {len(result_entries)} code(s) for '{condition}'",
        }
    else:
        return {
            "found": False,
            "query": condition,
            "codes": [],
            "message": f"No ICD-10-CM codes found for '{condition}'. "
                       f"Consider querying a more specific term.",
        }


# ─── Mock Member Eligibility Database ────────────────────────────────────────

_MEMBER_DATABASE: dict[str, dict] = {
    "MBR-001": {
        "name": "John Smith",
        "dob": "1958-04-22",
        "plan_id": "MA-001",
        "plan_type": "Medicare Advantage HMO",
        "is_eligible": True,
        "effective_date": "2023-01-01",
        "termination_date": None,
        "pcp": "Dr. Sarah Chen",
        "last_awv_date": "2023-05-10",
        "benefits": ["office_visits", "specialist_referral", "annual_wellness_visit",
                     "lab_services", "pharmacy", "home_health"],
    },
    "MBR-002": {
        "name": "Maria Garcia",
        "dob": "1952-07-14",
        "plan_id": "MA-002",
        "plan_type": "Medicare Advantage PPO",
        "is_eligible": True,
        "effective_date": "2022-01-01",
        "termination_date": None,
        "pcp": "Dr. James Patel",
        "last_awv_date": "2024-01-15",
        "benefits": ["office_visits", "specialist_referral", "annual_wellness_visit",
                     "lab_services", "pharmacy", "cardiac_rehab"],
    },
    "MBR-003": {
        "name": "Robert Johnson",
        "dob": "1949-11-03",
        "plan_id": "MA-001",
        "plan_type": "Medicare Advantage HMO",
        "is_eligible": True,
        "effective_date": "2021-01-01",
        "termination_date": None,
        "pcp": "Dr. Elena Morse",
        "last_awv_date": "2023-10-05",
        "benefits": ["office_visits", "specialist_referral", "annual_wellness_visit",
                     "lab_services", "pharmacy", "home_oxygen"],
    },
    "MBR-004": {
        "name": "Susan Lee",
        "dob": "1961-02-28",
        "plan_id": "MA-004",
        "plan_type": "Medicare Advantage HMO",
        "is_eligible": False,
        "effective_date": "2020-01-01",
        "termination_date": "2023-12-31",   # TERMINATED
        "pcp": "Dr. Anthony Rivera",
        "last_awv_date": "2023-04-20",
        "benefits": [],  # No active benefits after termination
        "termination_reason": "Plan year end; member did not re-enroll",
    },
    "MBR-005": {
        "name": "David Brown",
        "dob": "1970-09-15",
        "plan_id": "MA-003",
        "plan_type": "Medicare Advantage HMO",
        "is_eligible": True,
        "effective_date": "2023-01-01",
        "termination_date": None,
        "pcp": "Dr. Lisa Nguyen",
        "last_awv_date": "2023-08-22",
        "benefits": ["office_visits", "specialist_referral", "annual_wellness_visit",
                     "lab_services", "pharmacy", "behavioral_health"],
    },
}


def check_member_eligibility(member_id: str, service_type: str = "general") -> dict:
    """
    Mock member eligibility check.

    Args:
        member_id:    Member identifier (e.g., "MBR-001").
        service_type: Type of service to verify eligibility for
                      (e.g., "annual_wellness_visit", "specialist_referral").

    Returns:
        dict with eligibility details.

    MOCK BEHAVIOR: Simulates a 30ms API call.
    In production this would call the plan's eligibility API (EDI 270/271 or REST).
    """
    if not member_id or not member_id.strip():
        raise ValueError("member_id must not be empty")

    time.sleep(0.03)  # Simulate network latency

    member = _MEMBER_DATABASE.get(member_id.strip().upper())

    if not member:
        return {
            "found": False,
            "member_id": member_id,
            "is_eligible": False,
            "message": f"Member '{member_id}' not found in eligibility system. "
                       f"Verify member ID and try again.",
        }

    service_covered = (
        member["is_eligible"] and
        (service_type == "general" or service_type in member.get("benefits", []))
    )

    result = {
        "found": True,
        "member_id": member_id,
        "member_name": member["name"],
        "plan_id": member["plan_id"],
        "plan_type": member["plan_type"],
        "is_eligible": member["is_eligible"],
        "effective_date": member["effective_date"],
        "termination_date": member.get("termination_date"),
        "service_type_requested": service_type,
        "service_covered": service_covered,
        "message": "",
    }

    if member["is_eligible"]:
        if service_covered:
            result["message"] = (
                f"Member {member_id} ({member['name']}) is ELIGIBLE. "
                f"Service '{service_type}' is covered under {member['plan_type']}."
            )
        else:
            result["message"] = (
                f"Member {member_id} ({member['name']}) is eligible but "
                f"service '{service_type}' is NOT covered under their current plan."
            )
    else:
        result["message"] = (
            f"Member {member_id} ({member['name']}) is NOT ELIGIBLE. "
            f"Coverage terminated: {member.get('termination_date', 'unknown date')}. "
            f"Reason: {member.get('termination_reason', 'plan disenrollment')}."
        )

    return result


# ─── Claude Tool Definitions ─────────────────────────────────────────────────

TOOL_DEFINITIONS = [
    {
        "name": "lookup_icd10",
        "description": (
            "Look up ICD-10-CM codes for a given medical condition or diagnosis. "
            "Returns the most relevant codes with descriptions and HCC risk category mapping. "
            "Use this when ICD-10 codes are relevant to answering the query and are not "
            "explicitly stated in the retrieved context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "condition": {
                    "type": "string",
                    "description": (
                        "Medical condition or diagnosis to look up "
                        "(e.g., 'type 2 diabetes with diabetic nephropathy', 'COPD exacerbation')"
                    )
                },
                "specificity": {
                    "type": "string",
                    "enum": ["specific", "general"],
                    "description": (
                        "'specific' returns the most specific code available (default). "
                        "'general' returns the unspecified (NOS) code."
                    )
                }
            },
            "required": ["condition"]
        }
    },
    {
        "name": "check_member_eligibility",
        "description": (
            "Check a member's eligibility and benefit coverage. "
            "Returns current enrollment status, plan details, and whether a specific "
            "service is covered. Use when the query involves member benefits, eligibility, "
            "or prior authorization for a specific service."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "member_id": {
                    "type": "string",
                    "description": "Member identifier (e.g., 'MBR-001')"
                },
                "service_type": {
                    "type": "string",
                    "description": (
                        "Type of service to verify coverage for. "
                        "Examples: 'annual_wellness_visit', 'specialist_referral', "
                        "'behavioral_health', 'home_oxygen', 'general'"
                    )
                }
            },
            "required": ["member_id"]
        }
    },
]


def execute_tool(name: str, inputs: dict) -> dict:
    """
    Route a tool call by name to its Python implementation.

    Returns the tool result as a dict, or an error dict on failure.
    Error handling here prevents a single tool failure from crashing
    the entire query pipeline.
    """
    try:
        if name == "lookup_icd10":
            return lookup_icd10(**inputs)
        elif name == "check_member_eligibility":
            return check_member_eligibility(**inputs)
        else:
            return {
                "error": True,
                "message": f"Unknown tool '{name}'. Available tools: lookup_icd10, check_member_eligibility."
            }
    except Exception as exc:
        # Tool execution failed — return error without crashing the pipeline
        return {
            "error": True,
            "tool_name": name,
            "message": f"Tool execution failed: {type(exc).__name__}: {exc}. "
                       f"Proceeding without tool result.",
        }
