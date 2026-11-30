"""
Mock clinical and policy document corpus for the RAAPID RAG service.

All data is SYNTHETIC / MOCK - no real PHI is used.
Documents cover HCC (Hierarchical Condition Categories) risk adjustment,
which is RAAPID's core domain.

Document types:
  CHART-xxx  : Patient encounter / clinical notes (synthetic patients)
  POLICY-xxx : Payer / plan policy documents
  GUIDE-xxx  : ICD-10-CM and risk adjustment coding guidelines
"""
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Document:
    doc_id: str
    title: str
    doc_type: str           # "chart_note" | "policy" | "guideline"
    content: str
    metadata: dict = field(default_factory=dict)


DOCUMENTS: dict[str, Document] = {

    # ─── CHART NOTES ────────────────────────────────────────────────────────

    "CHART-001": Document(
        doc_id="CHART-001",
        title="Encounter Note - John Smith - Type 2 Diabetes with Nephropathy",
        doc_type="chart_note",
        content="""PATIENT ENCOUNTER NOTE
Date: 2024-03-15
Patient: John Smith | DOB: 1958-04-22 | Member ID: MBR-001
Provider: Dr. Sarah Chen, MD | Specialty: Internal Medicine
Facility: Riverside Medical Group

CHIEF COMPLAINT: Follow-up for Type 2 Diabetes Mellitus with complications.

HISTORY OF PRESENT ILLNESS:
Mr. Smith is a 65-year-old male with a 12-year history of Type 2 Diabetes Mellitus
presenting for routine follow-up. Patient reports compliance with metformin 1000 mg
BID and insulin glargine 20 units nightly. Home glucose readings range 140-180 mg/dL
fasting. No hypoglycemic episodes reported this quarter.

RECENT LABORATORY RESULTS (03/10/2024):
- HbA1c: 8.2% (elevated; goal <7.0%)
- eGFR: 52 mL/min/1.73 m² (consistent with CKD Stage 3a)
- Urine albumin-to-creatinine ratio (UACR): 85 mg/g (microalbuminuria)
- Serum creatinine: 1.4 mg/dL
- Blood pressure: 148/92 mmHg (above goal of <130/80)

ASSESSMENT AND PLAN:
1. Type 2 Diabetes Mellitus with diabetic nephropathy (ICD-10: E11.65)
   - Suboptimal glycemic control; A1c 8.2% above target.
   - Evidence of nephropathy: eGFR 52, microalbuminuria 85 mg/g.
   - Increase insulin glargine to 24 units nightly.
   - Add ACE inhibitor (lisinopril 10 mg) for renoprotection.

2. Chronic Kidney Disease, Stage 3a (ICD-10: N18.31)
   - Secondary to diabetic nephropathy.
   - Nephrology referral placed for ongoing CKD management.
   - Renal diet counseling ordered; restrict potassium and phosphorus.

3. Hypertension (ICD-10: I10)
   - Poorly controlled; target <130/80 for DM+CKD per ADA guidelines.
   - Lisinopril 10 mg daily initiated today.

HCC CODING CONSIDERATIONS:
- E11.65 maps to HCC 18 (Diabetes with Chronic Complications) in CMS-HCC v28.
- N18.31 maps to HCC 137 (Chronic Kidney Disease, Stage 3).
- I10 maps to HCC 136 (Hypertension).
- All three conditions must be documented and coded at every qualifying encounter
  annually to satisfy risk adjustment capture requirements.
- Failure to code diabetic nephropathy separately from diabetes alone results in
  undercapture of HCC 18, which carries a RAF score impact of 0.302.

FOLLOW-UP: 3 months with repeat labs (BMP, CBC, A1c, urine microalbumin).
""",
        metadata={"member_id": "MBR-001", "provider": "Dr. Sarah Chen", "encounter_date": "2024-03-15"}
    ),

    "CHART-002": Document(
        doc_id="CHART-002",
        title="Encounter Note - Maria Garcia - Congestive Heart Failure + Atrial Fibrillation",
        doc_type="chart_note",
        content="""PATIENT ENCOUNTER NOTE
Date: 2024-04-02
Patient: Maria Garcia | DOB: 1952-07-14 | Member ID: MBR-002
Provider: Dr. James Patel, MD | Specialty: Cardiology
Facility: Cardiology Associates of Metro Health

CHIEF COMPLAINT: Management of congestive heart failure and atrial fibrillation.

HISTORY OF PRESENT ILLNESS:
Ms. Garcia is a 71-year-old female with a known history of congestive heart failure
with reduced ejection fraction (HFrEF, EF 35%) and persistent atrial fibrillation.
She presents for a 3-month cardiology follow-up. Patient reports mild dyspnea on
exertion (NYHA Class II) but no orthopnea or paroxysmal nocturnal dyspnea. Bilateral
ankle edema is 1+ on exam. Heart rate is irregularly irregular at 78 bpm (rate
controlled on current regimen).

CURRENT MEDICATIONS: Carvedilol 12.5 mg BID, sacubitril/valsartan (Entresto) 49/51 mg
BID, furosemide 40 mg daily, apixaban (Eliquis) 5 mg BID for stroke prevention in A-fib.

ECHOCARDIOGRAM (03/25/2024): EF 35% (unchanged from prior), moderate mitral
regurgitation, elevated left ventricular end-diastolic pressure.

ASSESSMENT AND PLAN:
1. Heart failure with reduced ejection fraction (HFrEF), NYHA Class II (ICD-10: I50.20)
   - Continue current GDMT (goal-directed medical therapy).
   - Titrate sacubitril/valsartan to 97/103 mg BID as tolerated.
   - Consider ICD placement given EF ≤35%; EP consultation ordered.

2. Atrial fibrillation, persistent (ICD-10: I48.11)
   - Rate controlled. CHA2DS2-VASc score 5 — anticoagulation with apixaban appropriate.
   - Continue apixaban 5 mg BID; monitor for bleeding.

HCC CODING CONSIDERATIONS:
- I50.20 maps to HCC 85 (Congestive Heart Failure) in CMS-HCC v28.
- I48.11 maps to HCC 96 (Specified Arrhythmias and Conduction Disorders).
- Both HFrEF specificity AND NYHA class must be documented per risk adjustment guidelines.
- HCC 85 carries a RAF score weight of 0.331 for Medicare Advantage members.
- Mitral regurgitation (I34.0) adds HCC 86; ensure it is coded if documented.

RETURN: 3 months or sooner if symptoms worsen.
""",
        metadata={"member_id": "MBR-002", "provider": "Dr. James Patel", "encounter_date": "2024-04-02"}
    ),

    "CHART-003": Document(
        doc_id="CHART-003",
        title="Encounter Note - Robert Johnson - COPD with Acute Exacerbation",
        doc_type="chart_note",
        content="""PATIENT ENCOUNTER NOTE
Date: 2024-02-20
Patient: Robert Johnson | DOB: 1949-11-03 | Member ID: MBR-003
Provider: Dr. Elena Morse, MD | Specialty: Pulmonology
Facility: Regional Pulmonary Center

CHIEF COMPLAINT: Acute exacerbation of COPD; increased dyspnea and productive cough.

HISTORY OF PRESENT ILLNESS:
Mr. Johnson is a 74-year-old male with severe COPD (GOLD Stage III) presenting with
a 5-day history of worsening dyspnea, increased sputum production (purulent), and
decreased exercise tolerance. He reports no fever but notes increased use of rescue
inhaler (albuterol) to 6-8 puffs per day from baseline 2-3 puffs.

PULMONARY FUNCTION (last PFTs 2024-01-10): FEV1/FVC ratio 0.52 (obstructed pattern);
FEV1 42% predicted (GOLD Grade III - Severe).

CURRENT MEDICATIONS: Tiotropium 18 mcg daily, fluticasone/salmeterol 250/50 BID,
albuterol HFA PRN, prednisone burst (40 mg x 5 days) initiated by PCP 2 days ago.

PHYSICAL EXAM: Bilateral expiratory wheezes and rhonchi. SpO2 89% on room air
(requires supplemental O2 at 2L/min via nasal cannula to maintain SpO2 >92%).

ASSESSMENT AND PLAN:
1. COPD with acute exacerbation (ICD-10: J44.1)
   - Hospitalization not required; manage outpatient with augmented therapy.
   - Add azithromycin 250 mg daily x 5 days for antibacterial coverage.
   - Continue prednisone taper.
   - Increase fluticasone/salmeterol to 500/50 BID.

2. Chronic respiratory failure with hypoxia (ICD-10: J96.11)
   - Hypoxia with SpO2 89% on room air meets criteria for supplemental O2.
   - Long-term oxygen therapy (LTOT) evaluation ordered; home O2 at 2L/min prescribed.

HCC CODING CONSIDERATIONS:
- J44.1 maps to HCC 111 (COPD) in CMS-HCC v28.
- J96.11 maps to HCC 84 (Cardiorespiratory Failure and Shock) — a higher-weight HCC.
- Documenting respiratory failure WITH hypoxia (J96.11) rather than without (J96.10)
  is required to reflect the full clinical picture and capture the correct HCC.
- Tobacco use history should be coded (F17.210) as a risk modifier.
- Home O2 therapy must be re-documented each year to maintain HCC capture.

FOLLOW-UP: 2 weeks; return to ED if symptoms worsen or SpO2 drops below 88%.
""",
        metadata={"member_id": "MBR-003", "provider": "Dr. Elena Morse", "encounter_date": "2024-02-20"}
    ),

    "CHART-004": Document(
        doc_id="CHART-004",
        title="Encounter Note - Susan Lee - CKD Stage 3 with Hypertension",
        doc_type="chart_note",
        content="""PATIENT ENCOUNTER NOTE
Date: 2024-05-10
Patient: Susan Lee | DOB: 1961-02-28 | Member ID: MBR-004
Provider: Dr. Anthony Rivera, MD | Specialty: Nephrology
Facility: Metro Kidney Care Center

CHIEF COMPLAINT: Routine nephrology follow-up for CKD management.

HISTORY OF PRESENT ILLNESS:
Ms. Lee is a 62-year-old female with Chronic Kidney Disease Stage 3b secondary to
hypertensive nephrosclerosis presenting for quarterly nephrology follow-up. She
reports good medication compliance and blood pressure readings at home of 125-135/75-82
mmHg. No edema, hematuria, or foamy urine reported this visit.

RECENT LABORATORY RESULTS (05/05/2024):
- eGFR: 38 mL/min/1.73 m² (CKD Stage 3b; worsened from 42 three months ago)
- UACR: 55 mg/g (microalbuminuria, stable)
- Serum creatinine: 1.7 mg/dL
- Potassium: 4.8 mEq/L (high-normal; monitor for hyperkalemia on RAAS inhibition)
- Hemoglobin: 10.9 g/dL (consistent with anemia of CKD)
- Blood pressure today: 128/78 mmHg

ASSESSMENT AND PLAN:
1. Chronic Kidney Disease, Stage 3b (ICD-10: N18.32)
   - eGFR decline of 4 points over 3 months warrants accelerated monitoring.
   - Renal function panel monthly x 3 months, then quarterly if stable.
   - Continue losartan 50 mg daily for renoprotection and BP control.

2. Hypertension (ICD-10: I10)
   - Well-controlled on current regimen. No medication changes.

3. Anemia in CKD (ICD-10: D63.1)
   - Hemoglobin 10.9 g/dL; below target of 11-12 g/dL per KDIGO guidelines.
   - Iron studies ordered. Consider erythropoiesis-stimulating agent (ESA) if iron replete.

HCC CODING CONSIDERATIONS:
- N18.32 maps to HCC 137 (Chronic Kidney Disease, Moderate/Severe Stage 3-5).
- D63.1 (Anemia in CKD) maps to HCC 46 (Disorders of Immunity).
- CKD staging must specify stage (3b not just "stage 3") for accurate RAF capture.
- The treating provider must document causation (hypertensive nephrosclerosis) to
  link I10 and N18.32 as a causal pair, impacting MA risk score calculation.

NOTE: Member MBR-004 plan enrollment was terminated effective 2023-12-31. Claims
after that date are not covered under Plan MA-004.

FOLLOW-UP: 1 month with repeat labs.
""",
        metadata={"member_id": "MBR-004", "provider": "Dr. Anthony Rivera", "encounter_date": "2024-05-10"}
    ),

    "CHART-005": Document(
        doc_id="CHART-005",
        title="Encounter Note - David Brown - Major Depressive Disorder + Generalized Anxiety",
        doc_type="chart_note",
        content="""PATIENT ENCOUNTER NOTE
Date: 2024-03-28
Patient: David Brown | DOB: 1970-09-15 | Member ID: MBR-005
Provider: Dr. Lisa Nguyen, MD | Specialty: Psychiatry
Facility: Westside Behavioral Health Clinic

CHIEF COMPLAINT: Ongoing management of major depressive disorder.

HISTORY OF PRESENT ILLNESS:
Mr. Brown is a 53-year-old male with a 10-year history of recurrent Major Depressive
Disorder (MDD), moderate severity, currently in a depressive episode. He reports
persistent low mood, anhedonia, fatigue, and hypersomnia x 3 weeks. PHQ-9 score today
is 16 (moderately severe). He denies suicidal ideation. GAD-7 score is 12 (moderate
anxiety), consistent with comorbid Generalized Anxiety Disorder.

CURRENT MEDICATIONS: Sertraline 150 mg daily (MDD/GAD), aripiprazole 5 mg daily
(augmentation for incomplete MDD response). Patient reports medication adherence of
~80%.

ASSESSMENT AND PLAN:
1. Major Depressive Disorder, recurrent, moderate (ICD-10: F33.1)
   - PHQ-9 of 16 meets criteria for moderate MDD per DSM-5.
   - Increase sertraline to 200 mg daily.
   - Referral to CBT therapist for combined pharmacotherapy + psychotherapy.

2. Generalized Anxiety Disorder (ICD-10: F41.1)
   - GAD-7 of 12; clinically significant anxiety.
   - Continue aripiprazole for anxiolytic augmentation effect.
   - Relaxation techniques and mindfulness app recommended.

3. Insomnia disorder (ICD-10: G47.00)
   - Hypersomnia in MDD context. Sleep hygiene counseling provided.
   - Avoid benzodiazepines given anxiety + depression profile.

HCC CODING CONSIDERATIONS:
- F33.1 maps to HCC 59 (Major Depressive, Bipolar, and Paranoid Disorders) in CMS-HCC v28.
- Severity specifier (moderate vs. severe) is required; "MDD" alone is insufficient.
- F41.1 (GAD) does not independently map to a CMS-HCC but should be coded as a
  comorbidity for clinical completeness.
- Psychiatric conditions are frequently undercoded in risk adjustment submissions,
  representing a significant documentation gap for behavioral health payers.

SAFETY PLAN: Patient denies SI/HI. Crisis line number provided. Next appointment in 4 weeks.
""",
        metadata={"member_id": "MBR-005", "provider": "Dr. Lisa Nguyen", "encounter_date": "2024-03-28"}
    ),

    # ─── POLICY DOCUMENTS ───────────────────────────────────────────────────

    "POLICY-001": Document(
        doc_id="POLICY-001",
        title="Medicare Advantage HCC Coding and Risk Adjustment Policy",
        doc_type="policy",
        content="""MEDICARE ADVANTAGE RISK ADJUSTMENT CODING POLICY
Document: POL-RA-001 | Version: 3.2 | Effective: 2024-01-01
Issuing Authority: RAAPID Payer Solutions, Compliance Division

1. PURPOSE
This policy establishes requirements for Hierarchical Condition Category (HCC) coding
under CMS Risk Adjustment for Medicare Advantage (MA) plans. HCC coding directly
determines the Risk Adjustment Factor (RAF) score, which drives capitation payments
from CMS to MA plans.

2. ANNUAL CODING REQUIREMENT
All chronic conditions mapped to CMS-HCC categories must be documented and coded
at a minimum of one face-to-face qualifying encounter per calendar year. Conditions
not coded in a given data year are excluded from that year's RAF calculation, regardless
of historical coding.

3. QUALIFYING ENCOUNTER TYPES
  - Office visits (99201-99215)
  - Annual wellness visits (G0438, G0439)
  - Transitional care management (99495, 99496)
  - Hospital stays and ER visits
  - Telehealth visits meeting CMS face-to-face equivalency criteria

4. DOCUMENTATION REQUIREMENTS
  a. The diagnosis must be established (not just a "rule-out" or "suspected" condition).
  b. The treating provider must document clinical evidence supporting each diagnosis.
  c. Diagnosis specificity: use the most specific ICD-10-CM code available.
  d. Comorbid conditions must be linked causally when a causal relationship exists
     (e.g., diabetic nephropathy must note it is "due to" Type 2 diabetes).

5. HIGH-IMPACT HCC CATEGORIES (CMS-HCC v28, Payment Year 2025)
  HCC 18  - Diabetes with Chronic Complications          (RAF: 0.302)
  HCC 19  - Diabetes without Complication                (RAF: 0.118)
  HCC 85  - Congestive Heart Failure                     (RAF: 0.331)
  HCC 86  - Acute Myocardial Infarction                  (RAF: 0.199)
  HCC 84  - Cardiorespiratory Failure and Shock          (RAF: 0.389)
  HCC 96  - Specified Arrhythmias                        (RAF: 0.179)
  HCC 111 - COPD                                         (RAF: 0.335)
  HCC 137 - Chronic Kidney Disease, Moderate/Severe      (RAF: 0.289)
  HCC 59  - Major Depressive, Bipolar, Paranoid Disorder (RAF: 0.309)

6. PROHIBITED PRACTICES
  - Coding diagnoses not supported by clinical documentation
  - Carrying forward historical codes without re-examination and re-documentation
  - Upcoding to a more severe HCC than the clinical record supports
  - Assuming a chronic condition is still active without current documentation

7. SUBMISSION AND AUDIT
  Encounter data must be submitted to CMS within 90 days of the encounter date.
  All coded diagnoses are subject to CMS Risk Adjustment Data Validation (RADV) audit.
  Any unsupported codes identified in RADV audit are subject to repayment.
""",
        metadata={"version": "3.2", "effective_date": "2024-01-01", "category": "risk_adjustment"}
    ),

    "POLICY-002": Document(
        doc_id="POLICY-002",
        title="Annual Wellness Visit (AWV) Policy and Documentation Requirements",
        doc_type="policy",
        content="""ANNUAL WELLNESS VISIT POLICY
Document: POL-AWV-002 | Version: 2.1 | Effective: 2024-01-01
Issuing Authority: RAAPID Payer Solutions, Benefits Administration

1. BENEFIT OVERVIEW
Medicare Advantage members are entitled to one Annual Wellness Visit (AWV) per
calendar year at no cost-share (no copay, no deductible) under the Medicare Wellness
benefit. AWVs are distinct from standard office visits and are reimbursed under
CPT codes G0438 (Initial AWV) and G0439 (Subsequent AWV).

2. ELIGIBILITY CRITERIA
  - Member must be enrolled in the MA plan on the date of service.
  - Member must have been enrolled in Medicare Part B for at least 12 months.
  - Only one AWV (G0438 or G0439) is covered per 12-month period.
  - Initial AWV (G0438) may only be billed once per member lifetime.

3. REQUIRED COMPONENTS OF THE AWV
  The following elements are REQUIRED for a complete, billable AWV:
  a. Health risk assessment (HRA) completed by the member
  b. Medical and family history review
  c. List of current providers and suppliers
  d. Measurement of height, weight, BMI, blood pressure
  e. Detection of cognitive impairment (standardized assessment required)
  f. Review of potential risk factors for depression
  g. Review of functional ability and safety
  h. Personalized prevention plan with 5-10 year screening schedule
  i. Written summary provided to the member

4. HCC CAPTURE OPPORTUNITY
  AWVs are a high-value opportunity for annual HCC recapture. Providers should:
  - Review the member's historical HCC list from the payer's care gap report.
  - Assess and document all current chronic conditions during the AWV.
  - Refer to specialists for conditions that require active management.
  - Code all documented conditions with the most specific ICD-10-CM codes.

5. MEMBER ELIGIBILITY VERIFICATION
  Prior to scheduling and billing an AWV, the provider's office must verify:
  - Active plan enrollment (call plan at 1-800-RAAPID-1 or use the provider portal)
  - Date of last AWV to avoid duplicate billing
  - Medicare Part B eligibility status

6. DOCUMENTATION TIMELINE
  AWV notes must be completed and signed within 24 hours of the encounter.
  Claims must be submitted within 90 days of the date of service.
""",
        metadata={"version": "2.1", "effective_date": "2024-01-01", "category": "benefits"}
    ),

    "POLICY-003": Document(
        doc_id="POLICY-003",
        title="Chronic Condition Documentation and Specialist Referral Policy",
        doc_type="policy",
        content="""CHRONIC CONDITION MANAGEMENT AND REFERRAL POLICY
Document: POL-CCM-003 | Version: 1.4 | Effective: 2024-01-01
Issuing Authority: RAAPID Payer Solutions, Medical Management

1. PURPOSE
This policy governs documentation requirements for chronic condition management and
the prior authorization process for specialist referrals in Medicare Advantage plans.

2. CHRONIC CONDITION DOCUMENTATION STANDARDS
  For any chronic condition to be recognized in risk adjustment and care management:
  a. The condition must be active (diagnosed and currently affecting the member's health).
  b. Documentation must include: diagnosis, clinical evidence, current treatment plan.
  c. Conditions in remission must be documented as "in remission" with the appropriate
     ICD-10 specifier (e.g., F33.42 for MDD in full remission).
  d. CKD documentation must include: current stage (not just "CKD"), etiology (cause),
     eGFR value from labs within the past 12 months, and albuminuria if present.

3. SPECIALIST REFERRAL AUTHORIZATION
  Referrals to in-network specialists are authorized as follows:
  - Primary care provider (PCP) must generate a referral in the provider portal.
  - For the following conditions, referral authorization is AUTOMATIC (no prior auth):
    * Nephrology for CKD Stage 3+ with eGFR decline >5 mL/min/year
    * Cardiology for EF <40% or new arrhythmia
    * Endocrinology for HbA1c >9.0% x 2 consecutive visits
    * Pulmonology for FEV1 <50% predicted or new oxygen requirement
  - All other specialist referrals require prior authorization via Plan portal.

4. MEMBER ELIGIBILITY AND COVERAGE VERIFICATION
  Coverage for specialist services is contingent on active plan enrollment.
  Members whose coverage has terminated are NOT eligible for plan-covered services.
  Termination dates are recorded as the last day of coverage (plan year end).

  Example: A member with termination date 2023-12-31 has NO coverage for services
  rendered on or after 2024-01-01, regardless of prior authorization approvals.

5. DOCUMENTATION FOR CKD MANAGEMENT
  Providers managing CKD must document the following at each visit:
  - Current CKD stage (N18.1 through N18.6) — MUST include numeric stage
  - Causative condition (e.g., diabetic nephropathy, hypertensive nephrosclerosis)
  - eGFR trend (improving, stable, declining)
  - Albuminuria status (normal, microalbuminuria, macroalbuminuria)
  - Current medications with renal dosing adjustments noted
  - Patient education provided (diet, fluid restrictions, nephrotoxin avoidance)
""",
        metadata={"version": "1.4", "effective_date": "2024-01-01", "category": "clinical_management"}
    ),

    # ─── CODING GUIDELINES ──────────────────────────────────────────────────

    "GUIDE-001": Document(
        doc_id="GUIDE-001",
        title="ICD-10-CM Coding Guidelines for Diabetes and Related Complications",
        doc_type="guideline",
        content="""ICD-10-CM CODING GUIDELINES: DIABETES MELLITUS
Reference: RAAPID Coding Education Series | Module 4 | Updated 2024

1. DIABETES TYPE ASSIGNMENT
  - E11.x : Type 2 Diabetes Mellitus (most common in Medicare population)
  - E10.x : Type 1 Diabetes Mellitus (must be explicitly documented as Type 1)
  - If documentation is ambiguous, default to Type 2 (E11) per ICD-10-CM guidelines.

2. COMPLICATION CODING
  Diabetes complications are captured by the 4th, 5th, and 6th characters of E11.x:

  RENAL COMPLICATIONS:
  E11.65 - Type 2 DM with hyperglycemia (use with N18.x for nephropathy stage)
  E11.21 - Type 2 DM with diabetic nephropathy (requires documentation of nephropathy)
  E11.22 - Type 2 DM with diabetic CKD Stage 1-2
  E11.65 + N18.31: Type 2 DM with diabetic nephropathy + CKD Stage 3a
     HCC mapping: E11.21/E11.65+N18.3x → HCC 18 (Diabetes with Chronic Complications)

  OPHTHALMIC COMPLICATIONS:
  E11.311 - Type 2 DM with mild nonproliferative diabetic retinopathy, right eye
  E11.359 - Type 2 DM with proliferative diabetic retinopathy without macular edema

  NEUROLOGICAL COMPLICATIONS:
  E11.40  - Type 2 DM with diabetic neuropathy, unspecified
  E11.65  - Type 2 DM with hyperglycemia (HCC 18 trigger)

  PERIPHERAL VASCULAR:
  E11.51  - Type 2 DM with diabetic peripheral angiopathy without gangrene
  E11.52  - Type 2 DM with diabetic peripheral angiopathy with gangrene (HCC 108)

3. COMBINATION CODES
  ICD-10-CM uses combination codes for DM + complication. When a complication is
  documented, the DM code alone is INSUFFICIENT. The combination code or dual codes
  (DM code + complication code) are required.

  INCORRECT: E11.9 (DM type 2 without complications) for a patient with nephropathy
  CORRECT:   E11.65 + N18.31 (DM with hyperglycemia + CKD Stage 3a)

4. HCC CODING IMPACT
  - E11.9 (no complications) maps only to HCC 19 (RAF: 0.118).
  - E11.21 or E11.65+N18.x (nephropathy) maps to HCC 18 (RAF: 0.302).
  - The difference between HCC 19 and HCC 18 is 0.184 RAF points per member.
  - At $10,000/RAF point (approximate 2025 MA payment rate), this is ~$1,840/member/year.
  - Accurate specificity coding is therefore both a clinical and financial requirement.

5. ANNUAL DOCUMENTATION
  Per CMS Risk Adjustment guidelines, all DM complications must be re-documented
  each year. A prior-year diagnosis of "diabetic nephropathy" cannot be carried forward
  without current-year clinical evidence supporting the ongoing diagnosis.

6. CODING FOR DM + CKD
  When both DM and CKD are present, coders must determine:
  a. Is the CKD diabetic (caused by DM)? → Use E11.65 + N18.3x (dual codes showing causation)
  b. Is the CKD hypertensive? → Use I12.9 + N18.3x
  c. Both DM and HTN contributing? → I13.10 + E11.65 + N18.3x
  Causation linkage must be explicitly stated in the clinical note by the provider.
""",
        metadata={"module": "4", "topic": "diabetes", "category": "coding_guidelines"}
    ),

    "GUIDE-002": Document(
        doc_id="GUIDE-002",
        title="Risk Adjustment Documentation Best Practices and Quality Standards",
        doc_type="guideline",
        content="""RISK ADJUSTMENT DOCUMENTATION BEST PRACTICES
Reference: RAAPID Coding Education Series | Module 1 | Updated 2024

1. OVERVIEW OF RISK ADJUSTMENT IN MEDICARE ADVANTAGE
CMS uses the HCC (Hierarchical Condition Category) model to adjust MA payments based
on the health status and expected healthcare costs of enrolled members. Each HCC
carries a Risk Adjustment Factor (RAF) coefficient. A member's total RAF score is the
sum of applicable HCC coefficients plus demographic factors (age, gender, Medicaid
dual status, disability status).

2. THE DOCUMENTATION–CODING–SUBMISSION CHAIN
  STEP 1: DOCUMENTATION — Provider documents diagnosis with clinical evidence.
  STEP 2: CODING — Medical coder assigns ICD-10-CM codes reflecting documentation.
  STEP 3: SUBMISSION — Codes submitted to CMS via encounter data (EDPS).
  STEP 4: VALIDATION — CMS runs RADV audit; unsupported codes trigger repayment.
  Any break in this chain leads to either undercapture (revenue loss) or audit risk.

3. DOCUMENTATION QUALITY STANDARDS FOR HCC CAPTURE
  a. SPECIFICITY: Use the highest level of specificity available. "Diabetes" is not
     sufficient; "Type 2 DM with diabetic peripheral neuropathy" (E11.40) is correct.
  b. CAUSATION: Document causal relationships between conditions (e.g., "CKD Stage 3
     due to diabetic nephropathy secondary to Type 2 DM").
  c. CURRENT STATUS: All coded conditions must be ACTIVE at the time of the encounter.
     Do not code resolved conditions or historical diagnoses without current evidence.
  d. ANNUAL RECAPTURE: Every chronic HCC condition must be documented and coded at
     least once per calendar year to be included in that year's RAF calculation.
  e. PROVIDER SIGNATURE: Documentation must be signed (or co-signed) by a credentialed
     provider. Ancillary staff documentation alone is not sufficient for coding.

4. COPD DOCUMENTATION REQUIREMENTS
  For COPD (ICD-10: J44.0 or J44.1):
  - Current spirometry results (FEV1/FVC ratio, FEV1 % predicted) preferred.
  - GOLD stage classification (I-IV) strengthens documentation.
  - If oxygen therapy is prescribed, document SpO2, indication, and O2 flow rate.
  - Exacerbation status (J44.0 = without exacerbation; J44.1 = with exacerbation)
    must reflect the clinical state at the time of the encounter.
  - J44.1 maps to HCC 111 same as J44.0, but J96.11 (respiratory failure with hypoxia)
    maps to the higher-weight HCC 84, so document respiratory failure when present.

5. MENTAL HEALTH DOCUMENTATION
  Psychiatric diagnoses are frequently underdocumented. Requirements for HCC capture:
  - Current DSM-5 criteria must be explicitly met and documented.
  - Severity specifier required: mild, moderate, or severe.
  - Episode specifier for MDD: single episode vs. recurrent.
  - Current treatment modalities must be documented (medication, therapy, etc.).
  - PHQ-9 and GAD-7 scores should be documented as objective clinical evidence.

6. DOCUMENTATION GAPS AND CODER QUERIES
  When clinical documentation is insufficient for specific ICD-10 coding, coders must:
  - Issue a provider query (CDI query) requesting clarification.
  - NEVER infer or assume a diagnosis from lab values or clinical context alone.
  - Document the query and response in the medical record.
  - If the provider cannot clarify, code to the highest specificity that IS supported.
""",
        metadata={"module": "1", "topic": "documentation_standards", "category": "coding_guidelines"}
    ),
}
