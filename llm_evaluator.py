"""
llm_evaluator.py - LLM-Powered Substantial Equivalence (SE) and Gap Analysis.
Uses Gemini via the google-genai SDK to analyze candidate predicates against the user's
target device, drafting the Substantial Equivalence rationale and required testing standards.
Includes an intelligent regulatory heuristic fallback if an API key is not configured.
"""

import os
from typing import Dict, List, Any, Optional

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False


class LLMEvaluator:
    """Evaluates Substantial Equivalence (SE) and identifies regulatory gaps."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.client = None
        if self.api_key and GENAI_AVAILABLE:
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception as e:
                print(f"[Warning] Failed to initialize Gemini Client: {e}")

    def is_gemini_active(self) -> bool:
        return self.client is not None

    def generate_se_gap_analysis(
        self,
        target_device: Dict[str, str],
        primary_predicate: Dict[str, Any],
        reference_predicates: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate Substantial Equivalence (SE) comparison and testing gap analysis.
        """
        if self.client:
            return self._analyze_with_gemini(target_device, primary_predicate, reference_predicates)
        else:
            return self._analyze_heuristic(target_device, primary_predicate, reference_predicates)

    def _analyze_with_gemini(
        self,
        target: Dict[str, str],
        primary: Dict[str, Any],
        references: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Call Gemini to perform regulatory gap analysis."""
        primary_eval = primary.get("evaluation", {})
        cat_scores = primary_eval.get("category_scores", {})
        
        ref_summaries = []
        for r in references[:3]:
            r_eval = r.get("evaluation", {})
            ref_summaries.append(
                f"- {r.get('k_number')} ('{r.get('device_name')}' by {r.get('applicant')}): "
                f"Overall Match: {r_eval.get('overall_match_percent', 'N/A')}% ({r_eval.get('match_category', 'N/A')}), "
                f"Cleared {r.get('decision_date')}"
            )
        ref_text = "\n".join(ref_summaries) if ref_summaries else "None provided."

        prompt = f"""
You are a Senior Regulatory Affairs (RA) Specialist specializing in FDA 21 CFR 807 Substantial Equivalence (510(k)) reviews.
Provide an objective regulatory evaluation based strictly on facts from public FDA records.

REGULATORY PREMISE:
- The Match Score is an informational decision-support metric representing factual similarity.
- Do NOT declare that the device IS substantially equivalent or that FDA WILL clear it; evaluate equivalence feasibility under 21 CFR 807.87 / 807.92.

PROPOSED NEW DEVICE:
- Name: {target.get('name', 'Proposed Device')}
- Intended Use / Clinical Indication: {target.get('intended_use', 'N/A')}
- Technology / Operating Mechanism: {target.get('technology', 'N/A')}
- Target FDA Product Code: {target.get('product_code', 'N/A')}

PRIMARY CANDIDATE PREDICATE:
- 510(k) Number: {primary.get('k_number', 'N/A')}
- Trade Name: {primary.get('device_name', 'N/A')}
- Sponsor / Applicant: {primary.get('applicant', 'N/A')}
- Clearance Date: {primary.get('decision_date', 'N/A')}
- Product Code: {primary.get('product_code', 'N/A')}
- Match Category: {primary_eval.get('match_category', 'N/A')} (Overall Match: {primary_eval.get('overall_match_percent', 'N/A')}%)
- Category Scores:
  * Intended Use: {cat_scores.get('intended_use', 'N/A')}%
  * Technological Characteristics: {cat_scores.get('technological_characteristics', 'N/A')}%
  * Performance Data: {cat_scores.get('performance_data', 'N/A')}%
  * Standards: {cat_scores.get('standards', 'N/A')}%

SECONDARY / REFERENCE CANDIDATES:
{ref_text}

Provide a structured FDA 510(k) Substantial Equivalence Assessment with these sections:
1. Executive Substantial Equivalence (SE) Feasibility Assessment
2. Intended Use / Indications for Use (IFU) Comparison
3. Technological Characteristics Comparison & Known Differences
4. Identification of Unknown / Missing Information (characteristics requiring physical 510(k) summary PDF verification)
5. Analysis of 'New Questions of Safety and Effectiveness' (21 CFR 807.87(f))
6. Recommended Non-Clinical Bench Testing & FDA Recognized Consensus Standards (e.g. ISO 10993, IEC 60601-1, IEC 62304, Section 524B cybersecurity)
"""
        try:
            response = self.client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt
            )
            return {
                "source": "Gemini AI Regulatory Specialist",
                "analysis_text": response.text,
                "gemini_active": True
            }
        except Exception as e:
            print(f"[Gemini API Call Failed] {e}. Falling back to regulatory heuristics.")
            return self._analyze_heuristic(target, primary, references)

    def _analyze_heuristic(
        self,
        target: Dict[str, str],
        primary: Dict[str, Any],
        references: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Rule-based regulatory evaluation when Gemini API key is absent."""
        tech_str = target.get("technology", "").lower()
        intended_use = target.get("intended_use", "")
        primary_eval = primary.get("evaluation", {})
        cat_scores = primary_eval.get("category_scores", {})
        
        # Detect relevant FDA consensus standards based on keywords
        standards = ["FDA Quality Management System Regulation (QMSR / 21 CFR 820)"]
        if any(w in tech_str for w in ["software", "ai", "algorithm", "digital", "app", "cloud", "bluetooth", "wireless"]):
            standards.append("ANSI/AAMI/IEC 62304: Medical device software — Software life cycle processes")
            standards.append("FDA Cybersecurity in Medical Devices (Section 524B of the FD&C Act)")
        if any(w in tech_str for w in ["electrical", "sensor", "battery", "monitor", "power", "ecg", "ppg"]):
            standards.append("IEC 60601-1: Medical electrical equipment - General requirements for basic safety and essential performance")
            standards.append("IEC 60601-1-2: Electromagnetic disturbances (EMC)")
        if any(w in tech_str for w in ["trocar", "cannula", "implant", "catheter", "contact", "tissue", "blood", "skin", "titanium", "polymer"]):
            standards.append("ISO 10993-1: Biological evaluation of medical devices (Biocompatibility)")
        standards.append("ISO 14971: Application of risk management to medical devices")

        heuristic_text = f"""
### FDA 510(k) Substantial Equivalence (SE) Feasibility Assessment (Regulatory Baseline)

#### 1. Executive Summary
- **Primary Predicate Candidate:** {primary.get('k_number')} ({primary.get('device_name')} by {primary.get('applicant')})
- **Match Categorization:** {primary_eval.get('match_category', 'Candidate Match')} (Overall Match Score: {primary_eval.get('overall_match_percent', 'N/A')}%)
- **Category Match Breakdown:**
  * Intended Use / Indications: {cat_scores.get('intended_use', 'N/A')}%
  * Technological Characteristics: {cat_scores.get('technological_characteristics', 'N/A')}%
  * Performance Data: {cat_scores.get('performance_data', 'N/A')}%
  * Recognized Standards: {cat_scores.get('standards', 'N/A')}%

#### 2. Intended Use / Indications for Use (IFU) Alignment
- **Target Indication:** "{intended_use}"
- **Regulatory Principle:** Under FDA 21 CFR 807.92(a)(5), the candidate device must have the same intended use as the predicate device. If the target indication is broader or claims an unproven clinical outcome, a De Novo classification request is triggered instead of a 510(k).

#### 3. Technological Characteristics & Known Differences
- **Mechanism of Action:** Verify that operating principles (energy delivery, physical mechanism) mirror {primary.get('k_number')}.
- **Materials & Patient Contact:** Identify any direct or indirect contacting materials differing from {primary.get('k_number')}.

#### 4. Handling Unknown Information
- Attributes such as precise dimensional tolerances, material grades, and sterilization cycles are not indexed in top-level openFDA metadata.
- **Action Required:** Conduct a physical audit of the primary candidate's 510(k) summary PDF ({primary.get('summary_pdf_url')}) to extract proprietary specifications before drafting Section 12 comparison tables.

#### 5. Safety and Effectiveness Threshold (FD&C Act § 513(i)(1)(A))
- The regulatory threshold is proving that technological differences **do not raise different questions of safety and effectiveness**.
- For all technological differences, non-clinical bench testing and adherence to recognized consensus standards must be submitted.

#### 6. Recommended FDA Recognized Consensus Standards & Testing
{chr(10).join(f"- {s}" for s in standards)}

*(Note: To activate custom, AI-authored Section 12 comparison tables and narrative gap analysis, set your GEMINI_API_KEY).*
"""
        return {
            "source": "FDA Regulatory Knowledge Engine",
            "analysis_text": heuristic_text.strip(),
            "gemini_active": False,
            "recommended_standards": standards
        }
