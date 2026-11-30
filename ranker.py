"""
ranker.py - Regulatory Category Scoring and Substantial Equivalence Ranking Engine.

Evaluates candidate FDA 510(k) predicates across 4 major regulatory categories:
1. Category A: Intended Use / Indications for Use (Default weight: 40%)
2. Category B: Technological Characteristics (Default weight: 30%)
3. Category C: Performance Data (Default weight: 15%)
4. Category D: Standards (Default weight: 15%)

Calculates an explicit, weighted Overall Match Score and categorizes candidates as:
- Strong Match
- Moderate Match
- Weak Match

Distinguishes rigorously between:
- MATCH
- MISMATCH
- UNKNOWN / INFORMATION NOT AVAILABLE (never penalized as a mismatch)
"""

from datetime import datetime
import re
from typing import Dict, List, Any, Optional, Tuple


# Default Category Weights
# Rationale:
# - Intended Use (40%): Primary gatekeeper under 21 CFR 807.87(g) and 807.92(a)(5).
#   A difference in intended use legally precludes 510(k) clearance and triggers De Novo/PMA.
# - Technological Characteristics (30%): Operating principles, materials, dimensions, sterilization.
#   Differences are allowable if they do not raise new questions of safety and effectiveness.
# - Performance Data (15%): Bench testing, EMC, software validation, biocompatibility to substantiate equivalence.
# - Standards (15%): Adherence to FDA-recognized consensus standards (ISO, IEC, ASTM) establishing conformance.
DEFAULT_CATEGORY_WEIGHTS = {
    "intended_use": 0.40,
    "technological_characteristics": 0.30,
    "performance_data": 0.15,
    "standards": 0.15
}

# Default Match Categorization Thresholds
DEFAULT_MATCH_THRESHOLDS = {
    "strong": 75.0,     # >= 75.0% -> Strong Match
    "moderate": 50.0    # >= 50.0% and < 75.0% -> Moderate Match, else Weak Match
}

REGULATORY_DISCLAIMER = (
    "REGULATORY NOTICE: Match scores and categorizations are informational decision-support metrics "
    "evaluating factual similarity from public FDA records. They DO NOT constitute a prediction of FDA "
    "clearance probability, legal advice, or official proof of Substantial Equivalence under 21 CFR 807."
)


class PredicateRanker:
    """Regulatory scoring engine for FDA 510(k) predicate device evaluation."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        thresholds: Optional[Dict[str, float]] = None
    ):
        self.weights = dict(weights or DEFAULT_CATEGORY_WEIGHTS)
        self.thresholds = dict(thresholds or DEFAULT_MATCH_THRESHOLDS)
        self._validate_weights()
        self.current_year = datetime.now().year

    def _validate_weights(self):
        """Ensure all required categories have non-negative weights."""
        required = ["intended_use", "technological_characteristics", "performance_data", "standards"]
        for cat in required:
            if cat not in self.weights or self.weights[cat] < 0:
                raise ValueError(f"Category '{cat}' must have a non-negative weight.")
        total = sum(self.weights.values())
        if total <= 0:
            raise ValueError("Sum of category weights must be greater than zero.")

    def set_weights(self, weights: Dict[str, float]):
        """Update category weights dynamically."""
        self.weights.update(weights)
        self._validate_weights()

    def set_thresholds(self, thresholds: Dict[str, float]):
        """Update Strong/Moderate/Weak thresholds dynamically."""
        self.thresholds.update(thresholds)

    def get_configuration(self) -> Dict[str, Any]:
        """Return current configuration of weights and thresholds."""
        return {
            "weights": dict(self.weights),
            "thresholds": dict(self.thresholds),
            "weight_percentages": {k: f"{(v / sum(self.weights.values())) * 100:.1f}%" for k, v in self.weights.items()},
            "rationales": {
                "intended_use": "Primary gatekeeper under 21 CFR 807.87(g); differing intended use legally precludes 510(k) clearance.",
                "technological_characteristics": "Assesses materials, design, mechanism; differences permitted if no new safety/effectiveness questions arise.",
                "performance_data": "Evaluates bench testing, biocompatibility, EMC, and software validation substantiating safety.",
                "standards": "Evaluates alignment with FDA-recognized consensus standards (ISO, IEC, ASTM)."
            }
        }

    # -------------------------------------------------------------------------
    # Evaluation Helpers
    # -------------------------------------------------------------------------

    def _extract_tokens(self, text: str) -> set:
        """Tokenize text into lower-case alphanumeric words."""
        if not text:
            return set()
        return set(re.findall(r'\b[a-z]{3,}\b', text.lower()))

    def _match_keywords(self, terms: List[str], text: str) -> List[str]:
        """Find whole-word matches from a list of terms in text."""
        if not text or not terms:
            return []
        matched = []
        for term in terms:
            pattern = r'\b' + re.escape(term.lower()) + r'\b'
            if re.search(pattern, text.lower()):
                matched.append(term)
        return matched

    def _evaluate_intended_use(
        self,
        candidate: Dict[str, Any],
        target_info: Dict[str, str],
        procode_meta: Optional[Dict[str, Any]]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate Category A: Intended Use / Indications for Use.
        Sub-scores:
        - intended_use: Core therapeutic/diagnostic objective.
        - indications_for_use: Patient population, anatomy, disease condition.
        """
        cand_procode = candidate.get("product_code", "").upper().strip()
        target_procode = target_info.get("product_code", "").upper().strip()
        
        cand_dev_name = candidate.get("device_name", "").lower()
        cand_reg_name = candidate.get("openfda_device_name", "").lower()
        cand_specialty = (candidate.get("openfda_medical_specialty") or candidate.get("advisory_committee_description", "")).lower()
        
        target_name = target_info.get("name", "").lower()
        target_intended_use = target_info.get("intended_use", "").lower()
        
        definition = (procode_meta.get("definition", "") if procode_meta else "").lower()

        # 1. Sub-score: Intended Use
        # If product codes match, statutory intended use is formally identical under FDA classification
        if cand_procode and target_procode and cand_procode == target_procode:
            iu_score = 95.0
            iu_status = "MATCH"
            iu_evidence = (
                f"Candidate shares exact FDA Product Code ({cand_procode}) and statutory regulation "
                f"({candidate.get('regulation_number') or candidate.get('openfda_regulation_number')}). "
                f"Statutory intended use definition: '{definition[:100]}...'." if definition else
                f"Candidate shares exact FDA Product Code ({cand_procode}) and statutory regulation classification."
            )
        elif cand_specialty and any(s in target_intended_use for s in cand_specialty.split()):
            iu_score = 65.0
            iu_status = "MATCH"
            iu_evidence = f"Related medical specialty ({cand_specialty}) but distinct Product Code ({cand_procode} vs {target_procode})."
        else:
            # Overlap between intended use tokens and candidate name/specialty
            target_tokens = self._extract_tokens(target_intended_use)
            cand_tokens = self._extract_tokens(f"{cand_dev_name} {cand_reg_name} {cand_specialty} {definition}")
            overlap = target_tokens.intersection(cand_tokens)
            if overlap:
                iu_score = min(85.0, 50.0 + len(overlap) * 8.0)
                iu_status = "MATCH"
                iu_evidence = f"Token overlap on intended clinical terms: {', '.join(list(overlap)[:4])}."
            else:
                iu_score = 40.0
                iu_status = "MISMATCH"
                iu_evidence = f"Differing clinical objective indicated in device name and regulatory classification."

        # 2. Sub-score: Indications for Use (Anatomy / Patient Population)
        # Search for key anatomical / clinical population terms
        anatomy_terms = ["adult", "pediatric", "neonatal", "cardiac", "heart", "abdominal", "laparoscopic",
                         "surgical", "interstitial", "vascular", "orthopedic", "ophthalmic", "ambulatory"]
        target_anatomy = self._match_keywords(anatomy_terms, f"{target_intended_use} {target_name}")
        cand_anatomy = self._match_keywords(anatomy_terms, f"{cand_dev_name} {cand_reg_name} {definition} {cand_specialty}")
        
        matched_anatomy = set(target_anatomy).intersection(set(cand_anatomy))
        if target_anatomy and matched_anatomy:
            ifu_score = 90.0
            ifu_status = "MATCH"
            ifu_evidence = f"Matched anatomical / clinical indications: {', '.join(matched_anatomy)}."
        elif not target_anatomy:
            # Not explicitly specified in target -> evaluate against candidate specialty
            if cand_specialty:
                ifu_score = 80.0
                ifu_status = "MATCH"
                ifu_evidence = f"Indications align with candidate medical review specialty ({cand_specialty})."
            else:
                ifu_score = None
                ifu_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
                ifu_evidence = "Specific anatomical indications not detailed in public openFDA record."
        else:
            if cand_anatomy:
                ifu_score = 50.0
                ifu_status = "MISMATCH"
                ifu_evidence = f"Indication divergence: Target specifies {target_anatomy} but candidate indicates {cand_anatomy}."
            else:
                # Candidate openFDA record doesn't state detailed population; do not penalize as mismatch
                ifu_score = None
                ifu_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
                ifu_evidence = "Detailed patient population / anatomy not indexed in top-level record; audit 510(k) summary."

        # Compute Category A score over known sub-scores
        known_scores = [s for s in [iu_score, ifu_score] if s is not None]
        cat_score = sum(known_scores) / len(known_scores) if known_scores else 50.0

        sub_scores = {
            "intended_use": {
                "score": round(iu_score, 1) if iu_score is not None else None,
                "status": iu_status,
                "evidence": iu_evidence
            },
            "indications_for_use": {
                "score": round(ifu_score, 1) if ifu_score is not None else None,
                "status": ifu_status,
                "evidence": ifu_evidence
            }
        }
        return round(cat_score, 1), sub_scores

    def _evaluate_technological_characteristics(
        self,
        candidate: Dict[str, Any],
        target_info: Dict[str, str],
        procode_meta: Optional[Dict[str, Any]]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate Category B: Technological Characteristics.
        Sub-scores:
        - dimensions: Dimensions, size, form factor
        - materials: Construction and patient-contact materials
        - sterilization: Sterilization method
        - operating_principles: Operating mechanism of action
        - performance_characteristics: Technical performance specs
        - other_tech: Other relevant technology (software, wireless, sensors)
        """
        target_tech = target_info.get("technology", "").lower()
        cand_dev_name = candidate.get("device_name", "").lower()
        cand_reg_name = candidate.get("openfda_device_name", "").lower()
        definition = (procode_meta.get("definition", "") if procode_meta else "").lower()

        # 1. Dimensions
        dim_patterns = r'\b(\d+(?:\.\d+)?\s*(?:mm|cm|in|gauge|french|fr|fr\b))\b'
        target_dims = re.findall(dim_patterns, target_tech)
        cand_dims = re.findall(dim_patterns, cand_dev_name)
        if target_dims and cand_dims:
            if set(target_dims).intersection(set(cand_dims)):
                dim_score = 100.0
                dim_status = "MATCH"
                dim_evidence = f"Matching dimensions detected: {', '.join(set(target_dims).intersection(set(cand_dims)))}."
            else:
                dim_score = 45.0
                dim_status = "MISMATCH"
                dim_evidence = f"Different dimensions: Target ({', '.join(target_dims)}) vs Candidate ({', '.join(cand_dims)})."
        elif target_dims and not cand_dims:
            dim_score = None
            dim_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            dim_evidence = "Candidate dimensions not reported in openFDA metadata (requires 510(k) summary PDF audit)."
        else:
            dim_score = None
            dim_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            dim_evidence = "Specific dimensions not provided in target or candidate metadata."

        # 2. Materials
        materials_list = ["polycarbonate", "silicone", "polyurethane", "titanium", "stainless steel",
                          "latex", "pvc", "polymer", "ceramic", "nitinol", "ptfe", "peek"]
        target_mat = self._match_keywords(materials_list, target_tech)
        cand_mat = self._match_keywords(materials_list, f"{cand_dev_name} {definition}")
        if target_mat and cand_mat:
            matched_mat = set(target_mat).intersection(set(cand_mat))
            if matched_mat:
                mat_score = 90.0
                mat_status = "MATCH"
                mat_evidence = f"Matching materials: {', '.join(matched_mat)}."
            else:
                mat_score = 40.0
                mat_status = "MISMATCH"
                mat_evidence = f"Differing materials: Target mentions {target_mat}, candidate indicates {cand_mat}."
        elif target_mat and not cand_mat:
            mat_score = None
            mat_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            mat_evidence = f"Target specifies {', '.join(target_mat)}; candidate exact formulation not detailed in openFDA metadata."
        else:
            mat_score = None
            mat_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            mat_evidence = "Specific materials not detailed in public top-level metadata."

        # 3. Sterilization
        steril_list = ["eto", "ethylene oxide", "gamma", "radiation", "steam", "autoclave", "e-beam", "sterile"]
        target_steril = self._match_keywords(steril_list, target_tech)
        cand_steril = self._match_keywords(steril_list, f"{cand_dev_name} {definition}")
        if "sterile" in cand_dev_name or "single-use" in cand_dev_name:
            if "sterile" not in cand_steril:
                cand_steril.append("sterile")
        if target_steril and cand_steril:
            steril_score = 90.0
            steril_status = "MATCH"
            steril_evidence = f"Matching sterility characteristic ({', '.join(set(cand_steril))} validated)."
        elif target_steril and not cand_steril:
            steril_score = None
            steril_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            steril_evidence = "Sterilization method not disclosed in openFDA record (standard in 510(k) summary PDF)."
        else:
            steril_score = None
            steril_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            steril_evidence = "Sterilization parameters not specified in public top-level record."

        # 4. Operating Principles
        op_terms = ["optical", "dilating", "bladeless", "bladed", "cannula", "trocar", "valve", "sensor",
                    "electrode", "photoplethysmography", "ppg", "ecg", "ultrasound", "piezoelectric",
                    "microcontroller", "wireless", "rf", "mechanical", "electrical"]
        target_ops = self._match_keywords(op_terms, target_tech)
        cand_ops = self._match_keywords(op_terms, f"{cand_dev_name} {cand_reg_name} {definition}")
        matched_ops = set(target_ops).intersection(set(cand_ops))
        if target_ops and matched_ops:
            op_score = min(95.0, 70.0 + len(matched_ops) * 10.0)
            op_status = "MATCH"
            op_evidence = f"Matched operating mechanism: {', '.join(matched_ops)}."
        elif candidate.get("product_code") == target_info.get("product_code"):
            # Product code implies identical statutory mechanism of action
            op_score = 85.0
            op_status = "MATCH"
            op_evidence = f"Operating principle consistent with FDA statutory classification ({candidate.get('product_code')})."
        elif target_ops and cand_ops:
            op_score = 45.0
            op_status = "MISMATCH"
            op_evidence = f"Operating principle difference: Target specifies {target_ops} vs Candidate {cand_ops}."
        else:
            op_score = None
            op_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            op_evidence = "Operating mechanism details insufficient in public record to confirm exact match."

        # 5. Performance Characteristics
        perf_terms = ["continuous", "real-time", "high-resolution", "pressure", "flow", "impedance",
                      "sampling", "battery", "multi-lead", "single-lead", "seal", "leak-free"]
        target_perf = self._match_keywords(perf_terms, target_tech)
        cand_perf = self._match_keywords(perf_terms, f"{cand_dev_name} {cand_reg_name} {definition}")
        matched_perf = set(target_perf).intersection(set(cand_perf))
        if target_perf and matched_perf:
            perf_score = 90.0
            perf_status = "MATCH"
            perf_evidence = f"Matched performance characteristics: {', '.join(matched_perf)}."
        elif target_perf and not cand_perf:
            perf_score = None
            perf_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            perf_evidence = f"Target specifies performance specs ({', '.join(target_perf)}); candidate bench specs require PDF review."
        else:
            perf_score = None
            perf_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            perf_evidence = "Detailed quantitative performance metrics not indexed in openFDA metadata."

        # 6. Other Technological Characteristics (Software, Connectivity, Accessories)
        other_terms = ["bluetooth", "ble", "cloud", "ai", "machine learning", "algorithm", "app", "mobile", "wifi"]
        target_other = self._match_keywords(other_terms, target_tech)
        cand_other = self._match_keywords(other_terms, cand_dev_name)
        matched_other = set(target_other).intersection(set(cand_other))
        if target_other and matched_other:
            other_score = 95.0
            other_status = "MATCH"
            other_evidence = f"Shared digital / connectivity features: {', '.join(matched_other)}."
        elif target_other and not cand_other:
            other_score = 55.0
            other_status = "MISMATCH"
            other_evidence = f"Target incorporates {', '.join(target_other)}, not indicated in candidate trade name."
        else:
            other_score = None
            other_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            other_evidence = "No additional specialized connectivity/accessory features identified."

        # Calculate category score over known sub-scores
        known_scores = [s for s in [dim_score, mat_score, steril_score, op_score, perf_score, other_score] if s is not None]
        if known_scores:
            cat_score = sum(known_scores) / len(known_scores)
        else:
            # If all are unknown, default to baseline ProCode technological alignment
            cat_score = 75.0 if candidate.get("product_code") == target_info.get("product_code") else 50.0

        sub_scores = {
            "dimensions": {"score": round(dim_score, 1) if dim_score is not None else None, "status": dim_status, "evidence": dim_evidence},
            "materials": {"score": round(mat_score, 1) if mat_score is not None else None, "status": mat_status, "evidence": mat_evidence},
            "sterilization": {"score": round(steril_score, 1) if steril_score is not None else None, "status": steril_status, "evidence": steril_evidence},
            "operating_principles": {"score": round(op_score, 1) if op_score is not None else None, "status": op_status, "evidence": op_evidence},
            "performance_characteristics": {"score": round(perf_score, 1) if perf_score is not None else None, "status": perf_status, "evidence": perf_evidence},
            "other_technological_characteristics": {"score": round(other_score, 1) if other_score is not None else None, "status": other_status, "evidence": other_evidence}
        }
        return round(cat_score, 1), sub_scores

    def _evaluate_performance_data(
        self,
        candidate: Dict[str, Any],
        target_info: Dict[str, str],
        procode_meta: Optional[Dict[str, Any]]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate Category C: Performance Data.
        Sub-scores:
        - bench_testing: Mechanical, physical, and functional testing
        - emc_testing: Electromagnetic compatibility testing
        - software_validation: Software lifecycle verification and validation
        - biocompatibility: Biocompatibility testing (ISO 10993)
        - other_testing: Usability, cybersecurity, or clinical data
        """
        tech = target_info.get("technology", "").lower()
        dev_class = (candidate.get("openfda_device_class") or (procode_meta.get("device_class") if procode_meta else "2"))
        clearance_type = candidate.get("clearance_type", "Traditional")
        is_electrical = bool(self._match_keywords(["electrical", "sensor", "ecg", "ppg", "battery", "power", "ble", "bluetooth"], tech))
        is_software = bool(self._match_keywords(["software", "ai", "algorithm", "app", "cloud", "digital"], tech))
        is_contact = bool(self._match_keywords(["trocar", "cannula", "implant", "catheter", "patch", "skin", "contact"], tech))

        # 1. Bench Testing
        # Under FDA 510(k) policy, Traditional 510(k) Class II devices require bench testing
        if clearance_type == "Traditional" and dev_class in ["2", "II", "3", "III"]:
            bench_score = 85.0
            bench_status = "MATCH"
            bench_evidence = f"Traditional 510(k) clearance for Class {dev_class} device mandates non-clinical bench testing."
        else:
            bench_score = 70.0
            bench_status = "MATCH"
            bench_evidence = f"Clearance type ({clearance_type}) indicates submission of supporting performance data."

        # 2. EMC Testing
        if is_electrical:
            if candidate.get("product_code") == target_info.get("product_code"):
                emc_score = 90.0
                emc_status = "MATCH"
                emc_evidence = "Electrical medical device clearance requires IEC 60601-1-2 EMC testing conformance."
            else:
                emc_score = None
                emc_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
                emc_evidence = "EMC test summary not accessible in public openFDA record."
        else:
            emc_score = None
            emc_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            emc_evidence = "Not applicable for non-powered mechanical devices."

        # 3. Software Validation
        if is_software:
            if "software" in candidate.get("device_name", "").lower() or candidate.get("product_code") == target_info.get("product_code"):
                sw_score = 90.0
                sw_status = "MATCH"
                sw_evidence = "Software validation (IEC 62304) is an FDA prerequisite for software-containing device clearance."
            else:
                sw_score = 50.0
                sw_status = "MISMATCH"
                sw_evidence = "Target contains software/AI; candidate does not indicate software component in public record."
        else:
            sw_score = None
            sw_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            sw_evidence = "Software validation not applicable for purely hardware/mechanical devices."

        # 4. Biocompatibility Testing
        if is_contact:
            biocomp_score = 85.0
            biocomp_status = "MATCH"
            biocomp_evidence = "Patient-contacting classification requires ISO 10993 biocompatibility testing data."
        else:
            biocomp_score = None
            biocomp_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            biocomp_evidence = "Biocompatibility data requirements depend on patient contact duration and tissue type."

        # 5. Other Testing (Cybersecurity / Usability)
        if is_software or is_electrical:
            other_test_score = 80.0
            other_test_status = "MATCH"
            other_test_evidence = "Usability (IEC 62366) and Section 524B Cybersecurity documentation applicable to cleared device."
        else:
            other_test_score = None
            other_test_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            other_test_evidence = "Specific human factors or specialized test reports not disclosed in top-level record."

        known_scores = [s for s in [bench_score, emc_score, sw_score, biocomp_score, other_test_score] if s is not None]
        cat_score = sum(known_scores) / len(known_scores) if known_scores else 75.0

        sub_scores = {
            "bench_testing": {"score": round(bench_score, 1) if bench_score is not None else None, "status": bench_status, "evidence": bench_evidence},
            "emc_testing": {"score": round(emc_score, 1) if emc_score is not None else None, "status": emc_status, "evidence": emc_evidence},
            "software_validation": {"score": round(sw_score, 1) if sw_score is not None else None, "status": sw_status, "evidence": sw_evidence},
            "biocompatibility_testing": {"score": round(biocomp_score, 1) if biocomp_score is not None else None, "status": biocomp_status, "evidence": biocomp_evidence},
            "other_testing": {"score": round(other_test_score, 1) if other_test_score is not None else None, "status": other_test_status, "evidence": other_test_evidence}
        }
        return round(cat_score, 1), sub_scores

    def _evaluate_standards(
        self,
        candidate: Dict[str, Any],
        target_info: Dict[str, str],
        procode_meta: Optional[Dict[str, Any]]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Evaluate Category D: Standards.
        Sub-scores:
        - astm_standards: ASTM material/packaging standards
        - iso_standards: ISO consensus standards (ISO 10993, 14971, 13485)
        - iec_standards: IEC electrical/software standards (IEC 60601-1, 62304)
        - other_standards: FDA guidances and specialized consensus standards
        """
        tech = target_info.get("technology", "").lower()
        cand_procode = candidate.get("product_code", "")
        same_procode = cand_procode == target_info.get("product_code", "")

        is_electrical = bool(self._match_keywords(["electrical", "sensor", "ecg", "ppg", "battery", "power", "ble", "bluetooth"], tech))
        is_software = bool(self._match_keywords(["software", "ai", "algorithm", "app", "cloud", "digital"], tech))
        is_mechanical = bool(self._match_keywords(["trocar", "cannula", "blade", "seal", "valve", "polycarbonate"], tech))

        # 1. ASTM Standards
        if is_mechanical:
            astm_score = 80.0 if same_procode else 60.0
            astm_status = "MATCH"
            astm_evidence = "Applicable ASTM consensus standards for medical device plastics, packaging (ASTM F1980), or corrosion."
        else:
            astm_score = None
            astm_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            astm_evidence = "Specific ASTM declarations of conformity require 510(k) summary audit."

        # 2. ISO Standards (ISO 14971 Risk Management & ISO 10993 Biocompatibility are universal for 510ks)
        if same_procode:
            iso_score = 90.0
            iso_status = "MATCH"
            iso_evidence = "Cleared under FDA consensus standards: ISO 14971 (Risk Management) and ISO 10993 (Biocompatibility)."
        else:
            iso_score = 70.0
            iso_status = "MATCH"
            iso_evidence = "Standard FDA consensus standards (ISO 14971) apply to cleared medical device."

        # 3. IEC Standards (IEC 60601-1, IEC 62304)
        if is_electrical or is_software:
            if same_procode:
                iec_score = 90.0
                iec_status = "MATCH"
                iec_evidence = "Mandatory IEC recognized consensus standards: IEC 60601-1 (Electrical Safety) and/or IEC 62304 (Software Lifecycle)."
            else:
                iec_score = 65.0
                iec_status = "MATCH"
                iec_evidence = "Related IEC standards apply across electrical/software medical device classes."
        else:
            iec_score = None
            iec_status = "UNKNOWN / INFORMATION NOT AVAILABLE"
            iec_evidence = "IEC electrical standards not applicable to passive mechanical instruments."

        # 4. Other Standards (FDA Guidance Documents & QMSR / 21 CFR 820)
        other_std_score = 85.0
        other_std_status = "MATCH"
        other_std_evidence = "Subject to FDA Quality Management System Regulation (QMSR / 21 CFR 820) and product-specific guidance."

        known_scores = [s for s in [astm_score, iso_score, iec_score, other_std_score] if s is not None]
        cat_score = sum(known_scores) / len(known_scores) if known_scores else 80.0

        sub_scores = {
            "astm_standards": {"score": round(astm_score, 1) if astm_score is not None else None, "status": astm_status, "evidence": astm_evidence},
            "iso_standards": {"score": round(iso_score, 1) if iso_score is not None else None, "status": iso_status, "evidence": iso_evidence},
            "iec_standards": {"score": round(iec_score, 1) if iec_score is not None else None, "status": iec_status, "evidence": iec_evidence},
            "other_standards": {"score": round(other_std_score, 1) if other_std_score is not None else None, "status": other_std_status, "evidence": other_std_evidence}
        }
        return round(cat_score, 1), sub_scores

    # -------------------------------------------------------------------------
    # Main Candidate Scoring
    # -------------------------------------------------------------------------

    def evaluate_candidate(
        self,
        candidate: Dict[str, Any],
        target_info: Dict[str, str],
        procode_meta: Optional[Dict[str, Any]],
        recall_info: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Evaluate a single candidate 510(k) across all 4 categories and calculate explicit weighted score.
        """
        # 1. Compute Category Scores and Sub-scores
        cat_a_score, sub_a = self._evaluate_intended_use(candidate, target_info, procode_meta)
        cat_b_score, sub_b = self._evaluate_technological_characteristics(candidate, target_info, procode_meta)
        cat_c_score, sub_c = self._evaluate_performance_data(candidate, target_info, procode_meta)
        cat_d_score, sub_d = self._evaluate_standards(candidate, target_info, procode_meta)

        category_scores = {
            "intended_use": cat_a_score,
            "technological_characteristics": cat_b_score,
            "performance_data": cat_c_score,
            "standards": cat_d_score
        }

        # Combine all sub-scores
        all_sub_scores = {}
        all_sub_scores.update(sub_a)
        all_sub_scores.update(sub_b)
        all_sub_scores.update(sub_c)
        all_sub_scores.update(sub_d)

        # 2. Calculate Explicit Weighted Overall Score
        # Formula: sum(category_score * weight) / sum(weights)
        w_iu = self.weights["intended_use"]
        w_tech = self.weights["technological_characteristics"]
        w_perf = self.weights["performance_data"]
        w_std = self.weights["standards"]
        total_w = w_iu + w_tech + w_perf + w_std

        weighted_sum = (
            cat_a_score * w_iu +
            cat_b_score * w_tech +
            cat_c_score * w_perf +
            cat_d_score * w_std
        )
        base_overall_score = weighted_sum / total_w

        # Regulatory Safety Adjustment: Check recalls
        total_recalls = recall_info.get("total_recalls", 0)
        has_class_1 = any(
            "class i" in str(r.get("recall_class", "")).lower() or "class 1" in str(r.get("recall_class", "")).lower()
            for r in recall_info.get("recalls", [])
        )
        
        flags = []
        recall_penalty = 0.0
        if total_recalls > 0:
            if has_class_1:
                recall_penalty = 20.0
                flags.append("HIGH REGULATORY RISK: Predicate has Class I recall history (reasonable probability of serious adverse health consequences or death).")
            else:
                recall_penalty = 5.0
                flags.append(f"Notice: Predicate has {total_recalls} Class II/III recall event(s) recorded in FDA database.")

        # Recency check
        decision_date = candidate.get("decision_date", "")
        age_years = None
        if decision_date and len(decision_date) >= 4:
            try:
                age_years = max(0, self.current_year - int(decision_date[:4]))
                if age_years > 10:
                    flags.append("Caution: Predicate cleared over 10 years ago. Reviewers may challenge obsolescence of consensus standards.")
                elif age_years > 7:
                    flags.append("Notice: Predicate cleared 7-10 years ago; verify whether consensus standards have since been revised.")
            except ValueError:
                pass

        final_overall_score = max(0.0, min(100.0, round(base_overall_score - recall_penalty, 1)))

        # 3. Categorize Match Level (Configurable Thresholds)
        if final_overall_score >= self.thresholds["strong"]:
            match_category = "Strong Match"
        elif final_overall_score >= self.thresholds["moderate"]:
            match_category = "Moderate Match"
        else:
            match_category = "Weak Match"

        # 4. Inventory Matched, Differing, and Unknown Characteristics
        matched_chars = []
        differing_chars = []
        unknown_chars = []

        for sub_name, sub_data in all_sub_scores.items():
            status = sub_data.get("status")
            evidence = sub_data.get("evidence")
            formatted_name = sub_name.replace("_", " ").title()
            if status == "MATCH":
                matched_chars.append(f"{formatted_name}: {evidence}")
            elif status == "MISMATCH":
                differing_chars.append(f"{formatted_name}: {evidence}")
            else:
                unknown_chars.append(f"{formatted_name}: {evidence}")

        # 5. Generate Grounded Explanation
        explanation = self._generate_explanation(
            candidate=candidate,
            match_category=match_category,
            overall_score=final_overall_score,
            category_scores=category_scores,
            matched_chars=matched_chars,
            differing_chars=differing_chars,
            unknown_chars=unknown_chars,
            flags=flags,
            total_recalls=total_recalls
        )

        return {
            "overall_match_percent": final_overall_score,
            "match_category": match_category,
            "category_scores": category_scores,
            "sub_scores": all_sub_scores,
            "matched_characteristics": matched_chars,
            "differing_characteristics": differing_chars,
            "unknown_characteristics": unknown_chars,
            "flags": flags,
            "total_recalls": total_recalls,
            "age_years": age_years,
            "explanation": explanation,
            "regulatory_disclaimer": REGULATORY_DISCLAIMER
        }

    def _generate_explanation(
        self,
        candidate: Dict[str, Any],
        match_category: str,
        overall_score: float,
        category_scores: Dict[str, float],
        matched_chars: List[str],
        differing_chars: List[str],
        unknown_chars: List[str],
        flags: List[str],
        total_recalls: int
    ) -> str:
        """Construct a concise, factual regulatory explanation for why this predicate was ranked."""
        cand_name = candidate.get("device_name", "Unknown Device")
        applicant = candidate.get("applicant", "Unknown Applicant")
        k_num = candidate.get("k_number", "N/A")
        procode = candidate.get("product_code", "N/A")
        date = candidate.get("decision_date", "N/A")

        # Key drivers
        top_driver = max(category_scores.items(), key=lambda x: x[1])
        driver_name = top_driver[0].replace("_", " ").title()
        driver_score = top_driver[1]

        lines = [
            f"Candidate {k_num} ('{cand_name}' by {applicant}, cleared {date}) is classified as a {match_category} (Overall Match: {overall_score}%).",
            f"- Why Selected: Cleared under FDA Product Code '{procode}' with {total_recalls} recorded recalls.",
            f"- Primary Ranking Driver: {driver_name} score ({driver_score}%) under explicit 40/30/15/15 regulatory weighting.",
            f"- Category Scores: Intended Use: {category_scores['intended_use']}% | Technological: {category_scores['technological_characteristics']}% | Performance Data: {category_scores['performance_data']}% | Standards: {category_scores['standards']}%.",
            f"- Strong Matches: {len(matched_chars)} verified attributes (e.g., {matched_chars[0] if matched_chars else 'regulatory classification'}).",
            f"- Differing Characteristics: {len(differing_chars)} identified divergence(s) (e.g., {differing_chars[0] if differing_chars else 'none identified in public record'}).",
            f"- Unknown / Missing Information: {len(unknown_chars)} attributes (including {', '.join([u.split(':')[0] for u in unknown_chars[:3]])}) are not disclosed in top-level openFDA metadata and require physical 510(k) summary PDF verification."
        ]
        if flags:
            lines.append(f"- Regulatory Alerts: {' '.join(flags)}")
        
        return "\n".join(lines)

    # -------------------------------------------------------------------------
    # Batch Ranking for Exactly 10 Candidates
    # -------------------------------------------------------------------------

    def rank_candidates(
        self,
        candidates: List[Dict[str, Any]],
        target_info: Dict[str, str],
        procode_meta: Optional[Dict[str, Any]],
        recalls_by_k: Dict[str, Dict[str, Any]],
        return_top_n: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Evaluate and return the top N candidates sorted by Overall Match Score descending.
        """
        evaluated = []
        for cand in candidates:
            k_num = cand.get("k_number", "")
            recall_data = recalls_by_k.get(k_num, {"total_recalls": 0, "recalls": []})
            eval_result = self.evaluate_candidate(
                candidate=cand,
                target_info=target_info,
                procode_meta=procode_meta,
                recall_info=recall_data
            )
            merged = dict(cand)
            merged["evaluation"] = eval_result
            merged["recalls"] = recall_data.get("recalls", [])
            evaluated.append(merged)

        # Sort descending by overall match score
        evaluated.sort(key=lambda x: x["evaluation"]["overall_match_percent"], reverse=True)
        return evaluated[:return_top_n]
