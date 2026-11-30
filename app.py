"""
app.py - Standalone Web Interface for FDA 510(k) Predicate Search & Regulatory Ranking Agent.

Provides an interactive regulatory dashboard for medical device manufacturers:
- Input Device Specs (Intended Use, Technology, Mechanism, Materials)
- Dynamic Category Weights (Intended Use, Tech Characteristics, Performance Data, Standards)
- Configurable Match Thresholds (Strong / Moderate / Weak Match)
- Automated openFDA Classification, 510(k) Retrieval, and Recall Screening
- Detailed Sub-Score Breakdown with strict UNKNOWN handling
- Direct Links to FDA 510(k) Summary PDFs & Database Records
- Export to JSON and CSV (Section 12 eSTAR Comparison Table)
"""

import json
import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from fda_client import FDAClient
from ranker import PredicateRanker, DEFAULT_CATEGORY_WEIGHTS, DEFAULT_MATCH_THRESHOLDS, REGULATORY_DISCLAIMER
from llm_evaluator import LLMEvaluator

# Page setup
st.set_page_config(
    page_title="FDA 510(k) Predicate Discovery Agent",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .disclaimer-box {
        background-color: #FEF3C7;
        border-left: 5px solid #F59E0B;
        padding: 12px 16px;
        border-radius: 4px;
        font-size: 0.88rem;
        color: #92400E;
        margin-bottom: 1.5rem;
    }
    .procode-card {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 1.2rem;
    }
    .badge-strong {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-moderate {
        background-color: #FEF08A;
        color: #854D0E;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-weak {
        background-color: #FEE2E2;
        color: #991B1B;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .subscore-pill-match {
        background-color: #E0F2FE;
        color: #0369A1;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .subscore-pill-mismatch {
        background-color: #FFE4E6;
        color: #BE123C;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .subscore-pill-unknown {
        background-color: #F1F5F9;
        color: #64748B;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# SIDEBAR: Configuration & Scoring Weights
# -----------------------------------------------------------------------------
with st.sidebar:
    st.image("https://img.icons8.com/color/96/medical-heart.png", width=64)
    st.markdown("### **Regulatory Parameters**")
    st.markdown("Configure category weighting & classification thresholds.")

    with st.expander("⚖️ **Category Weights**", expanded=True):
        st.caption("Adjust weight distribution (must sum to 100%):")
        w_iu = st.slider("Intended Use / IFU (%)", min_value=10, max_value=70, value=40, step=5,
                         help="Statutory prerequisite under 21 CFR 807.87(g). Different intended use precludes 510(k).")
        w_tech = st.slider("Technological Characteristics (%)", min_value=10, max_value=60, value=30, step=5,
                           help="Design, materials, dimensions, operating principles under 21 CFR 807.92(a)(6).")
        w_perf = st.slider("Performance Data (%)", min_value=5, max_value=40, value=15, step=5,
                           help="Bench testing, biocompatibility, electrical safety, software validation.")
        w_stds = st.slider("Applicable Standards (%)", min_value=5, max_value=40, value=15, step=5,
                           help="Adherence to recognized consensus standards (ISO, IEC, ASTM).")

        total_weight = w_iu + w_tech + w_perf + w_stds
        if total_weight != 100:
            st.warning(f"Total weights: **{total_weight}%** (Normalized to 100% automatically)")
        else:
            st.success("Weights normalized: 100%")

    with st.expander("🎯 **Match Categorization Thresholds**", expanded=False):
        th_strong = st.slider("Strong Match Threshold (%)", min_value=60, max_value=90, value=75, step=5)
        th_mod = st.slider("Moderate Match Threshold (%)", min_value=30, max_value=60, value=50, step=5)

    with st.expander("🔑 **API Keys (Optional)**", expanded=False):
        fda_key = st.text_input("openFDA API Key", value=os.environ.get("FDA_API_KEY", ""), type="password",
                                help="Free key at open.fda.gov raises limit from 1,000 to 120,000 req/day.")
        gemini_key = st.text_input("Gemini API Key", value=os.environ.get("GEMINI_API_KEY", ""), type="password",
                                   help="Enables AI narrative Section 12 SE comparison and gap analysis.")

    st.markdown("---")
    st.caption("**FDA 510(k) Predicate Decision-Support Agent v2.0**")
    st.caption("Powered by openFDA Device APIs & Google Gemini")

# Normalized weights dict
weights_dict = {
    "intended_use": w_iu / total_weight,
    "technological_characteristics": w_tech / total_weight,
    "performance_data": w_perf / total_weight,
    "standards": w_stds / total_weight
}
thresholds_dict = {
    "strong": float(th_strong),
    "moderate": float(th_mod)
}

# -----------------------------------------------------------------------------
# MAIN APP HEADER & NOTICE
# -----------------------------------------------------------------------------
st.markdown('<div class="main-header">FDA 510(k) Predicate Discovery Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">'
    'Automated regulatory search, category-level substantial equivalence (SE) scoring, and recall due diligence.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="disclaimer-box"><b>Regulatory Notice:</b> {REGULATORY_DISCLAIMER}</div>',
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# DEMO PRESET BUTTONS
# -----------------------------------------------------------------------------
col_demo1, col_demo2, col_demo3 = st.columns([1, 1, 3])

if "device_name_val" not in st.session_state:
    st.session_state.device_name_val = ""
if "intended_use_val" not in st.session_state:
    st.session_state.intended_use_val = ""
if "technology_val" not in st.session_state:
    st.session_state.technology_val = ""
if "procode_val" not in st.session_state:
    st.session_state.procode_val = ""

with col_demo1:
    if st.button("⚡ Demo: AI ECG Monitor", use_container_width=True):
        st.session_state.device_name_val = "Electrocardiograph Software for Arrhythmia Detection"
        st.session_state.intended_use_val = "Detects and classifies atrial fibrillation and other cardiac arrhythmias from single-lead ECG signals recorded by ambulatory patch sensors in adult patients."
        st.session_state.technology_val = "Microcontroller, photoplethysmography and lead-I electrode sensors, cloud-based machine learning classification neural network, Bluetooth Low Energy (BLE)."
        st.session_state.procode_val = ""

with col_demo2:
    if st.button("⚡ Demo: Laparoscopic Trocar", use_container_width=True):
        st.session_state.device_name_val = "Laparoscopic Trocar and Cannula"
        st.session_state.intended_use_val = "Establish a port of entry for endoscopic instruments during minimally invasive abdominal surgery."
        st.session_state.technology_val = "Radiolucent polycarbonate sleeve, bladeless optical dilating tip, silicone duckbill valve, sterile single-use."
        st.session_state.procode_val = ""

with col_demo3:
    if st.button("🔄 Clear Form"):
        st.session_state.device_name_val = ""
        st.session_state.intended_use_val = ""
        st.session_state.technology_val = ""
        st.session_state.procode_val = ""

# -----------------------------------------------------------------------------
# DEVICE SPECIFICATION FORM
# -----------------------------------------------------------------------------
with st.form("predicate_search_form"):
    col1, col2 = st.columns([3, 1])
    with col1:
        device_name = st.text_input(
            "Proposed Medical Device Name *",
            value=st.session_state.device_name_val,
            placeholder="e.g., Continuous Glucose Monitor with Predictive Alerts"
        )
    with col2:
        procode_input = st.text_input(
            "FDA Product Code (Optional)",
            value=st.session_state.procode_val,
            placeholder="e.g., OTJ, MWJ, DPS",
            help="Leave blank to auto-detect from the FDA Classification database."
        )

    intended_use = st.text_area(
        "Intended Use / Indications for Use (IFU) *",
        value=st.session_state.intended_use_val,
        placeholder="Describe the clinical condition, patient population, anatomical site, and diagnostic/therapeutic purpose...",
        height=90
    )

    technology = st.text_area(
        "Key Technological Characteristics & Mechanism of Action *",
        value=st.session_state.technology_val,
        placeholder="Detail operating principles, patient-contacting materials, dimensions, sterilization method, software/AI, energy sources...",
        height=90
    )

    submit_btn = st.form_submit_button("🔍 Search & Evaluate Predicates", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# EXECUTION & RESULTS RENDERING
# -----------------------------------------------------------------------------
if submit_btn:
    if not device_name.strip() or not intended_use.strip():
        st.error("Please provide at least a Device Name and Intended Use to evaluate predicates.")
    else:
        client = FDAClient(api_key=fda_key if fda_key else None)
        ranker = PredicateRanker(weights=weights_dict, thresholds=thresholds_dict)
        evaluator = LLMEvaluator(api_key=gemini_key if gemini_key else None)

        with st.spinner("Querying openFDA Device Classification & 510(k) Premarket Notifications..."):
            # Step 1: Product Code Discovery
            selected_procode = procode_input.upper().strip() if procode_input else ""
            procode_meta = None
            if not selected_procode:
                classifications = client.search_classifications(device_name, limit=5)
                if not classifications:
                    words = [w for w in device_name.split() if len(w) > 4]
                    if words:
                        classifications = client.search_classifications(words[0], limit=5)
                if classifications:
                    procode_meta = classifications[0]
                    selected_procode = procode_meta["product_code"]
            else:
                procode_meta = client.get_classification_by_procode(selected_procode)

            # Step 2: Fetch 510(k)s
            candidates = client.search_510k_clearances(
                product_code=selected_procode if selected_procode else None,
                keywords=device_name if not selected_procode else None,
                limit=30
            )

        if not candidates:
            st.error(f"No 510(k) clearances found in openFDA for Product Code '{selected_procode}' or keywords.")
        else:
            # Step 3: Screen recalls
            with st.spinner(f"Screening FDA Recall Database for candidate 510(k)s..."):
                recalls_by_k = {}
                for c in candidates[:15]:
                    k_num = c.get("k_number")
                    if k_num:
                        recalls_by_k[k_num] = client.check_device_recalls(k_num)

            # Step 4: Rank Top 10 Candidates
            target_info = {
                "name": device_name,
                "intended_use": intended_use,
                "technology": technology,
                "product_code": selected_procode
            }

            top_10 = ranker.rank_candidates(
                candidates=candidates,
                target_info=target_info,
                procode_meta=procode_meta,
                recalls_by_k=recalls_by_k,
                return_top_n=10
            )

            # --- DISPLAY STATUTORY CLASSIFICATION CARD ---
            st.markdown("---")
            if procode_meta:
                st.markdown(f"""
                <div class="procode-card">
                    <h4 style="margin: 0; color: #166534;">🏛️ FDA Classification: {procode_meta.get('device_name', 'Medical Device')}</h4>
                    <p style="margin: 4px 0 0 0; color: #15803D; font-size: 0.95rem;">
                        <b>Product Code:</b> {selected_procode} &nbsp;|&nbsp; 
                        <b>Regulation:</b> 21 CFR {procode_meta.get('regulation_number', 'N/A')} &nbsp;|&nbsp; 
                        <b>Device Class:</b> Class {procode_meta.get('device_class', 'II')} &nbsp;|&nbsp; 
                        <b>Panel:</b> {procode_meta.get('medical_specialty', 'N/A')}
                    </p>
                    <p style="margin: 6px 0 0 0; color: #374151; font-size: 0.88rem; font-style: italic;">
                        "{procode_meta.get('definition', 'Standard statutory classification for this medical device code.')}"
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # --- METRICS BAR ---
            col_m1, col_m2, col_m3, col_m4 = st.columns(4)
            with col_m1:
                st.metric("Top Candidates Returned", len(top_10))
            with col_m2:
                top_score = top_10[0]["evaluation"]["overall_match_percent"]
                st.metric("Highest Overall Match", f"{top_score:.1f}%")
            with col_m3:
                strong_count = sum(1 for c in top_10 if c["evaluation"]["match_category"] == "Strong Match")
                st.metric("Strong Match Candidates", f"{strong_count} / {len(top_10)}")
            with col_m4:
                recalls_count = sum(1 for c in top_10 if c["evaluation"]["total_recalls"] > 0)
                st.metric("Candidates with Recalls", recalls_count, delta_color="inverse")

            # --- TOP 10 SUMMARY TABLE ---
            st.markdown("### **Top 10 Candidate Predicate Devices**")
            table_rows = []
            for idx, c in enumerate(top_10, 1):
                ev = c["evaluation"]
                cs = ev["category_scores"]
                table_rows.append({
                    "Rank": idx,
                    "510(k) Number": c.get("k_number"),
                    "Match Tier": ev.get("match_category"),
                    "Overall Match %": f"{ev.get('overall_match_percent'):.1f}%",
                    "Intended Use (40%)": f"{cs.get('intended_use'):.1f}%",
                    "Tech Characteristics (30%)": f"{cs.get('technological_characteristics'):.1f}%",
                    "Performance Data (15%)": f"{cs.get('performance_data'):.1f}%",
                    "Standards (15%)": f"{cs.get('standards'):.1f}%",
                    "Device Trade Name": c.get("device_name"),
                    "Applicant / Sponsor": c.get("applicant"),
                    "Clearance Date": c.get("decision_date"),
                    "Recalls": ev.get("total_recalls")
                })
            df_summary = pd.DataFrame(table_rows)
            st.dataframe(df_summary, use_container_width=True, hide_index=True)

            # --- DETAILED CANDIDATE AUDIT CARDS ---
            st.markdown("### **Detailed Predicate Audit & Sub-Score Analysis**")
            st.caption("Expand any candidate to review category scores, sub-scores, and missing/unknown attributes.")

            for idx, cand in enumerate(top_10, 1):
                eval_info = cand["evaluation"]
                cat_scores = eval_info["category_scores"]
                sub_scores = eval_info["sub_scores"]
                k_num = cand.get("k_number")
                match_cat = eval_info.get("match_category")
                ov_score = eval_info.get("overall_match_percent")

                badge_class = "badge-strong" if match_cat == "Strong Match" else ("badge-moderate" if match_cat == "Moderate Match" else "badge-weak")

                with st.expander(f"#{idx} | {k_num} — {cand.get('device_name')} ({ov_score}% | {match_cat})", expanded=(idx <= 2)):
                    col_det1, col_det2 = st.columns([2, 1])

                    with col_det1:
                        st.markdown(f"""
                        **Applicant / Sponsor:** {cand.get('applicant')} &nbsp;|&nbsp; 
                        **Clearance Date:** {cand.get('decision_date')} &nbsp;|&nbsp; 
                        **Clearance Type:** {cand.get('clearance_type')} &nbsp;|&nbsp; 
                        **Product Code:** `{cand.get('product_code')}`
                        """)

                        # Category Scores Progress
                        st.markdown("##### Category Match Scores:")
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Intended Use", f"{cat_scores['intended_use']:.1f}%")
                        c2.metric("Technological", f"{cat_scores['technological_characteristics']:.1f}%")
                        c3.metric("Performance", f"{cat_scores['performance_data']:.1f}%")
                        c4.metric("Standards", f"{cat_scores['standards']:.1f}%")

                        st.markdown("##### Detailed Sub-Scores (Known vs Unknown / Missing):")
                        
                        def render_sub_row(label, key):
                            sub = sub_scores.get(key, {})
                            status = sub.get("status", "UNKNOWN")
                            score = sub.get("score")
                            score_text = f" ({score:.1f}%)" if score is not None else ""
                            evidence = sub.get("evidence", "")

                            if status == "MATCH":
                                pill = f'<span class="subscore-pill-match">MATCH{score_text}</span>'
                            elif status == "MISMATCH":
                                pill = f'<span class="subscore-pill-mismatch">MISMATCH{score_text}</span>'
                            else:
                                pill = '<span class="subscore-pill-unknown">UNKNOWN / NOT IN METADATA</span>'
                            
                            st.markdown(f"- **{label}:** {pill} &nbsp; {evidence}", unsafe_allow_html=True)

                        render_sub_row("Dimensions & Size", "dimensions")
                        render_sub_row("Materials & Formulation", "materials")
                        render_sub_row("Sterilization Method", "sterilization")
                        render_sub_row("Operating Principles", "operating_principles")
                        render_sub_row("Performance Characteristics", "performance_characteristics")
                        render_sub_row("Bench Testing", "bench_testing")
                        render_sub_row("Consensus Standards", "iso_standards")

                        st.markdown("##### Regulatory Explanation & Audit Notes:")
                        st.info(eval_info.get("explanation"))

                        if eval_info.get("flags"):
                            for flag in eval_info.get("flags"):
                                st.warning(f"⚠️ {flag}")

                    with col_det2:
                        st.markdown("##### Regulatory Verification Links:")
                        st.link_button(
                            "📄 Open FDA 510(k) Summary PDF",
                            cand.get("summary_pdf_url"),
                            use_container_width=True
                        )
                        st.link_button(
                            "🌐 Open FDA Database Record",
                            cand.get("fda_database_url"),
                            use_container_width=True
                        )

                        st.markdown("##### Audit Checklist:")
                        st.checkbox("Verify IFU against Section 4", key=f"ifu_{k_num}")
                        st.checkbox("Confirm material biocompatibility", key=f"mat_{k_num}")
                        st.checkbox("Check bench test protocols", key=f"bench_{k_num}")

            # --- SUBSTANTIAL EQUIVALENCE GAP ANALYSIS FOR PRIMARY CANDIDATE ---
            st.markdown("---")
            st.markdown("### 📋 **Substantial Equivalence (SE) Feasibility Assessment**")
            primary_pred = top_10[0]
            ref_preds = top_10[1:4]

            with st.spinner(f"Synthesizing FDA Substantial Equivalence analysis for Primary Predicate {primary_pred.get('k_number')}..."):
                se_analysis = evaluator.generate_se_gap_analysis(
                    target_device=target_info,
                    primary_predicate=primary_pred,
                    reference_predicates=ref_preds
                )

            st.markdown(se_analysis["analysis_text"])

            # --- EXPORT REPORT ---
            st.markdown("---")
            st.markdown("### 💾 **Export Regulatory Dossier**")
            col_exp1, col_exp2 = st.columns(2)

            full_report = {
                "regulatory_disclaimer": REGULATORY_DISCLAIMER,
                "scoring_configuration": ranker.get_configuration(),
                "target_device": target_info,
                "classification_details": procode_meta or {},
                "top_10_candidates": top_10,
                "substantial_equivalence_analysis": se_analysis
            }
            json_str = json.dumps(full_report, indent=2)

            with col_exp1:
                st.download_button(
                    label="📥 Download Full JSON Dossier",
                    data=json_str,
                    file_name=f"{selected_procode}_predicate_dossier.json",
                    mime="application/json",
                    use_container_width=True
                )

            with col_exp2:
                csv_data = df_summary.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Section 12 SE Comparison Table (CSV)",
                    data=csv_data,
                    file_name=f"{selected_procode}_section12_predicates.csv",
                    mime="text/csv",
                    use_container_width=True
                )
