"""
predicate_search.py - Main Entrypoint for 510(k) Predicate Search & Ranking Agent.

Automates the discovery and evaluation of FDA 510(k) predicate devices:
1. Product Code & Regulatory Classification Lookup (openFDA)
2. 510(k) Clearance Retrieval (openFDA)
3. Recall and Adverse Safety Screening (openFDA)
4. Regulatory Category Scoring across 4 Categories:
   - Category A: Intended Use / Indications for Use (40%)
   - Category B: Technological Characteristics (30%)
   - Category C: Performance Data (15%)
   - Category D: Standards (15%)
5. Strict handling of UNKNOWN information (never penalized as mismatch)
6. Returns Top 10 Candidates categorized into Strong / Moderate / Weak Match
7. Grounded explanation for every candidate based strictly on FDA records
8. Substantial Equivalence (SE) Gap Analysis & Standards Identification
"""

import argparse
import json
import os
import sys
from typing import Dict, Any, List

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv

# Load local .env if present
load_dotenv()

from fda_client import FDAClient
from ranker import PredicateRanker, DEFAULT_CATEGORY_WEIGHTS, DEFAULT_MATCH_THRESHOLDS, REGULATORY_DISCLAIMER
from llm_evaluator import LLMEvaluator

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.markdown import Markdown
    from rich.text import Text
    RICH_AVAILABLE = True
    console = Console()
except ImportError:
    RICH_AVAILABLE = False
    console = None


def print_header(title: str):
    if RICH_AVAILABLE:
        console.print(Panel(f"[bold cyan]{title}[/bold cyan]", border_style="cyan"))
    else:
        print(f"\n{'='*70}\n{title}\n{'='*70}")


def print_disclaimer():
    disclaimer_text = (
        "DECISION-SUPPORT NOTICE: This system is a regulatory research decision-support tool. "
        "Match scores represent factual similarity and regulatory relevance from public FDA records "
        "to assist human specialists. Scores DO NOT indicate probability of FDA clearance or proof "
        "of Substantial Equivalence under 21 CFR 807."
    )
    if RICH_AVAILABLE:
        console.print(Panel(f"[italic yellow]{disclaimer_text}[/italic yellow]", border_style="yellow", title="[bold]Regulatory Notice[/bold]"))
    else:
        print(f"\n[!] {disclaimer_text}\n")


def run_predicate_search(
    device_name: str,
    intended_use: str,
    technology: str,
    procode: str = "",
    weights: Dict[str, float] = None,
    thresholds: Dict[str, float] = None,
    limit: int = 30,
    top_n: int = 10,
    output_file: str = "predicate_report.json"
) -> Dict[str, Any]:
    """Run the complete 510(k) predicate search and ranking pipeline."""

    client = FDAClient()
    ranker = PredicateRanker(weights=weights, thresholds=thresholds)
    evaluator = LLMEvaluator()

    print_header(f"FDA 510(k) Predicate Discovery Agent: {device_name}")
    print_disclaimer()

    # Display Configuration & Weights
    config = ranker.get_configuration()
    print("[*] Active Scoring Configuration:")
    print(f"    - Category Weights: Intended Use: {config['weight_percentages']['intended_use']} | "
          f"Technological: {config['weight_percentages']['technological_characteristics']} | "
          f"Performance Data: {config['weight_percentages']['performance_data']} | "
          f"Standards: {config['weight_percentages']['standards']}")
    print(f"    - Match Thresholds: Strong Match >= {config['thresholds']['strong']}% | "
          f"Moderate Match >= {config['thresholds']['moderate']}% | "
          f"Weak Match < {config['thresholds']['moderate']}%\n")

    # --- STEP 1: Classification & Product Code Discovery ---
    selected_procode = procode.upper().strip() if procode else ""
    procode_meta = None
    classifications = []

    if not selected_procode:
        print(f"[*] Step 1: Querying FDA Classification database for '{device_name}'...")
        classifications = client.search_classifications(device_name, limit=5)
        if not classifications:
            # Fallback to key nouns
            words = [w for w in device_name.split() if len(w) > 4]
            if words:
                classifications = client.search_classifications(words[0], limit=5)

        if classifications:
            procode_meta = classifications[0]
            selected_procode = procode_meta["product_code"]
            print(f"[+] Identified primary Product Code: {selected_procode} ({procode_meta['device_name']})")
            print(f"    - Device Class: Class {procode_meta.get('device_class', 'II')}")
            print(f"    - Regulation: 21 CFR {procode_meta.get('regulation_number', 'N/A')}")
            print(f"    - Medical Specialty: {procode_meta.get('medical_specialty', 'N/A')}")
            if procode_meta.get("definition"):
                print(f"    - Statutory Definition: {procode_meta['definition']}")
        else:
            print("[!] Could not auto-detect Product Code. Defaulting to keyword search across 510(k)s.")
    else:
        print(f"[+] Using user-specified Product Code: {selected_procode}")
        procode_meta = client.get_classification_by_procode(selected_procode)
        if procode_meta:
            print(f"    - Device Classification: {procode_meta.get('device_name')}")
            print(f"    - Regulation: 21 CFR {procode_meta.get('regulation_number', 'N/A')}")

    # --- STEP 2: Retrieve Cleared 510(k) Devices ---
    print(f"\n[*] Step 2: Retrieving cleared 510(k) devices from openFDA...")
    candidates = client.search_510k_clearances(
        product_code=selected_procode if selected_procode else None,
        keywords=device_name if not selected_procode else None,
        limit=max(limit, top_n * 2)
    )

    if not candidates:
        print("[!] No 510(k) clearances found matching criteria.")
        return {"status": "no_results_found"}

    print(f"[+] Found {len(candidates)} cleared candidate devices in openFDA.")

    # --- STEP 3: Screen Recalls for Candidates ---
    print(f"\n[*] Step 3: Screening recall history for top {min(len(candidates), top_n + 5)} candidates...")
    recalls_by_k = {}
    for c in candidates[:top_n + 5]:
        k_num = c.get("k_number")
        if k_num:
            recalls_by_k[k_num] = client.check_device_recalls(k_num)

    recalls_found = sum(1 for r in recalls_by_k.values() if r.get("has_recalls"))
    print(f"[+] Recall screening complete. {recalls_found} device(s) have recorded recall events.")

    # --- STEP 4: Category-Level Scoring & Ranking ---
    print(f"\n[*] Step 4: Computing category-level match scores and ranking Top {top_n} candidates...")
    target_info = {
        "name": device_name,
        "intended_use": intended_use,
        "technology": technology,
        "product_code": selected_procode
    }

    ranked_10 = ranker.rank_candidates(
        candidates=candidates,
        target_info=target_info,
        procode_meta=procode_meta,
        recalls_by_k=recalls_by_k,
        return_top_n=top_n
    )

    # Display Top 10 Summary Table
    if RICH_AVAILABLE:
        table = Table(title=f"Top {len(ranked_10)} Candidate Predicate Devices (Ranked by Overall Match %)", border_style="bright_blue")
        table.add_column("Rank", justify="center", style="bold")
        table.add_column("K-Number", style="cyan")
        table.add_column("Match Category", justify="center")
        table.add_column("Overall Match %", justify="center", style="bold green")
        table.add_column("Intended Use (40%)", justify="center")
        table.add_column("Tech (30%)", justify="center")
        table.add_column("Perf (15%)", justify="center")
        table.add_column("Stds (15%)", justify="center")
        table.add_column("Device Name", style="white")
        table.add_column("Applicant", style="magenta")
        table.add_column("Clearance Date", justify="center")
        table.add_column("Recalls", justify="center")

        for idx, cand in enumerate(ranked_10, 1):
            eval_info = cand["evaluation"]
            cat_scores = eval_info["category_scores"]
            match_cat = eval_info["match_category"]
            
            # Category color badge
            if match_cat == "Strong Match":
                cat_badge = "[bold green]Strong Match[/bold green]"
            elif match_cat == "Moderate Match":
                cat_badge = "[bold yellow]Moderate Match[/bold yellow]"
            else:
                cat_badge = "[bold red]Weak Match[/bold red]"

            rec_count = eval_info.get("total_recalls", 0)
            rec_style = "[green]0[/green]" if rec_count == 0 else f"[bold red]{rec_count} ![/bold red]"

            table.add_row(
                str(idx),
                cand.get("k_number", ""),
                cat_badge,
                f"{eval_info.get('overall_match_percent', 0):.1f}%",
                f"{cat_scores.get('intended_use', 0):.1f}%",
                f"{cat_scores.get('technological_characteristics', 0):.1f}%",
                f"{cat_scores.get('performance_data', 0):.1f}%",
                f"{cat_scores.get('standards', 0):.1f}%",
                cand.get("device_name", "")[:30],
                cand.get("applicant", "")[:20],
                cand.get("decision_date", ""),
                rec_style
            )
        console.print(table)
    else:
        print(f"\n--- TOP {len(ranked_10)} CANDIDATE PREDICATE DEVICES ---")
        for idx, cand in enumerate(ranked_10, 1):
            eval_info = cand["evaluation"]
            cat_scores = eval_info["category_scores"]
            print(f"#{idx} | {cand.get('k_number')} | {eval_info.get('match_category')} | Overall: {eval_info.get('overall_match_percent')}%")
            print(f"    Scores: Intended Use: {cat_scores.get('intended_use')}% | Tech: {cat_scores.get('technological_characteristics')}% | Perf: {cat_scores.get('performance_data')}% | Standards: {cat_scores.get('standards')}%")
            print(f"    Device: {cand.get('device_name')} by {cand.get('applicant')} (Cleared {cand.get('decision_date')}) | Recalls: {eval_info.get('total_recalls')}")

    # Display Explanations for all 10 Candidates
    print(f"\n{'='*70}\nDETAILED REGULATORY EXPLANATIONS & SUB-SCORES FOR ALL {len(ranked_10)} CANDIDATES\n{'='*70}")
    for idx, cand in enumerate(ranked_10, 1):
        eval_info = cand["evaluation"]
        sub_scores = eval_info["sub_scores"]
        def format_sub(key: str) -> str:
            item = sub_scores.get(key, {})
            score = item.get("score")
            score_str = f" ({score}%)" if score is not None else ""
            status = item.get("status", "UNKNOWN")
            evidence = item.get("evidence", "")
            return f"{status}{score_str} : {evidence}"

        dim_line = format_sub("dimensions")
        mat_line = format_sub("materials")
        ster_line = format_sub("sterilization")
        op_line = format_sub("operating_principles")
        perf_line = format_sub("performance_characteristics")
        test_line = format_sub("bench_testing")
        std_line = format_sub("iso_standards")

        explanation_body = f"""
**Rank #{idx}: {cand.get('k_number')} -- {cand.get('device_name')}**
- **Applicant:** {cand.get('applicant')} | **Clearance Date:** {cand.get('decision_date')} | **Product Code:** {cand.get('product_code')}
- **Match Category:** {eval_info.get('match_category')} | **Overall Match Score:** {eval_info.get('overall_match_percent')}%
- **Category Scores:**
  * Category A (Intended Use / Indications): {eval_info['category_scores']['intended_use']}%
  * Category B (Technological Characteristics): {eval_info['category_scores']['technological_characteristics']}%
  * Category C (Performance Data): {eval_info['category_scores']['performance_data']}%
  * Category D (Applicable Standards): {eval_info['category_scores']['standards']}%

**Sub-Score Breakdown (Known vs Unknown / Missing):**
- **Dimensions:** {dim_line}
- **Materials:** {mat_line}
- **Sterilization:** {ster_line}
- **Operating Principles:** {op_line}
- **Performance Characteristics:** {perf_line}
- **Testing:** {test_line}
- **Standards:** {std_line}

**Regulatory Rationale & Missing Information:**
{eval_info.get('explanation')}

- **FDA Summary PDF Link:** {cand.get('summary_pdf_url')}
- **FDA Database Record:** {cand.get('fda_database_url')}
"""
        if RICH_AVAILABLE:
            console.print(Panel(Markdown(explanation_body), title=f"[bold]Candidate #{idx}: {cand.get('k_number')} ({eval_info.get('match_category')})[/bold]", border_style="cyan"))
        else:
            print(explanation_body)
            print("-" * 70)

    # --- STEP 5: Substantial Equivalence Gap Analysis for Top Candidate ---
    primary_pred = ranked_10[0]
    ref_preds = ranked_10[1:4]

    print(f"\n[*] Step 5: Generating Substantial Equivalence Gap Analysis for Primary Candidate {primary_pred.get('k_number')}...")
    se_analysis = evaluator.generate_se_gap_analysis(
        target_device=target_info,
        primary_predicate=primary_pred,
        reference_predicates=ref_preds
    )

    if RICH_AVAILABLE:
        console.print(Panel(Markdown(se_analysis["analysis_text"]), title=f"[bold green]{se_analysis['source']}[/bold green]", border_style="green"))
    else:
        print("\n" + se_analysis["analysis_text"])

    # Build full structured report
    report = {
        "regulatory_disclaimer": REGULATORY_DISCLAIMER,
        "scoring_configuration": config,
        "target_device": target_info,
        "primary_product_code": selected_procode,
        "classification_details": procode_meta or {},
        "top_10_candidates": ranked_10,
        "substantial_equivalence_analysis": se_analysis
    }

    # Save to JSON
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[+] Complete Top 10 Predicate Search Report saved to: {output_file}")
    return report


def main():
    parser = argparse.ArgumentParser(description="FDA 510(k) Predicate Search & Regulatory Category Ranking Agent")
    parser.add_argument("--device", type=str, default="", help="Proposed Device Name")
    parser.add_argument("--intended-use", type=str, default="", help="Intended Use / Indications for Use (IFU)")
    parser.add_argument("--technology", type=str, default="", help="Key Technological Characteristics / Mechanism")
    parser.add_argument("--procode", type=str, default="", help="Known 3-letter FDA Product Code (Optional)")
    parser.add_argument("--limit", type=int, default=30, help="Number of 510(k) records to retrieve for screening")
    parser.add_argument("--top", type=int, default=10, help="Number of top candidates to return (Default: 10)")
    parser.add_argument("--output", type=str, default="predicate_report.json", help="Output JSON path")
    parser.add_argument("--test", type=str, default="", choices=["ecg", "trocar", "all"], help="Run existing test cases: 'ecg', 'trocar', or 'all'")

    args = parser.parse_args()

    test_mode = args.test
    if not args.device and not test_mode:
        test_mode = "all"

    if test_mode in ["ecg", "all"]:
        print("\n" + "="*80)
        print("TEST CASE 1: AI-Powered Ambulatory ECG Monitor")
        print("="*80)
        run_predicate_search(
            device_name="Electrocardiograph Software for Arrhythmia Detection",
            intended_use="Detects and classifies atrial fibrillation and other cardiac arrhythmias from single-lead ECG signals recorded by ambulatory patch sensors in adult patients.",
            technology="Microcontroller, photoplethysmography and lead-I electrode sensors, cloud-based machine learning classification neural network, Bluetooth Low Energy (BLE).",
            procode="",
            top_n=args.top,
            output_file="ecg_predicate_report.json"
        )

    if test_mode in ["trocar", "all"]:
        print("\n" + "="*80)
        print("TEST CASE 2: Laparoscopic Trocar and Cannula")
        print("="*80)
        run_predicate_search(
            device_name="Laparoscopic Trocar and Cannula",
            intended_use="Establish a port of entry for endoscopic instruments during minimally invasive abdominal surgery.",
            technology="Radiolucent polycarbonate sleeve, bladeless optical dilating tip, silicone duckbill valve, sterile single-use.",
            procode="",
            top_n=args.top,
            output_file="trocar_predicate_report.json"
        )

    if args.device:
        run_predicate_search(
            device_name=args.device,
            intended_use=args.intended_use,
            technology=args.technology,
            procode=args.procode,
            top_n=args.top,
            output_file=args.output
        )


if __name__ == "__main__":
    main()
