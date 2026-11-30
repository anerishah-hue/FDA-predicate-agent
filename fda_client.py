"""
fda_client.py - openFDA API Client for 510(k) Predicate Search and Safety Screening.
Connects to FDA's public APIs for Medical Device Classification, 510(k) Premarket Notifications,
and Medical Device Recalls.
"""

import os
import time
import urllib.parse
from typing import Dict, List, Optional, Any
import requests

OPENFDA_BASE_URL = "https://api.fda.gov"


class FDAClient:
    """Client for interacting with openFDA medical device endpoints."""

    def __init__(self, api_key: Optional[str] = None):
        # Read API key from parameter or environment
        self.api_key = api_key or os.environ.get("FDA_API_KEY")
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "FDA-Predicate-Agent/2.0 (MedTech Regulatory Research Decision Support)"
        })
        self.last_request_time = 0.0

    def _rate_limit(self):
        """Ensure we do not exceed openFDA's limit (240 req/min)."""
        elapsed = time.time() - self.last_request_time
        # Min interval ~0.26 seconds without key, 0.1s with key
        min_interval = 0.26 if not self.api_key else 0.1
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
        self.last_request_time = time.time()

    def _get(self, endpoint: str, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        self._rate_limit()
        url = f"{OPENFDA_BASE_URL}{endpoint}"
        req_params = dict(params)
        if self.api_key:
            req_params["api_key"] = self.api_key

        try:
            response = self.session.get(url, params=req_params, timeout=15)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 404:
                # 404 in openFDA means no results found for query
                return {"results": [], "meta": {"results": {"total": 0}}}
            elif response.status_code == 429:
                print("[Warning] openFDA rate limit reached. Waiting 3 seconds...")
                time.sleep(3)
                return self._get(endpoint, params)
            else:
                print(f"[openFDA API Error] HTTP {response.status_code}: {response.text[:200]}")
                return None
        except requests.RequestException as e:
            print(f"[openFDA Network Error] {e}")
            return None

    def search_classifications(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search FDA Product Classification database to identify the 3-letter Product Code (ProCode),
        Regulation Number, Device Class (I, II, III), and statutory definition.
        """
        clean_query = query.strip().replace('"', '')
        search_expr = f'device_name:"{clean_query}"'
        res = self._get("/device/classification.json", {"search": search_expr, "limit": limit})
        
        # If no direct match, try token search across device_name
        if not res or not res.get("results"):
            tokens = [t for t in clean_query.split() if len(t) > 3]
            if tokens:
                search_expr = " AND ".join(f'device_name:"{t}"' for t in tokens[:3])
                res = self._get("/device/classification.json", {"search": search_expr, "limit": limit})

        results = []
        if res and "results" in res:
            for item in res["results"]:
                results.append({
                    "product_code": item.get("product_code", ""),
                    "device_name": item.get("device_name", ""),
                    "device_class": item.get("device_class", ""),
                    "regulation_number": item.get("regulation_number", ""),
                    "medical_specialty": item.get("medical_specialty_description", ""),
                    "review_panel": item.get("review_panel", ""),
                    "definition": item.get("definition", ""),
                    "implant_flag": item.get("implant_flag", "N"),
                    "life_sustain_support_flag": item.get("life_sustain_support_flag", "N"),
                    "gmp_exempt_flag": item.get("gmp_exempt_flag", "N"),
                    "submission_type_id": item.get("submission_type_id", "")
                })
        return results

    def get_classification_by_procode(self, product_code: str) -> Optional[Dict[str, Any]]:
        """Fetch full regulatory classification definition for a specific product code."""
        if not product_code:
            return None
        pc = product_code.strip().upper()
        res = self._get("/device/classification.json", {"search": f'product_code:"{pc}"', "limit": 1})
        if res and res.get("results"):
            item = res["results"][0]
            return {
                "product_code": item.get("product_code", pc),
                "device_name": item.get("device_name", ""),
                "device_class": item.get("device_class", ""),
                "regulation_number": item.get("regulation_number", ""),
                "medical_specialty": item.get("medical_specialty_description", ""),
                "review_panel": item.get("review_panel", ""),
                "definition": item.get("definition", ""),
                "implant_flag": item.get("implant_flag", "N"),
                "life_sustain_support_flag": item.get("life_sustain_support_flag", "N"),
                "gmp_exempt_flag": item.get("gmp_exempt_flag", "N")
            }
        return None

    def search_510k_clearances(
        self,
        product_code: Optional[str] = None,
        keywords: Optional[str] = None,
        limit: int = 30
    ) -> List[Dict[str, Any]]:
        """
        Search cleared 510(k) devices. Filters for Substantially Equivalent (decision_code: SESE).
        Sorts by decision date descending to prioritize recent clearances.
        """
        search_terms = ['decision_code:"SESE"']
        if product_code:
            search_terms.append(f'product_code:"{product_code.strip().upper()}"')
        if keywords:
            clean_kw = keywords.strip().replace('"', '')
            search_terms.append(f'device_name:"{clean_kw}"')

        search_query = " AND ".join(search_terms)
        params = {
            "search": search_query,
            "sort": "decision_date:desc",
            "limit": limit
        }

        res = self._get("/device/510k.json", params)
        if not res or not res.get("results"):
            # Fallback if combined query was too restrictive: query by product_code alone
            if product_code and keywords:
                fallback_params = {
                    "search": f'product_code:"{product_code.strip().upper()}" AND decision_code:"SESE"',
                    "sort": "decision_date:desc",
                    "limit": limit
                }
                res = self._get("/device/510k.json", fallback_params)

        results = []
        if res and "results" in res:
            for item in res["results"]:
                k_num = item.get("k_number", "")
                openfda_block = item.get("openfda", {})
                fda_web_url = f"https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm?ID={k_num}"
                summary_pdf_url = self._construct_summary_pdf_url(k_num)

                results.append({
                    "k_number": k_num,
                    "device_name": item.get("device_name", ""),
                    "applicant": item.get("applicant", ""),
                    "decision_date": item.get("decision_date", ""),
                    "product_code": item.get("product_code", ""),
                    "regulation_number": item.get("regulation_number", ""),
                    "clearance_type": item.get("clearance_type", "Traditional"),
                    "statement_or_summary": item.get("statement_or_summary", ""),
                    "advisory_committee_description": item.get("advisory_committee_description", ""),
                    "expedited_review_flag": item.get("expedited_review_flag", ""),
                    "openfda_device_name": openfda_block.get("device_name", ""),
                    "openfda_medical_specialty": openfda_block.get("medical_specialty_description", ""),
                    "openfda_regulation_number": openfda_block.get("regulation_number", ""),
                    "openfda_device_class": openfda_block.get("device_class", ""),
                    "fda_database_url": fda_web_url,
                    "summary_pdf_url": summary_pdf_url
                })
        return results

    def check_device_recalls(self, k_number: str) -> Dict[str, Any]:
        """
        Screen the FDA Medical Device Recall database for a specific 510(k) number.
        Returns recall count and risk classifications.
        """
        if not k_number:
            return {"total_recalls": 0, "recalls": []}

        search_query = f'k_numbers:"{k_number}"'
        res = self._get("/device/recall.json", {"search": search_query, "limit": 10})

        recalls = []
        if res and "results" in res:
            for r in res["results"]:
                recalls.append({
                    "res_event_number": r.get("res_event_number", ""),
                    "product_code": r.get("product_code", ""),
                    "recall_class": r.get("product_res_number", ""), # e.g. Class II
                    "reason_for_recall": r.get("reason_for_recall", ""),
                    "root_cause_description": r.get("root_cause_description", ""),
                    "action": r.get("action", "")
                })

        return {
            "total_recalls": len(recalls),
            "has_recalls": len(recalls) > 0,
            "recalls": recalls
        }

    def _construct_summary_pdf_url(self, k_number: str) -> str:
        """
        Construct the canonical FDA CDRH 510(k) summary PDF link.
        FDA format: https://www.accessdata.fda.gov/cdrh_docs/pdf{YY}/{K_NUMBER}.pdf
        """
        if not k_number or len(k_number) < 3:
            return ""
        year_prefix = k_number[1:3]
        return f"https://www.accessdata.fda.gov/cdrh_docs/pdf{year_prefix}/{k_number}.pdf"
