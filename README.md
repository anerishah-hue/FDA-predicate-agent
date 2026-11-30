# FDA 510(k) Predicate Search & Ranking Agent

A regulatory-grade agent designed to automate the search and substantial equivalence (SE) evaluation of FDA 510(k) predicate devices for medical device manufacturers.

## Features

1. **Automated Product Code Discovery**: Queries the FDA Medical Device Classification database (`/device/classification.json`) to identify the candidate 3-letter Product Code, 21 CFR Regulation Number, and Device Class (I, II, III).
2. **Clearance Retrieval via openFDA**: Searches cleared 510(k) devices (`/device/510k.json`) filtering for Substantially Equivalent (`SESE`) status and sorting by recency.
3. **Safety & Recall Screening**: Cross-references FDA Medical Device Recalls (`/device/recall.json`) to identify past recalls and flag Class I recalls (death/serious injury risk) on prospective predicates.
4. **Regulatory Scoring & Role Classification**: Scores candidates (0–100) using FDA-specific criteria (Product Code alignment, recency decay, keyword overlap, and recall penalties) and assigns roles (*Primary Predicate*, *Reference Device*, etc.).
5. **Substantial Equivalence (SE) Gap Analysis**: Leverages Google Gemini to draft an initial SE comparison against the primary predicate and identifies required non-clinical bench testing standards (ISO 10993, IEC 60601-1, IEC 62304, etc.).

## Quick Start

### 1. Run Automated Test Scenario
```powershell
.\.venv\Scripts\python.exe predicate_search.py --test
```

### 2. Search for a Specific Medical Device
```powershell
.\.venv\Scripts\python.exe predicate_search.py `
  --device "Continuous Glucose Monitor with Trend Prediction" `
  --intended-use "Continuous monitoring of interstitial fluid glucose levels in adults with diabetes mellitus." `
  --technology "Subcutaneous enzymatic sensor, Bluetooth transmitter, smartphone mobile application with predictive trend alerts."
```

### 3. Optional: Set API Keys
Copy `.env.example` to `.env` to enable:
- `GEMINI_API_KEY`: Generates AI narrative SE comparison tables and gap analysis.
- `FDA_API_KEY`: Increases daily rate limit from 1,000 to 120,000 requests.
