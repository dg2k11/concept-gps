# ConceptGPS

**Stanford CS221 (Autumn 2026) — Impact Track Final Project**  
**Author:** Deepti Gupta (`dgupta13`)  
**Repository:** https://github.com/dg2k11/concept-gps  
**Live App:** `<update after Streamlit Community Cloud deploy>`

## What ConceptGPS Does

ConceptGPS turns a book chapter PDF, public article URL, or pasted reading into an interactive, source-verified **Prerequisite Concept Map** with:

1. **Source-Grounded Concept DAG (`graph_builder.py`, `ingest.py`):** Extracts 8–12 atomic concepts and directed prerequisite links using Gemini structured outputs (`gemini-2.5-flash` default, plus `gemini-3.1-flash-lite` and `gemini-3.8-flash`), checks every verbatim source quote deterministically against the raw document, and guarantees an acyclic graph by dropping the weakest back-edge in any cycle.
2. **Exact Bayesian Network Mastery Tracking (`cs221_engine.py`):** Models prerequisite dependencies with a Noisy-AND conditional probability table, user self-ratings as noisy evidence, and MCQ quiz answers with a BKT slip/guess likelihood. Exact $2^N$ inference ($N \le 15$, with Markov-blanket Gibbs sampling fallback) handles both forward damping and backward diagnostic propagation.
3. **Active Information-Gain Quiz Selection (`cs221_engine.py`):** Ranks unanswered diagnostic questions by exact relevance-weighted Expected Information Gain across the entire DAG.
4. **Budgeted Prerequisite-Closed Reading Path (`cs221_engine.py`):** Runs Branch-and-Bound search with an admissible fractional-knapsack upper bound to maximize expected learning gain inside the reader's time budget with zero skipped prerequisites, benchmarked live against linear document order and greedy-without-prerequisites baselines.
5. **Interactive Zero-CDN SVG Map & Built-In Study Capture (`viz.py`, `study_store.py`, `app.py`):** Renders a hierarchical color-coded SVG concept map with hover/click source-quote inspection, captures anonymized participant study submissions (with voluntary CS194H-style consent and zero login) into SQLite plus optional private GitHub Gist / webhook backup, and provides a passcode-protected Researcher Dashboard with 1-click combined CSV export.

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-gemini-api-key"   # optional for built-in Sample Demo
streamlit run app.py
```

## Verification Tests

Run the unit and $2^N$ brute-force optimality suite (tests forward/backward Bayesian updates, active EIG ranking, deterministic quote grounding, cycle breaking, SVG rendering, and 30/30 exact matches on random DAGs):

```bash
python3 test_engine.py
```

## Deploy on Streamlit Community Cloud

1. Open `https://share.streamlit.io/deploy?repository=dg2k11/concept-gps&branch=main&mainModule=app.py`.
2. In **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ```
3. Click **Deploy**.

## File Authorship Disclosure (CS221 Impact Track)

Per the [CS221 Impact Track Guidelines](https://stanford-cs221.github.io/autumn2026/project-impact.html), AI coding tools are permitted in this track. File breakdown:

| File | Purpose | Authorship |
| :--- | :--- | :--- |
| `models.py` | Pydantic schemas for concepts, prerequisite edges, and diagnostic questions | AI-assisted scaffold, reviewed by author |
| `ingest.py` | PDF (`pymupdf`), web URL (`BeautifulSoup`), and pasted-text parser | AI-assisted scaffold, reviewed by author |
| `graph_builder.py` | Gemini structured extraction, deterministic quote verifier, cycle breaker, sample demo | AI-assisted implementation, tested live and tuned by author |
| `cs221_engine.py` | Exact Noisy-AND Bayes Net inference, Gibbs fallback, EIG selector, Branch-and-Bound planner | AI-assisted implementation, verified via `test_engine.py` oracle tests |
| `viz.py` | Zero-CDN interactive SVG hierarchical DAG renderer and quote inspector | AI-assisted implementation, visually QA'd by author |
| `study_store.py` | Anonymized participant response persistence (SQLite + optional private GitHub Gist / webhook sync) | AI-assisted implementation, verified via `test_engine.py` |
| `app.py` | Streamlit interface, interactive calibration, guided reading path, feedback capture, Researcher Dashboard | AI-assisted implementation, iterated from user-study feedback |
| `test_engine.py` | Unit tests and $2^N$ brute-force optimality checks | AI-assisted test suite, executed by author |
| `.streamlit/config.toml` | Streamlit theme and upload limit configuration | AI-assisted config |
