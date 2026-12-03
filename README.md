# ConceptGPS

**Stanford CS221 (Autumn 2026) — Impact Track Final Project**  
**Author:** Deepti Gupta (`dgupta13`)  
**Repository:** https://github.com/dg2k11/concept-gps  
**Live App:** `<update after Streamlit Community Cloud deploy>`

## What ConceptGPS Does

ConceptGPS turns a PDF (chapters or full books up to 400 pages / 50 MB), public article URL, public YouTube video URL, or pasted text into an interactive, source-verified **Prerequisite Concept Map** with:

1. **Source-Grounded Concept DAG (`graph_builder.py`, `ingest.py`):** Extracts 8–11 atomic concepts and directed prerequisite links using Gemini structured outputs (`gemini-2.5-flash` default). For PDFs, web pages, and pasted text, checks every verbatim quote deterministically against the raw document; for public YouTube videos, uses Gemini native video understanding to extract timestamped concepts, spoken quotes, and clickable YouTube jump links. Guarantees an acyclic graph by dropping the weakest back-edge in any cycle.
2. **Exact Bayesian Network Mastery Tracking (`cs221_engine.py`):** Models prerequisite dependencies with a Noisy-AND conditional probability table, user self-ratings as noisy evidence, and MCQ quiz answers with a BKT slip/guess likelihood. Exact $2^N$ inference ($N \le 15$, with Markov-blanket Gibbs sampling fallback) handles both forward damping and backward diagnostic propagation.
3. **Active Information-Gain Quiz Selection (`cs221_engine.py`):** Ranks unanswered diagnostic questions by exact relevance-weighted Expected Information Gain across the entire DAG.
4. **Budgeted Prerequisite-Closed Reading Path (`cs221_engine.py`):** Runs Branch-and-Bound search with an admissible fractional-knapsack upper bound to maximize expected learning gain inside the reader's time budget with zero skipped prerequisites, displayed in plain English as **Plan Coverage (%)** vs. start-to-finish reading alongside full technical metrics in the "Under the hood" panel.
5. **Interactive Zero-CDN SVG Map & Built-In Study Capture (`viz.py`, `study_store.py`, `app.py`):** Renders a hierarchical color-coded SVG concept map with hover/click source-quote or timestamp inspection, captures anonymized participant study submissions (with voluntary CS194H-style consent, flexible Minutes/Hours baseline estimates up to 500h, and zero login) into SQLite plus optional private GitHub Gist / webhook backup, and keeps all responses hidden from participants inside a private `?admin=1` Researcher Dashboard protected by a server-side `ADMIN_CODE` secret with 1-click CSV export.

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-gemini-api-key"   # optional for built-in Sample Demo
streamlit run app.py
```

## Commands Run for This Project

```bash
# 1. Create environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run full unit, Bayesian propagation, EIG, YouTube helper, and 2^N brute-force oracle checks
python3 test_engine.py

# 3. Launch the interactive Streamlit web app locally
export GEMINI_API_KEY="your-gemini-api-key"
export ADMIN_CODE="your-private-researcher-passcode"
streamlit run app.py --server.port 8501

# 4. Compile the ICLR 2026 Progress Report LaTeX template (after adding author prose)
cd report && pdflatex progress_template.tex && bibtex progress_template && pdflatex progress_template.tex && pdflatex progress_template.tex
```

## Deploy on Streamlit Community Cloud

1. Open `https://share.streamlit.io/deploy?repository=dg2k11/concept-gps&branch=main&mainModule=app.py`.
2. In **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ADMIN_CODE = "your-private-researcher-passcode"
   ```
3. Click **Deploy**. View collected study responses privately at `<your-app-url>/?admin=1`.

## File Authorship Disclosure (CS221 Impact Track)

Per the [CS221 Impact Track Guidelines](https://stanford-cs221.github.io/autumn2026/project-impact.html), AI coding tools are permitted in this track. File breakdown:

| File | Purpose | Authorship |
| :--- | :--- | :--- |
| `models.py` | Pydantic schemas for concepts, prerequisite edges, and diagnostic questions | AI-assisted scaffold, reviewed by author |
| `ingest.py` | PDF (`pymupdf`, up to 400 pages), web URL (`BeautifulSoup`), YouTube URL/timestamp parsing, and pasted-text parser | AI-assisted scaffold, reviewed by author |
| `graph_builder.py` | Gemini structured extraction, deterministic quote verifier, cycle breaker, sample demo | AI-assisted implementation, tested live and tuned by author |
| `cs221_engine.py` | Exact Noisy-AND Bayes Net inference, Gibbs fallback, EIG selector, Branch-and-Bound planner | AI-assisted implementation, verified via `test_engine.py` oracle tests |
| `viz.py` | Zero-CDN interactive SVG hierarchical DAG renderer and quote inspector | AI-assisted implementation, visually QA'd by author |
| `study_store.py` | Anonymized participant response persistence (SQLite + optional private GitHub Gist / webhook sync) | AI-assisted implementation, verified via `test_engine.py` |
| `app.py` | Streamlit interface, interactive calibration, guided reading path, feedback capture, Researcher Dashboard | AI-assisted implementation, iterated from user-study feedback |
| `test_engine.py` | Unit tests, YouTube helper checks, SQLite round-trip, and $2^N$ brute-force optimality checks | AI-assisted test suite, executed by author |
| `run.sh` | Local startup script loading `.env.local` and launching Streamlit on port 8501 | AI-assisted shell helper, run by author |
| `requirements.txt` | Python package dependency list | AI-assisted config, verified by author |
| `.streamlit/config.toml` | Streamlit theme and 50 MB upload limit configuration | AI-assisted config |
| `report/progress_template.tex` & `report/references.bib` | Official ICLR 2026 LaTeX formatting scaffold (zero AI prose), verified BibTeX citations, and prototype screenshots (`report/figures/`) | AI-assisted LaTeX formatting & citation lookup; all report prose written by author |
