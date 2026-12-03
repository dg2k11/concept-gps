# ConceptGPS

**Stanford CS221 (Autumn 2026) — Impact Track Final Project**  
**Author:** Deepti Gupta (`dgupta13`)  
**Repository:** https://github.com/dg2k11/concept-gps  
**Live App:** https://conceptgps.streamlit.app

## What ConceptGPS Does

ConceptGPS turns a PDF (chapters or full books up to 400 pages / 50 MB), public article URL, public YouTube video URL, or pasted text into an interactive, source-verified **Prerequisite Concept Map** with:

1. **Source-Grounded Concept DAG (`graph_builder.py`, `ingest.py`):** Extracts 8–11 atomic concepts and directed prerequisite links using Gemini structured outputs (`gemini-2.5-flash` default). For PDFs, web pages, and pasted text, checks every verbatim quote deterministically against the raw document; for public YouTube videos, uses Gemini native video understanding to extract timestamped concepts, spoken quotes, and clickable YouTube jump links. Guarantees an acyclic graph by dropping the weakest back-edge in any cycle.
2. **Exact Bayesian Network Mastery Tracking (`cs221_engine.py`):** Models prerequisite dependencies with a Noisy-AND conditional probability table (`0.60 · 0.05^k`, where `k` counts unmastered prerequisites), taps on known ideas as near-certain evidence, self-ratings as noisy evidence, and MCQ quiz answers with a BKT slip/guess likelihood. Exact $2^N$ inference ($N \le 15$, with Markov-blanket Gibbs sampling fallback) handles both forward damping and backward diagnostic propagation. Knowing the basics makes an idea learnable but never marks it as known, while knowing an idea makes its prerequisites "probably known" (checked on 1,030 taps over 120 random maps in `test_engine.py`).
3. **Active Information-Gain Quiz Selection (`cs221_engine.py`):** Ranks unanswered diagnostic questions by exact relevance-weighted Expected Information Gain across the entire DAG.
4. **Budgeted Prerequisite-Closed Reading Path (`cs221_engine.py`):** Runs Branch-and-Bound search with an admissible fractional-knapsack upper bound to maximize expected learning gain inside the reader's time budget with zero skipped prerequisites. Three goals (Big picture, Learn it all, One idea) set the concept weights and a suggested time, and the app compares the route with reading everything.
5. **Guided, Zero-CDN Interface & Built-In Study Capture (`app.py`, `ui_theme.py`, `viz.py`, `study_store.py`):** Opens on a landing page with one obvious place to start (drop a PDF, paste an article, PDF, or YouTube link, paste text, or try the sample) and a single **Build my map** button for all of them (a PDF wins over a link, and a link wins over pasted text). Builds are queued and cached for the session, so clicking Build twice or interrupting a build picks up where it left off instead of failing, and every failure (scanned or locked PDF, a site that blocks apps, a page without readable text, a busy AI service) shows a plain next step. The app then walks the reader through three numbered steps: plan your route (goal, time, and tap-to-skip ideas, with Bayesian "probably known" inferences the reader can undo), see the route on an interactive SVG map with clickable boxes and arrows, and study step by step with progress, Undo, and study notes the reader can download as a Word or PDF file. Each idea's full explanation appears once, in the Up next step, so the page stays calm and easy to read. Plan settings survive a trip back to the landing page. Captures anonymized participant study submissions (with voluntary CS194H-style consent, flexible Minutes/Hours baseline estimates up to 500h, and zero login) into SQLite plus optional private GitHub Gist / webhook backup, and keeps all responses hidden from participants inside a private `?admin=1` Researcher Dashboard protected by a server-side `ADMIN_CODE` secret with 1-click CSV export.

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

# 4. Compile the ICLR 2026 Final Report LaTeX template (after adding author prose)
cd report && pdflatex final_template.tex && bibtex final_template && pdflatex final_template.tex && pdflatex final_template.tex
```

## Deploy on Streamlit Community Cloud

1. Open `https://share.streamlit.io/deploy?repository=dg2k11/concept-gps&branch=main&mainModule=app.py`.
2. In **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-gemini-api-key"
   ADMIN_CODE = "your-private-researcher-passcode"
   STUDY_GIST_ID = "id-of-a-private-gist-you-own"
   STUDY_GH_TOKEN = "github-token-that-can-write-gists"
   ```
3. Click **Deploy**. View collected study responses privately at `<your-app-url>/?admin=1`.

## Keep Study Responses Safe

Streamlit Community Cloud keeps files on the app's server only until the app restarts (a reboot, a long idle sleep, a dependency change, or a redeploy). Without a backup, every response saved before a restart is gone. The Researcher Dashboard says at the top whether backup is on.

1. On GitHub, create a fine-grained personal access token with **Account permissions → Gists: Read and write** (or a classic token with only the `gist` scope).
2. Create a secret Gist with a file named `conceptgps_study_responses.json` containing `[]`, and copy its ID from the URL.
3. **Before changing secrets, download the CSV from the Researcher Dashboard**, because saving secrets can restart the app.
4. Add `STUDY_GIST_ID` and `STUDY_GH_TOKEN` under **Manage app → Settings → Secrets**. Every new response then also copies all responses on the server into the Gist, and the dashboard shows both.

## File Authorship Disclosure (CS221 Impact Track)

Per the [CS221 Impact Track Guidelines](https://stanford-cs221.github.io/autumn2026/project-impact.html), AI coding tools are permitted in this track. File breakdown:

| File | Purpose | Authorship |
| :--- | :--- | :--- |
| `models.py` | Pydantic schemas for concepts, prerequisite edges, and diagnostic questions | AI-assisted scaffold, reviewed by author |
| `ingest.py` | PDF (`pymupdf`, up to 400 pages) with friendly errors for scanned, locked, or damaged files; web URL reading (`BeautifulSoup`, including older pages laid out without `<p>` tags) and links straight to PDFs; YouTube URL/timestamp parsing; pasted text; and `pick_source`, which routes the one Build button to the right input | AI-assisted scaffold, reviewed by author |
| `graph_builder.py` | Gemini structured extraction, deterministic quote verifier, cycle breaker, sample demo | AI-assisted implementation, tested live and tuned by author |
| `cs221_engine.py` | Exact Noisy-AND Bayes Net inference, Gibbs fallback, EIG selector, Branch-and-Bound planner | AI-assisted implementation, verified via `test_engine.py` oracle tests |
| `viz.py` | Zero-CDN interactive SVG hierarchical DAG renderer, clickable boxes and arrows, and details panel | AI-assisted implementation, visually QA'd by author |
| `notes_export.py` | Builds the downloadable study notes as Word (`python-docx`) and PDF (`fpdf2`) files, with clickable video moments for YouTube sources | AI-assisted implementation, verified via `test_engine.py` and opened by author |
| `assets/fonts/` | DejaVu Sans fonts bundled so the PDF notes show accents, quotes, and symbols correctly (free license in `LICENSE-DejaVu.txt`) | Third-party fonts, unmodified |
| `ui_theme.py` | Page styles, brand mark, landing illustration, and small HTML building blocks for the interface | AI-assisted implementation, visually QA'd by author |
| `study_store.py` | Anonymized participant response persistence (SQLite + optional private GitHub Gist / webhook sync) | AI-assisted implementation, verified via `test_engine.py` |
| `app.py` | Streamlit landing page, guided plan-route-study workspace, quick check, feedback capture, Researcher Dashboard | AI-assisted implementation, iterated from user-study feedback |
| `test_engine.py` | Unit tests, YouTube helper checks, SQLite round-trip, $2^N$ brute-force optimality checks, input routing and web-page text checks, and a headless end-to-end journey test (every input type, error cases, interrupted builds, plan settings, quick check, study steps, feedback) | AI-assisted test suite, executed by author |
| `run.sh` | Local startup script loading `.env.local` and launching Streamlit on port 8501 | AI-assisted shell helper, run by author |
| `requirements.txt` | Python package dependency list | AI-assisted config, verified by author |
| `.streamlit/config.toml` | Streamlit theme and 50 MB upload limit configuration | AI-assisted config |
| `report/final_template.tex` & `report/references.bib` | Official ICLR 2026 Final Report LaTeX source formatted from the author's draft, verified BibTeX citations, architecture diagram, benchmark plots, and UI screenshots (`report/figures/`) | AI-assisted LaTeX formatting & citation lookup; all report prose written by author |
