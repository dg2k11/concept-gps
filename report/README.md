# ConceptGPS Final Report (ICLR 2026 LaTeX Template)

This folder contains the Stanford CS221 Impact Track **Final Report** ICLR 2026 LaTeX source, verified BibTeX references, architecture figure, benchmark plots, and UI screenshots (`final.pdf`, 5–10 body pages excluding References and Appendices).

## Contents
- `final_template.tex`: Complete ICLR 2026 LaTeX source formatted from the author's report draft (`\iclrfinalcopy` enabled).
- `references.bib`: Ten verified academic citations and the CS194H consent form reference.
- `figures/fig0_architecture.{pdf,png}`: Five-stage ConceptGPS system architecture diagram.
- `figures/fig1_concept_map.png` .. `figures/fig4_feedback_study.png`: Live deployed prototype screenshots.
- `figures/fig5_planner_benchmarks.{pdf,png}` .. `figures/fig7_user_study_outcomes.{pdf,png}`: Planner oracle/baseline, Gemini latency scaling, and user-study plots.
- `iclr2026_conference.{sty,bst}`, `fancyhdr.sty`, `natbib.sty`, `math_commands.tex`: Official ICLR 2026 style files.

## How to Build Locally or in Overleaf
1. **Overleaf:** Upload the `report/` directory via **New Project → Upload Project** and set `final_template.tex` as the main document to export the compiled PDF.
2. **Local LaTeX:**
   ```bash
   cd report
   pdflatex final_template.tex
   bibtex final_template
   pdflatex final_template.tex
   pdflatex final_template.tex
   ```
