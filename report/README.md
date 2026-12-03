# ConceptGPS Progress Report (ICLR 2026 LaTeX Template)

This folder contains the official Stanford CS221 ICLR 2026 formatting scaffold, verified BibTeX references, and prototype screenshots for the **Impact Track Progress Report** (`progress.pdf`, 4 pages max excluding References and the Appendix AI-Use Disclosure Statement).

## Contents
- `progress_template.tex`: ICLR 2026 LaTeX scaffold mapped to all required CS221 Impact Track Progress Report sections (`\iclrfinalcopy` enabled; contains `% TODO(Deepti):` prompts—no AI-written prose).
- `references.bib`: Verified academic citations and CS194H consent form reference.
- `figures/fig1_concept_map.png` .. `figures/fig4_feedback_study.png`: Live prototype screenshots.
- `iclr2026_conference.{sty,bst}`, `fancyhdr.sty`, `natbib.sty`, `math_commands.tex`: Official ICLR 2026 style files.

## How to Build Locally or in Overleaf
1. **Overleaf:** Upload the `report/` directory (or the zipped archive) via **New Project → Upload Project**, replace each `% TODO(Deepti):` block with your own prose, insert your live Streamlit URL in `\author{}`, and compile to `progress.pdf`.
2. **Local LaTeX:**
   ```bash
   cd report
   pdflatex progress_template.tex
   bibtex progress_template
   pdflatex progress_template.tex
   pdflatex progress_template.tex
   ```
