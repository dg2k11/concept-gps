# ConceptGPS Final Report (ICLR 2026 LaTeX Template)

This folder contains the official Stanford CS221 ICLR 2026 formatting scaffold, verified BibTeX references, architecture figure, and live prototype screenshots for the **Impact Track Final Report** (`final.pdf`, 5–10 pages max excluding References and Appendices).

## Contents
- `final_template.tex`: ICLR 2026 LaTeX scaffold mapped to all required CS221 Impact Track Final Report sections (`\iclrfinalcopy` enabled; contains `% TODO(Deepti):` author writing prompts—zero AI-written prose).
- `references.bib`: Ten verified academic citations and the CS194H consent form reference.
- `figures/fig0_architecture.{pdf,png}`: Five-stage ConceptGPS system architecture diagram.
- `figures/fig1_concept_map.png` .. `figures/fig4_feedback_study.png`: Live deployed prototype screenshots.
- `iclr2026_conference.{sty,bst}`, `fancyhdr.sty`, `natbib.sty`, `math_commands.tex`: Official ICLR 2026 style files.

## How to Build Locally or in Overleaf
1. **Overleaf:** Upload the `report/` directory (or `conceptgps_final_overleaf.zip`) via **New Project → Upload Project**, replace each `% TODO(Deepti):` block with your own prose, insert your live Streamlit URL in `\author{}` and Section 8, populate Table 4 from your exported `conceptgps_all_study_responses.csv`, and export `final.pdf`.
2. **Local LaTeX:**
   ```bash
   cd report
   pdflatex final_template.tex
   bibtex final_template
   pdflatex final_template.tex
   pdflatex final_template.tex
   ```
