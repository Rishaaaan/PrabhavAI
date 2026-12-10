PrabhavAI — Overleaf IEEE Two-Column Project (IEEEtran)
=======================================================

Files Included
--------------
- main.tex        : Complete IEEEtran conference-format manuscript (with vector TikZ figures and publication tables).
- references.bib  : Complete BibTeX bibliography formatted for IEEEtran.bst.

How to Upload & Compile on Overleaf
-----------------------------------
1. Go to https://www.overleaf.com and click "New Project" -> "Upload Project".
2. Upload PrabhavAI_Overleaf_IEEE.zip (or create a blank project and upload main.tex and references.bib).
3. In Overleaf Menu (top-left), verify:
   - Compiler: pdfLaTeX (default)
   - Main document: main.tex
4. Click "Recompile". All packages used (IEEEtran, cite, amsmath, booktabs, tabularx, adjustbox, tikz, xurl, hyperref) are pre-installed on Overleaf.

Optional Customization
----------------------
- Author Affiliation / Email: Uncomment the institution and email lines inside \author{...} near the top of main.tex.
- Journal Format: Change \documentclass[conference]{IEEEtran} on line 1 to \documentclass[journal]{IEEEtran} if submitting to an IEEE journal (and update the \author block to standard journal style).
