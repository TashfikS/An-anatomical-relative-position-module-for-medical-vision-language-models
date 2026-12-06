ARPM manuscript - Overleaf project
==================================
Three documents share one preamble, bibliography, figures and tables:

  main.tex         Full version (12 pages, IEEEtran journal format).
  main_short.tex   Short version (7 pages; within JBHI's 8-page limit without mandatory page charges).
  supplement.tex   Supplementary material for the short version (5 pages; short + supplement = 12 <= 14-page limit).

On Overleaf: Menu -> Main document -> choose the file to compile. Compiler: pdfLaTeX (default) or XeLaTeX; the
preamble (preamble.tex) selects Times-compatible fonts for either engine.

Folders
  sections/        full-version sections (also: abstract and conclusion used by both versions)
  sections_short/  condensed sections of the short version
  sections_supp/   supplement sections (generated from the full version; references to the main paper are
                   written as fixed numbers such as "Section III of the main paper")
  tables/          tables generated from the result files
  figs/            figures (PDF for LaTeX, PNG previews)

Note: if the section/table numbering of main_short.tex changes, regenerate sections_supp/ with tools/make_supp.py
from the project repository so that the fixed cross-references stay correct.
Before submission: add the author list, affiliations and the corresponding author.
