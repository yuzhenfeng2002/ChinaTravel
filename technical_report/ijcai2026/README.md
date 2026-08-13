# LLM4OR4TPC Phase 2 technical report

This directory contains the English four-page technical report in the official
IJCAI--ECAI 2026 LaTeX style.

Build from this directory with a current LaTeX distribution:

```bash
pdflatex LLM4OR4TPC.tex
bibtex LLM4OR4TPC
pdflatex LLM4OR4TPC.tex
pdflatex LLM4OR4TPC.tex
```

The files `ijcai26.sty` and `named.bst` are bundled from the official
IJCAI--ECAI 2026 author kit. The organizer submission is the compiled PDF named
`LLM4OR4TPC.pdf`; the LaTeX source is not part of the harness ZIP.
