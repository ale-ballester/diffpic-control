# Build the guide, the Berk–Breizman primer and the derivation notes:   make -C docs   (needs TeX Live)
# On Perlmutter, if `module load texlive` does not put pdflatex on PATH:
#   export PATH=/global/common/software/nersc9/texlive/2024/bin/x86_64-linux:$PATH
DOCS = diffpic_control berk_breizman_primer berk_breizman_from_vlasov

all: $(addsuffix .pdf,$(DOCS))

# Commit hash and build date shown on the title page.
version.tex: FORCE
	@printf '\\newcommand{\\gitcommit}{%s}\n\\newcommand{\\builddate}{%s}\n' \
	  "$$(git rev-parse --short HEAD 2>/dev/null || echo unknown)$$(git diff --quiet 2>/dev/null || echo +dirty)" \
	  "$$(date +%Y-%m-%d)" > version.tex

%.pdf: %.tex version.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error $<

clean:
	latexmk -C $(addsuffix .tex,$(DOCS))
	$(RM) version.tex

FORCE:
.PHONY: all clean FORCE
