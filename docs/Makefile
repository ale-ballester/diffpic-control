# Build the code & algorithm guide:   make -C docs        (needs TeX Live)
# On Perlmutter, if `module load texlive` does not put pdflatex on PATH:
#   export PATH=/global/common/software/nersc9/texlive/2024/bin/x86_64-linux:$PATH
DOC = diffpic_control

all: $(DOC).pdf

# Commit hash and build date shown on the title page.
version.tex: FORCE
	@printf '\\newcommand{\\gitcommit}{%s}\n\\newcommand{\\builddate}{%s}\n' \
	  "$$(git rev-parse --short HEAD 2>/dev/null || echo unknown)$$(git diff --quiet 2>/dev/null || echo +dirty)" \
	  "$$(date +%Y-%m-%d)" > version.tex

$(DOC).pdf: $(DOC).tex version.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(DOC).tex

clean:
	latexmk -C $(DOC).tex
	$(RM) version.tex

FORCE:
.PHONY: all clean FORCE
