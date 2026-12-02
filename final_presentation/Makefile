# Build the final presentation. Run `make` in this folder.
#   make            slides.pdf and study_guide.pdf
#   make figures    redraw the figures from the archived results (needs the Python environment of the repository)
#   make clean      remove LaTeX build files, keep the PDFs
LATEXMK = latexmk -pdf -interaction=nonstopmode -quiet

all: slides.pdf study_guide.pdf

figures:
	cd .. && python src/plot_talk.py

slides.pdf: slides.tex $(wildcard figures/*.pdf)
	$(LATEXMK) slides.tex

# The study guide shows pictures of the slides, so it is rebuilt whenever they change.
study_guide.pdf: study_guide.tex slides.pdf
	$(LATEXMK) study_guide.tex

clean:
	latexmk -c slides.tex study_guide.tex
	rm -f slides.nav slides.snm

.PHONY: all figures clean
