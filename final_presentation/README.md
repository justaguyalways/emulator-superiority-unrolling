# Final Presentation

Everything for the 10-749 final presentation (15 minutes, then 5 minutes of questions) lives in this folder.

| File | What it is |
|---|---|
| [`slides.pdf`](slides.pdf) | The slides to present and to email to the instructor: 16 main slides and 7 backup slides for questions. |
| `slides.tex` | Source of the slides (LaTeX Beamer). |
| `figures/` | The figures on the slides, drawn by `src/plot_talk.py` from the archived results. |
| [`study_guide.pdf`](study_guide.pdf) | Companion for the presenters: the project in plain words, each slide with what to say, likely questions with answers, key numbers and a word list. |
| `study_guide.tex` | Source of the study guide. |
| `Makefile` | Builds both PDFs. |

## Editing

1. `git pull` first; we both push to `main`.
2. Edit `slides.tex` or `study_guide.tex`.
3. Run `make` in this folder. It rebuilds `slides.pdf`, and then `study_guide.pdf`, which shows pictures of the slides.
4. Commit the `.tex` and the `.pdf` together, so the PDF in the repository always matches its source.

Without `make`: `latexmk -pdf slides.tex && latexmk -pdf study_guide.tex` (in this order).

To change a figure, edit `src/plot_talk.py` and run `make figures` (or `python src/plot_talk.py` from the repository
root, inside the environment described in the main README). It needs no training and takes a few seconds.

## Things to keep in mind

- **Numbers.** Every number on the slides comes from `reports/final_report.pdf`. If the report changes, change the slides to match.
- **Time.** The plan in the study guide adds up to about 13½ of the 15 minutes. A new slide needs an old one to go.
- **Style.** One message per slide, stated in its title; at most one short formula per slide, with every symbol named;
  everyday words (teacher, network, answer key, score, round, mismatch). Technical names stay on the backup slides.
- **Colours.** Teacher orange, network blue, exact answer black, a better solver green, in the figures and in the text.
- **LaTeX.** The sources use the `FiraSans` and `XCharter` font packages, which are part of a full TeX Live or MacTeX installation.

`reports/final_presentation.pdf` is Abhinav's first deck, kept for reference.
