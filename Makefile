# See reproduce.py. Both targets resume: rerunning skips finished points.
.PHONY: reproduce reproduce-mock

reproduce:
	uv run python reproduce.py

reproduce-mock:
	uv run python reproduce.py --mock

# The paper: refresh its figures from results/ (the ids paper/figures.yaml lists), then build.
.PHONY: paper paper-figures
paper-figures:
	uv run llmserve report
	uv run python -c "import shutil; from llmserve.analysis.paper import load_figures; [shutil.copy(f'docs/reports/figures/{i}.png', 'paper/figures/') for i in load_figures()]"

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex

# Refresh static landing-page assets from the built paper and figures.
.PHONY: site-sync
site-sync:
	mkdir -p site/assets/figures
	cp paper/figures/*.png site/assets/figures/
	cp paper/main.pdf site/assets/paper.pdf
