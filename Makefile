# See reproduce.py. Both targets resume: rerunning skips finished points.
.PHONY: reproduce reproduce-mock

reproduce:
	uv run python reproduce.py

reproduce-mock:
	uv run python reproduce.py --mock
