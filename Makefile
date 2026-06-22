.PHONY: install validate test reproduce-selection

install:
	python -m pip install -e .

validate:
	python scripts/validate_release.py

test:
	python -m unittest discover -s tests -v

reproduce-selection:
	python scripts/select_final_candidates.py complement --output-csv results/complement/reproduced_selection.csv
	python scripts/select_final_candidates.py radical --output-csv results/radical/reproduced_selection.csv
