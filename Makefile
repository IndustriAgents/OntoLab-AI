.PHONY: setup check demo
setup:
	npm --prefix modules/question-bank ci --ignore-scripts --no-audit --no-fund
demo:
	python3 scripts/workspace.py $@
check:
	python3 scripts/workspace.py $@
	python3 -B -m unittest discover -s modules/ontology-extraction/extractor -q
	python3 -B -m unittest discover -s modules/extract-and-check -q
