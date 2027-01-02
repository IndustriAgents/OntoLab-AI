.PHONY: setup check demo
setup:
	npm --prefix modules/question-bank ci --ignore-scripts --no-audit --no-fund
demo:
	python3 scripts/workspace.py $@
check:
	python3 scripts/workspace.py $@
	python3 -B -m unittest discover -s modules/kg-extractor -q
	python3 -B -m unittest discover -s modules/benchmarking -q
