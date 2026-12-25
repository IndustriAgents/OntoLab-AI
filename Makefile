.PHONY: setup init check demo
setup: init
	npm --prefix modules/question-bank ci --ignore-scripts --no-audit --no-fund
init check demo:
	python3 scripts/workspace.py $@
