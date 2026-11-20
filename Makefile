.PHONY: install test smoke check-environment web

install:
	python -m pip install -e '.[corpus,rag,api,evaluation,dev]'

test:
	python -m pytest -q

smoke:
	supercond-extract examples/synthetic_mgb2.txt --output results/local/synthetic.jsonl

check-environment:
	supercond-doctor --profile core

web:
	npm --prefix web ci --no-audit --no-fund
	npm --prefix web run build
