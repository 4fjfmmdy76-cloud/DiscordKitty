.PHONY: setup run preflight lint check

setup:
	bash scripts/setup.sh

run:
	bash scripts/run.sh

preflight:
	python scripts/preflight.py

lint:
	python -m ruff check src scripts

check:
	python -m py_compile src/*.py scripts/*.py
	python scripts/preflight.py --skip-discord --skip-ollama --skip-models
