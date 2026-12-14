.PHONY: run data check test e2e build
run:
	python app.py
data:
	python dataset.py 2026
check:
	ruff check *.py training/train.py
	mypy --check-untyped-defs *.py
	node --check web/app.js
test:
	python -m unittest -v
e2e:
	python e2e.py
build:
	python -m compileall -q *.py training/train.py
	node --check web/app.js
	mkdir -p dist
	python -m zipfile -c dist/unsaid.zip app.py engine.py scenarios.py inference.py policy.py examples web README.md
	python -m zipfile -t dist/unsaid.zip
