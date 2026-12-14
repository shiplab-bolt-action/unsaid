UV_RUN := uv run --locked

.PHONY: run data check test e2e build
run:
	$(UV_RUN) python app.py
data:
	$(UV_RUN) python dataset.py 2026
check:
	uv lock --check
	$(UV_RUN) ruff check *.py training/train.py
	$(UV_RUN) mypy --check-untyped-defs *.py
	node --check web/app.js
test:
	$(UV_RUN) python -m unittest -v
e2e:
	$(UV_RUN) python e2e.py
build:
	$(UV_RUN) python -m compileall -q *.py training/train.py
	node --check web/app.js
	mkdir -p dist
	$(UV_RUN) python -m zipfile -c dist/unsaid.zip app.py engine.py scenarios.py inference.py policy.py examples web README.md README.ja.md pyproject.toml uv.lock .python-version
	$(UV_RUN) python -m zipfile -t dist/unsaid.zip
