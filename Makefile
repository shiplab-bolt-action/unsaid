UV_RUN := uv run --locked

.PHONY: run data check test e2e build
run:
	$(UV_RUN) python app.py
data:
	$(UV_RUN) python dataset.py 2026
check:
	uv lock --check
	$(UV_RUN) ruff check --line-length 120 *.py training/train.py training/src training/scripts training/tests
	$(UV_RUN) mypy --check-untyped-defs *.py
	$(UV_RUN) mypy --strict training/src
	node --check web/app.js
test:
	$(UV_RUN) python -m unittest -v
	$(UV_RUN) python -m pytest training/tests
e2e:
	$(UV_RUN) python e2e.py
training-data:
	$(UV_RUN) python training/scripts/build_dataset.py

training-adaption:
	$(UV_RUN) python training/scripts/train_adaption.py

build:
	$(UV_RUN) python -m compileall -q *.py training/train.py
	node --check web/app.js
	mkdir -p dist
	$(UV_RUN) python -m zipfile -c dist/unsaid.zip app.py engine.py scenarios.py inference.py policy.py examples web README.md README.ja.md pyproject.toml uv.lock .python-version
	$(UV_RUN) python -m zipfile -t dist/unsaid.zip
