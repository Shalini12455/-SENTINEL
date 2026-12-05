PYTHON ?= python
PYTHONPATH := .

.PHONY: run test bench demo docker

run:
	PYTHONPATH=. $(PYTHON) -m src.benchmark --quick --out-dir results/quick

test:
	PYTHONPATH=. $(PYTHON) -m pytest -v

bench:
	PYTHONPATH=. $(PYTHON) -m src.benchmark --seeds 50

demo:
	PYTHONPATH=. $(PYTHON) -m streamlit run src/dashboard/app.py

docker:
	docker build -t yubi-mm:latest .
	docker run --rm yubi-mm:latest make test
	docker run --rm yubi-mm:latest make run
