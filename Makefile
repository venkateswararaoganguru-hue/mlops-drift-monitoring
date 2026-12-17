.PHONY: install test train status drift run docker clean

install:
	pip install -e ".[dev]"

test:
	python -m pytest -q

train:
	python -m app.cli train --n 4000 --seed 42 --promote

status:
	python -m app.cli status

drift:
	python -m app.cli simulate-drift --shifted --n 1000 --seed 7

run:
	uvicorn app.main:app --reload

docker:
	docker build -t mlops-drift-monitoring .
	docker run --rm -p 8000:8000 mlops-drift-monitoring

clean:
	rm -rf .pytest_cache **/__pycache__ artifacts
