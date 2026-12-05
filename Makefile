.PHONY: install data train test serve batch benchmark robustness drift all

install:
	pip install -r requirements.txt

data:
	python -m src.data_pipeline

train: data
	python -m src.train

test:
	python -m pytest -q

serve:
	uvicorn serving.app:app --host 0.0.0.0 --port 8000

batch:
	python -m serving.predict_batch --input data/processed/unseen_customers.csv --output reports/batch_predictions.csv

benchmark:
	python -m serving.benchmark --url http://127.0.0.1:8000 --n 1000

robustness:
	python -m serving.robustness_check

drift:
	python -m src.monitoring.drift
	python -m src.monitoring.drift --simulate

all: train test batch robustness drift
