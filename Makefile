.PHONY: test lint run-pipeline serve dashboard mlflow install

install:
	pip install -r requirements.txt

test:
	pytest tests/ -v

lint:
	black --check src/ pipelines/ dashboard/ tests/
	ruff check src/ pipelines/ dashboard/ tests/

format:
	black src/ pipelines/ dashboard/ tests/
	ruff check --fix src/ pipelines/ dashboard/ tests/

run-pipeline:
	python pipelines/full_pipeline.py

run-data:
	python pipelines/data_pipeline.py

run-train:
	python pipelines/train_pipeline.py

run-monitor:
	python pipelines/monitor_pipeline.py

serve:
	uvicorn src.serving.api:app --host 127.0.0.1 --port 8000 --reload

dashboard:
	streamlit run dashboard/app.py

mlflow:
	mlflow ui --backend-store-uri mlruns
