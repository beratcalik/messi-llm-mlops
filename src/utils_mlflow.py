# src/utils_mlflow.py
import os
from typing import Dict, Iterable, Optional
from contextlib import contextmanager
import mlflow

@contextmanager
def start_run(
    experiment_name: str = "messi-llm",
    run_name: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
):
    """
    MLflow deney/koşu başlatmak için context manager.
    Örnek kullanım:
        with start_run(experiment_name="messi-llm", run_name="inference", tags={"project":"messi"}):
            ...
    MLFLOW_TRACKING_URI set ise oraya, yoksa 'mlruns' klasörüne yazar.
    """
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        yield run  # with bloğu içinde mlflow.log_* çağrılarını yapabilirsiniz.

def log_params(params: Optional[Dict] = None):
    if not params:
        return
    for k, v in params.items():
        mlflow.log_param(k, v)

def log_metrics(metrics: Optional[Dict[str, float]] = None, step: Optional[int] = None):
    if not metrics:
        return
    for k, v in metrics.items():
        mlflow.log_metric(k, float(v), step=step)

def log_artifacts(paths: Optional[Iterable[str]] = None):
    if not paths:
        return
    for p in paths:
        if os.path.exists(p):
            mlflow.log_artifact(p)

def set_tags(tags: Optional[Dict[str, str]] = None):
    if not tags:
        return
    mlflow.set_tags(tags)
