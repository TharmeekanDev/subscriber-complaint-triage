"""Release gate: the same thresholds drive the SageMaker condition and the local test."""
import json
from pathlib import Path

THRESHOLDS = Path(__file__).resolve().parents[1] / "gate.json"


def failures(report, thresholds=None):
    thresholds = thresholds or json.loads(THRESHOLDS.read_text())
    metrics = report["multiclass_classification_metrics"]
    return [name for name, minimum in thresholds.items() if metrics[name]["value"] < minimum]
