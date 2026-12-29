import json
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sklearn.metrics import classification_report

from dataset import build_model, split_complaints
from gate import failures


def evaluate(shuffle_labels):
    train_x, test_x, train_y, test_y = split_complaints(ROOT / "data/complaints.csv")
    if shuffle_labels:
        random.Random(7).shuffle(train_y)
    model = build_model()
    report = classification_report(test_y, model.fit(train_x, train_y).predict(test_x), output_dict=True, zero_division=0)
    values = {"billing_recall": report["billing"]["recall"], "macro_f1": report["macro avg"]["f1-score"]}
    print(f"\nshuffled_labels={shuffle_labels} {json.dumps(values)}")
    return {"multiclass_classification_metrics": {k: {"value": v} for k, v in values.items()}}


class ReleaseGate(unittest.TestCase):
    def test_broken_model_is_rejected(self):
        self.assertTrue(failures(evaluate(shuffle_labels=True)))

    def test_candidate_passes(self):
        self.assertEqual(failures(evaluate(shuffle_labels=False)), [])
