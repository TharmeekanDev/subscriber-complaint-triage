import io
import json
from pathlib import Path
import sys
import unittest
import urllib.error

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from fm import GroqWithGuardrail
from triage import triage

ANSWER = {"summary": "Subscriber was charged twice.", "suggestedAction": "Check the payment.", "urgency": "medium"}


class Guard:
    def __init__(self, output_action="NONE"):
        self.output_action = output_action

    def apply_guardrail(self, source, **_):
        return {"action": self.output_action if source == "OUTPUT" else "NONE"}


def reply(*_, **__):
    choice = {"finish_reason": "stop", "message": {"content": json.dumps(ANSWER)}}
    return io.BytesIO(json.dumps({"choices": [choice]}).encode())


def run(guard, opener):
    classify = lambda _: {"category": "billing", "score": 0.8, "modelVersion": "test"}
    return triage("I was charged twice", classify, GroqWithGuardrail(guard, "key", opener), {}, "model")


class Groq(unittest.TestCase):
    def test_valid_answer_is_routed(self):
        self.assertEqual(run(Guard(), reply)["status"], "routed")

    def test_guardrail_screens_the_output(self):
        result = run(Guard("GUARDRAIL_INTERVENED"), reply)
        self.assertEqual(result["reason"], "model_stopped_guardrail_intervened")
        self.assertNotIn("summary", result)

    def test_api_failure_goes_to_review(self):
        def fail(*_, **__):
            raise urllib.error.HTTPError("url", 404, "missing", {}, None)

        self.assertEqual(run(Guard(), fail)["reason"], "foundation_model_unavailable")
