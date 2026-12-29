import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from pii import mask
from triage import triage

GOOD = {"summary": "Subscriber was charged twice.", "suggestedAction": "Check the payment records.", "urgency": "medium"}


class FakeBedrock:
    def __init__(self, output=GOOD, stop="end_turn", guard=None, error=None):
        self.output, self.stop, self.guard, self.error, self.sent = output, stop, guard, error, None

    def apply_guardrail(self, **_):
        return self.guard or {"action": "NONE"}

    def converse(self, **request):
        if self.error:
            raise self.error
        self.sent = request["messages"][0]["content"][0]["text"]
        text = self.output if isinstance(self.output, str) else json.dumps(self.output)
        return {"stopReason": self.stop, "output": {"message": {"content": [{"text": text}]}}}


def run(bedrock, message="I was charged twice", score=0.8):
    classify = lambda _: {"category": "billing", "score": score, "modelVersion": "test"}
    return triage(message, classify, bedrock, {}, "model")


class Triage(unittest.TestCase):
    def test_routes_valid_output(self):
        self.assertEqual(run(FakeBedrock())["queue"], "billing")

    def test_identifiers_are_masked_before_the_model(self):
        fake = FakeBedrock()
        run(fake, "Mail pat@example.com or call 077 123 4567, card 4111 1111 1111 1111, NIC 991234567V")
        self.assertEqual(fake.sent, "Mail [EMAIL] or call [PHONE], card [CARD], NIC [NATIONAL_ID]")
        self.assertEqual(mask("+94 77 123 4567"), "[PHONE]")

    def test_guardrail_anonymises_and_continues(self):
        fake = FakeBedrock(guard={"action": "GUARDRAIL_INTERVENED", "outputs": [{"text": "I am {NAME}"}],
                                  "assessments": [{"x": [{"action": "ANONYMIZED"}]}]})
        self.assertEqual(run(fake, "I am Pat")["status"], "routed")
        self.assertEqual(fake.sent, "I am {NAME}")

    def test_blocked_input_skips_model(self):
        fake = FakeBedrock(guard={"action": "GUARDRAIL_INTERVENED", "assessments": [{"x": [{"action": "BLOCKED"}]}]})
        self.assertEqual(run(fake)["reason"], "input_blocked")
        self.assertIsNone(fake.sent)

    def test_unsafe_or_invalid_outputs_go_to_review(self):
        cases = [
            FakeBedrock("not json"),
            FakeBedrock("[1]"),
            FakeBedrock({**GOOD, "urgency": "now"}),
            FakeBedrock({**GOOD, "summary": "Email pat@example.com"}),
            FakeBedrock({**GOOD, "suggestedAction": "Tell them we have refunded it."}),
            FakeBedrock(stop="guardrail_intervened"),
        ]
        for fake in cases:
            result = run(fake)
            self.assertEqual(result["status"], "human_review", fake.output)
            self.assertNotIn("summary", result)

    def test_model_outage_keeps_the_complaint(self):
        result = run(FakeBedrock(error=TimeoutError()))
        self.assertEqual(result["reason"], "foundation_model_unavailable")
        self.assertEqual(result["category"], "billing")
        self.assertIn("charged twice", result["maskedMessage"])

    def test_low_confidence_goes_to_review(self):
        self.assertEqual(run(FakeBedrock(), score=0.3)["reason"], "low_confidence")
