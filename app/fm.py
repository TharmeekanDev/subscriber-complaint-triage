"""Groq-hosted model behind the same interface as the Bedrock runtime client.

Used when FM_PROVIDER=groq. The Bedrock guardrail still screens the input (in triage.py)
and, here, the model output.
"""
import json
import time
import urllib.error
import urllib.request

API = "https://api.groq.com/openai/v1/chat/completions"


class GroqWithGuardrail:
    def __init__(self, bedrock, api_key, opener=urllib.request.urlopen):
        self.bedrock, self.api_key, self.opener = bedrock, api_key, opener

    def apply_guardrail(self, **request):
        return self.bedrock.apply_guardrail(**request)

    def converse(self, modelId, system, messages, guardrailConfig, **_):
        body = {
            "model": modelId,
            "messages": [
                {"role": "system", "content": system[0]["text"]},
                {"role": "user", "content": messages[0]["content"][0]["text"]},
            ],
            "temperature": 0,
            "max_completion_tokens": 2000,
            "response_format": {"type": "json_object"},
        }
        choice = (self._post(json.dumps(body).encode()).get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        finish = choice.get("finish_reason") or "no_answer"
        stop = "end_turn" if finish == "stop" and text else finish
        if stop == "end_turn":
            check = self.bedrock.apply_guardrail(
                source="OUTPUT", content=[{"text": {"text": text}}], **guardrailConfig
            )
            if check["action"] != "NONE":
                stop = "guardrail_intervened"
        return {"stopReason": stop, "output": {"message": {"content": [{"text": text}]}}}

    def _post(self, body):
        request = urllib.request.Request(
            API,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "complaint-triage/1.0",
            },
        )
        for attempt in (1, 2):
            try:
                with self.opener(request, timeout=20) as response:
                    return json.loads(response.read())
            except (urllib.error.URLError, TimeoutError) as error:
                code = getattr(error, "code", None)
                if attempt == 2 or (code is not None and code != 429 and code < 500):
                    raise
                time.sleep(2)
