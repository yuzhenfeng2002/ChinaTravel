from __future__ import annotations

import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from chinatravel.agent.tpc_agent.tpc_llm import SGLangLLM


class FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class SGLangLLMTests(unittest.TestCase):
    def test_auto_discovers_model_and_posts_chat_completion(self) -> None:
        requests = []

        def fake_urlopen(request, timeout):
            requests.append(request)
            if request.full_url.endswith("/models"):
                return FakeResponse({"data": [{"id": "served-qwen"}]})
            return FakeResponse(
                {
                    "choices": [{"message": {"content": '{"status":"ok"}'}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                }
            )

        llm = SGLangLLM(base_url="http://localhost:30000/v1", model="auto", max_retries=0)
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = llm([{"role": "user", "content": "return json"}], one_line=False, json_mode=True)

        self.assertEqual(result, '{"status":"ok"}')
        self.assertEqual(llm.name, "served-qwen")
        self.assertEqual(llm.input_token_count, 12)
        self.assertEqual(llm.output_token_count, 5)
        posted = json.loads(requests[1].data.decode("utf-8"))
        self.assertEqual(posted["model"], "served-qwen")
        self.assertEqual(posted["response_format"], {"type": "json_object"})

    def test_downgrades_optional_fields_when_network_retries_are_disabled(self) -> None:
        requests = []

        def fake_urlopen(request, timeout):
            requests.append(request)
            if len(requests) == 1:
                raise urllib.error.HTTPError(
                    request.full_url,
                    400,
                    "unsupported fields",
                    {},
                    io.BytesIO(b'{"error":"unsupported response_format"}'),
                )
            return FakeResponse({"choices": [{"message": {"content": "{}"}}]})

        llm = SGLangLLM(model="served-qwen", max_retries=0)
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = llm([{"role": "user", "content": "json"}], json_mode=True)

        self.assertEqual(result, "{}")
        first = json.loads(requests[0].data.decode("utf-8"))
        second = json.loads(requests[1].data.decode("utf-8"))
        self.assertIn("response_format", first)
        self.assertIn("chat_template_kwargs", first)
        self.assertNotIn("response_format", second)
        self.assertNotIn("chat_template_kwargs", second)

    def test_model_discovery_failure_uses_qwen_fallback(self) -> None:
        requests = []

        def fake_urlopen(request, timeout):
            requests.append(request)
            if request.full_url.endswith("/models"):
                raise urllib.error.URLError("models unavailable")
            return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

        llm = SGLangLLM(model="auto", max_retries=0)
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            result = llm([{"role": "user", "content": "hello"}])

        self.assertEqual(result, "ok")
        posted = json.loads(requests[-1].data.decode("utf-8"))
        self.assertEqual(posted["model"], "Qwen3.6-27B")


if __name__ == "__main__":
    unittest.main()
