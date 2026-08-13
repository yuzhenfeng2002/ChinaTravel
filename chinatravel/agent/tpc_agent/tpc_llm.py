"""Small OpenAI-compatible client for the organizer-provided SGLang server.

The Phase 2 runtime already hosts Qwen3.6-27B behind SGLang.  Keeping this
adapter on the Python standard library avoids coupling the harness to a
particular version of the ``openai`` package.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Iterable, Mapping


class SGLangLLM:
    """Callable chat-completions adapter used by the OR parser and director."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        self.base_url = (base_url or os.environ.get("TPC_LLM_BASE_URL") or "http://127.0.0.1:30000/v1").rstrip("/")
        self.model = model or os.environ.get("TPC_LLM_MODEL") or "auto"
        self.api_key = api_key or os.environ.get("TPC_LLM_API_KEY") or "EMPTY"
        self.timeout = float(timeout or os.environ.get("TPC_LLM_TIMEOUT") or 45.0)
        self.max_retries = max(0, int(max_retries if max_retries is not None else os.environ.get("TPC_LLM_MAX_RETRIES", 1)))
        self.max_tokens = max(128, int(max_tokens or os.environ.get("TPC_LLM_MAX_TOKENS") or 2048))
        self.name = self.model if self.model != "auto" else "Qwen3.6-27B-SGLang"
        self.input_token_count = 0
        self.output_token_count = 0
        self.input_token_maxx = 0
        self._resolved_model: str | None = None

    def __call__(self, messages: Iterable[Mapping[str, Any]], one_line: bool = True, json_mode: bool = False) -> str:
        return self._get_response(messages, one_line=one_line, json_mode=json_mode)

    def _get_response(self, messages: Iterable[Mapping[str, Any]], one_line: bool, json_mode: bool) -> str:
        normalized_messages = [
            {"role": str(message.get("role") or "user"), "content": str(message.get("content") or "")}
            for message in messages
        ]
        payload: Dict[str, Any] = {
            "model": self._model_name(),
            "messages": normalized_messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        response = self._post_json("/chat/completions", payload)
        try:
            text = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("SGLang returned no chat completion content") from exc
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("SGLang returned empty chat completion content")

        usage = response.get("usage") if isinstance(response, Mapping) else None
        if isinstance(usage, Mapping):
            prompt_tokens = _int(usage.get("prompt_tokens"))
            completion_tokens = _int(usage.get("completion_tokens"))
            self.input_token_count += prompt_tokens
            self.output_token_count += completion_tokens
            self.input_token_maxx = max(self.input_token_maxx, prompt_tokens)

        text = text.strip()
        if one_line:
            return text.splitlines()[0] if text.splitlines() else text
        return text

    def _model_name(self) -> str:
        if self.model != "auto":
            return self.model
        if self._resolved_model:
            return self._resolved_model
        try:
            response = self._get_json("/models")
            models = response.get("data") if isinstance(response, Mapping) else None
            if isinstance(models, list):
                for item in models:
                    if isinstance(item, Mapping) and item.get("id"):
                        self._resolved_model = str(item["id"])
                        self.name = self._resolved_model
                        return self._resolved_model
        except Exception:
            pass
        self._resolved_model = "Qwen3.6-27B"
        return self._resolved_model

    def _get_json(self, path: str) -> Dict[str, Any]:
        request = urllib.request.Request(
            self.base_url + path,
            method="GET",
            headers=self._headers(),
        )
        return self._open_json(request)

    def _post_json(self, path: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        optional_payload = dict(payload)
        network_attempt = 0
        compatibility_downgrade_used = False
        while True:
            request = urllib.request.Request(
                self.base_url + path,
                data=json.dumps(optional_payload, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers=self._headers(),
            )
            try:
                return self._open_json(request)
            except urllib.error.HTTPError as exc:
                # Older SGLang OpenAI shims may reject optional JSON-mode or
                # chat-template fields. Retry once with the core request only.
                # This protocol downgrade is immediate and does not consume the
                # configured network-retry budget, which is zero in the formal
                # runtime profile.
                if exc.code in {400, 404, 422} and (
                    "response_format" in optional_payload or "chat_template_kwargs" in optional_payload
                ) and not compatibility_downgrade_used:
                    optional_payload.pop("response_format", None)
                    optional_payload.pop("chat_template_kwargs", None)
                    compatibility_downgrade_used = True
                    continue
                if network_attempt >= self.max_retries:
                    raise RuntimeError(_http_error_message(exc)) from exc
            except (OSError, TimeoutError, ValueError) as exc:
                if network_attempt >= self.max_retries:
                    raise RuntimeError("SGLang request failed: {}".format(exc)) from exc
            network_attempt += 1
            time.sleep(min(1.0, 0.2 * network_attempt))

    def _open_json(self, request: urllib.request.Request) -> Dict[str, Any]:
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            raw = response.read().decode("utf-8")
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("SGLang response was not a JSON object")
        return value

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": "Bearer {}".format(self.api_key),
            "Content-Type": "application/json",
        }


def _http_error_message(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace")[:800]
    except Exception:
        body = ""
    return "SGLang HTTP {}: {}".format(exc.code, body or exc.reason)


def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


# The benchmark loader expects this public name.  The concrete class name is
# intentionally not ``TPCLLM`` because legacy code treats that class as a
# no-op placeholder when deciding whether LLM supervision is available.
TPCLLM = SGLangLLM


__all__ = ["SGLangLLM", "TPCLLM"]
