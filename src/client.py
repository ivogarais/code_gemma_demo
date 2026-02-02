from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.model_calls import validate_model_payload
from src.models import ModelError, ModelRegistry, ModelRequest, default_registry
from src.router import FunctionGemmaRouter


@dataclass
class ClientResponse:
    text: str
    model: str
    action: str
    raw: dict[str, Any] | None = None
    error: str | None = None
    trace: dict[str, Any] | None = None


class ChatClient:
    def __init__(
        self,
        registry: ModelRegistry | None = None,
        router: FunctionGemmaRouter | None = None,
        use_router: bool = True,
    ) -> None:
        self.registry = registry or default_registry()
        self.router = router or FunctionGemmaRouter()
        self.use_router = use_router

    def list_models(self):
        return self.registry.list_models()

    def handle(self, user_input: str) -> ClientResponse:
        text = user_input.strip()
        trace: dict[str, Any] = {"input": user_input}
        if not text:
            return ClientResponse(
                text="Please enter a request.",
                model="system",
                action="error",
                error="empty_input",
                trace={**trace, "input_mode": "empty"},
            )

        payload, error = self._parse_json_payload(text)
        if error:
            return ClientResponse(
                text=error,
                model="system",
                action="error",
                error="invalid_json",
                trace={**trace, "input_mode": "json", "payload": payload},
            )

        if payload is not None:
            trace["input_mode"] = "json"
            trace["payload"] = payload
            request, error = self._request_from_payload(payload, text)
            if error:
                return ClientResponse(
                    text=error,
                    model="system",
                    action="error",
                    error="invalid_payload",
                    trace=trace,
                )
        elif self.use_router and self.router is not None:
            trace["input_mode"] = "router"
            router_result = self.router.route(text, self.registry.list_models())
            trace["router_output"] = router_result.raw_text
            trace["router_payload"] = router_result.payload
            if router_result.error:
                return ClientResponse(
                    text=router_result.error,
                    model="router",
                    action="error",
                    error="router_error",
                    trace=trace,
                )

            request, error = self._request_from_payload(router_result.payload or {}, text)
            if error:
                return ClientResponse(
                    text=error,
                    model="router",
                    action="error",
                    error="invalid_payload",
                    trace=trace,
                )
        else:
            trace["input_mode"] = "text"
            request = self._request_from_text(text)

        try:
            trace["request"] = {
                "model": request.model,
                "action": request.action,
                "payload": request.payload,
            }
            trace["tools"] = self._tools_for_request(request)
            model = self.registry.route(request)
            response = model.run(request)
        except ModelError as exc:
            return ClientResponse(
                text=str(exc),
                model=request.model or "unknown",
                action=request.action,
                error="model_error",
                trace=trace,
            )
        except Exception as exc:  # pragma: no cover - safety net
            return ClientResponse(
                text=f"Unexpected error: {exc}",
                model=request.model or "unknown",
                action=request.action,
                error="unexpected_error",
                trace=trace,
            )

        trace["response"] = {
            "text": response.text,
        }
        if response.raw:
            trace["response"]["raw_keys"] = sorted(response.raw.keys())

        return ClientResponse(
            text=response.text,
            model=model.name,
            action=request.action,
            raw=response.raw,
            trace=trace,
        )

    def _parse_json_payload(self, text: str) -> tuple[dict[str, Any] | None, str | None]:
        candidate = self._extract_json_candidate(text)
        if candidate is None:
            return None, None

        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return (
                None,
                f"Invalid JSON: {exc.msg} at line {exc.lineno}, column {exc.colno}.",
            )

        if not isinstance(payload, dict):
            return None, "JSON payload must be an object."

        return payload, None

    def _extract_json_candidate(self, text: str) -> str | None:
        stripped = text.strip()
        if stripped.startswith("```"):
            start = stripped.find("\n")
            end = stripped.rfind("```")
            if start == -1 or end == -1 or end <= start:
                return None
            return stripped[start:end].strip()

        if stripped.startswith("{"):
            return stripped

        return None

    def _request_from_payload(
        self, payload: dict[str, Any], raw_text: str
    ) -> tuple[ModelRequest | None, str | None]:
        model_name = payload.get("model")
        action = payload.get("action")

        function_name = payload.get("function") or payload.get("name") or payload.get("tool")
        if isinstance(function_name, str) and function_name:
            if "." in function_name:
                model_name, action = function_name.split(".", 1)
            else:
                action = function_name

        arguments = payload.get("arguments") or payload.get("args") or {}
        if arguments and not isinstance(arguments, dict):
            return None, "'arguments' must be a JSON object."

        merged_payload: dict[str, Any] = {}
        if isinstance(arguments, dict):
            merged_payload.update(arguments)

        for key in ("title", "query", "text", "input"):
            if key in payload and key not in merged_payload:
                merged_payload[key] = payload[key]

        if not action or not isinstance(action, str):
            return None, "JSON payload must include an 'action' or 'function'."

        if not isinstance(model_name, str) or not model_name.strip():
            model_name = self._default_model_name()

        normalized_arguments = self._coerce_arguments(action, merged_payload)
        payload_obj = {
            "model": model_name,
            "action": action,
            "arguments": normalized_arguments,
        }

        validated_payload, error = validate_model_payload(payload_obj)
        if error:
            return None, error

        return (
            ModelRequest(
                action=validated_payload["action"],
                payload=validated_payload["arguments"],
                raw_text=raw_text,
                model=validated_payload["model"],
            ),
            None,
        )

    def _default_model_name(self) -> str | None:
        models = self.registry.list_models()
        return models[0].name if models else None

    def _coerce_arguments(self, action: str, arguments: dict[str, Any]) -> dict[str, Any]:
        action_lower = action.lower()
        if action_lower in {"summary", "metadata"} and "title" not in arguments:
            for key in ("query", "text", "input"):
                if key in arguments and arguments[key]:
                    arguments["title"] = arguments[key]
                    break

        if action_lower == "search" and "query" not in arguments:
            for key in ("title", "text", "input"):
                if key in arguments and arguments[key]:
                    arguments["query"] = arguments[key]
                    break

        return arguments

    def _tools_for_request(self, request: ModelRequest) -> list[dict[str, Any]]:
        if request.model != "wiki":
            return []

        action = request.action.lower()
        if action == "summary":
            return [
                {
                    "tool": "wikipedia_rest",
                    "endpoint": "/page/summary/{title}",
                }
            ]
        if action == "search":
            return [
                {
                    "tool": "mediawiki_rest",
                    "endpoint": "/search/page",
                }
            ]
        if action == "metadata":
            return [
                {
                    "tool": "mediawiki_rest",
                    "endpoint": "/page/{title}/with_html",
                }
            ]

        return []

    def _request_from_text(self, text: str) -> ModelRequest:
        action, value = self._parse_prefixed_action(text)
        payload_key = "query" if action == "search" else "title"
        return ModelRequest(action=action, payload={payload_key: value}, raw_text=text)

    def _parse_prefixed_action(self, text: str) -> tuple[str, str]:
        raw = text.strip()
        lowered = raw.lower()
        for action in ("summary", "search", "metadata"):
            prefix = f"{action}:"
            if lowered.startswith(prefix):
                value = raw[len(prefix) :].strip()
                if not value:
                    value = raw
                return action, value

        return "search", raw
