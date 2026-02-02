from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models import ModelInfo
from src.prompt_config import RouterPromptConfig, load_router_prompt_config


DEFAULT_MODEL_ID = "google/functiongemma-270m-it"


@dataclass
class RouterResult:
    payload: dict[str, Any] | None
    error: str | None
    raw_text: str | None


class FunctionGemmaRouter:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        max_new_tokens: int = 160,
        prompt_config: RouterPromptConfig | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self._tokenizer = None
        self._model = None
        self.prompt_config = prompt_config or load_router_prompt_config()
        if not self.prompt_config.models:
            raise ValueError("Router config must include at least one model.")

    def route(self, user_input: str, models: list[ModelInfo]) -> RouterResult:
        prompt_models = self._config_model_infos()
        registry_names = {model.name for model in models}
        missing = [model.name for model in prompt_models if model.name not in registry_names]
        if missing:
            missing_list = ", ".join(missing)
            return RouterResult(
                None,
                f"Router config references unknown models: {missing_list}.",
                None,
            )

        system_prompt = self._build_system_prompt(prompt_models)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]

        try:
            raw_text = self._generate(messages)
        except Exception as exc:  # pragma: no cover - model load/runtime
            return RouterResult(None, f"Router error: {exc}", None)

        payload, error = self._parse_json(raw_text)
        if error:
            retry_messages = [
                *messages,
                {"role": "assistant", "content": raw_text},
                {
                    "role": "user",
                    "content": (
                        "Return ONLY the JSON object for the router schema. "
                        "No prose, no markdown, no extra keys."
                    ),
                },
            ]
            try:
                retry_text = self._generate(retry_messages)
            except Exception as exc:  # pragma: no cover - model load/runtime
                return RouterResult(None, f"Router error: {exc}", raw_text)

            payload, error = self._parse_json(retry_text)
            if error:
                return RouterResult(None, error, retry_text)

        normalized = self._normalize_payload(payload, prompt_models)
        return RouterResult(normalized, None, raw_text)

    def _ensure_model(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return

        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        model = AutoModelForCausalLM.from_pretrained(self.model_id)

        if torch.cuda.is_available():
            model = model.to("cuda")

        self._tokenizer = tokenizer
        self._model = model

    def _generate(self, messages: list[dict[str, str]]) -> str:
        self._ensure_model()
        tokenizer = self._tokenizer
        model = self._model
        if tokenizer is None or model is None:
            raise RuntimeError("Router model failed to initialize.")

        inputs = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)

        outputs = model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

        return tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[-1] :],
            skip_special_tokens=True,
        ).strip()

    def _build_system_prompt(self, models: list[ModelInfo]) -> str:
        config = self.prompt_config
        lines: list[str] = []
        lines.extend(config.preamble)
        lines.append("Schema:")
        lines.append(config.schema_text)
        lines.append("Rules:")
        lines.extend(f"- {rule}" for rule in config.rules)
        lines.append("Few-shot examples (user -> JSON):")
        for example in config.examples:
            lines.append(f'User: "{example.user}"')
            lines.append(f"JSON: {json.dumps(example.json_payload, ensure_ascii=True)}")
        lines.append("Available models:")

        for model in models:
            actions = ", ".join(model.actions) if model.actions else "(none)"
            lines.append(f"- {model.name}: actions={actions}; {model.description}")

        return "\n".join(lines)

    def _parse_json(self, text: str) -> tuple[dict[str, Any] | None, str | None]:
        candidate = self._extract_json_candidate(text)
        if candidate is None:
            return None, "Router did not return JSON."

        decoder = json.JSONDecoder()
        try:
            payload, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError as exc:
            return (
                None,
                f"Router JSON invalid: {exc.msg} at line {exc.lineno}, column {exc.colno}.",
            )

        if not isinstance(payload, dict):
            return None, "Router JSON must be an object."

        return payload, None

    def _config_model_infos(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                name=spec.name,
                display_name=spec.name,
                actions=tuple(spec.actions),
                description=spec.description,
            )
            for spec in self.prompt_config.models
        ]

    def _normalize_payload(
        self, payload: dict[str, Any], models: list[ModelInfo]
    ) -> dict[str, Any]:
        model_map = {model.name: model for model in models}
        default_model = next(iter(model_map), None)

        model_name = payload.get("model")
        if not isinstance(model_name, str):
            model_name = None
        else:
            model_name = model_name.strip()
            if model_name in {"", "<model>"}:
                model_name = None
            if model_name not in model_map:
                model_name = None

        if model_name is None:
            model_name = default_model

        action = payload.get("action")
        if not isinstance(action, str) or not action.strip():
            action = "search"
        action = action.strip().lower()

        model_info = model_map.get(model_name) if model_name else None
        if model_info and action not in model_info.actions:
            if "search" in model_info.actions:
                action = "search"
            elif model_info.actions:
                action = model_info.actions[0]

        arguments = payload.get("arguments") or payload.get("args") or {}
        if not isinstance(arguments, dict):
            arguments = {}

        for key in ("title", "query", "text", "input"):
            if key in payload and key not in arguments:
                arguments[key] = payload[key]

        if action in {"summary", "metadata"} and "title" not in arguments:
            for key in ("query", "text", "input"):
                if key in arguments and arguments[key]:
                    arguments["title"] = arguments[key]
                    break

        if action == "search" and "query" not in arguments:
            for key in ("title", "text", "input"):
                if key in arguments and arguments[key]:
                    arguments["query"] = arguments[key]
                    break

        return {"model": model_name, "action": action, "arguments": arguments}

    def _extract_json_candidate(self, text: str) -> str | None:
        stripped = text.strip()
        if stripped.startswith("```"):
            start = stripped.find("\n")
            end = stripped.rfind("```")
            if start == -1 or end == -1 or end <= start:
                return None
            stripped = stripped[start:end].strip()

        start = stripped.find("{")
        if start == -1:
            return None
        return stripped[start:]
