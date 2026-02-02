from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


class ModelError(RuntimeError):
    """Raised when a model cannot fulfill a request."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    display_name: str
    actions: tuple[str, ...]
    description: str


@dataclass
class ModelRequest:
    action: str
    payload: dict[str, Any]
    raw_text: str
    model: str | None = None


@dataclass
class ModelResponse:
    text: str
    raw: dict[str, Any] | None = None


class BaseModel:
    name: str = ""
    display_name: str = ""
    actions: tuple[str, ...] = ()
    description: str = ""

    def run(self, request: ModelRequest) -> ModelResponse:
        raise NotImplementedError


class ModelRegistry:
    def __init__(self, models: Iterable[BaseModel]):
        self._models: dict[str, BaseModel] = {}
        for model in models:
            if not model.name:
                raise ValueError("Model name is required")
            self._models[model.name] = model

    def list_models(self) -> list[ModelInfo]:
        return [
            ModelInfo(
                name=model.name,
                display_name=model.display_name or model.name,
                actions=model.actions,
                description=model.description,
            )
            for model in self._models.values()
        ]

    def get(self, name: str) -> BaseModel | None:
        return self._models.get(name)

    def route(self, request: ModelRequest) -> BaseModel:
        if request.model:
            model = self._models.get(request.model)
            if not model:
                raise ModelError(f"Unknown model '{request.model}'.")
            return model
        if not self._models:
            raise ModelError("No models are registered.")
        return next(iter(self._models.values()))
