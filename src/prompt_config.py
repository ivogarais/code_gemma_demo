from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class PromptExample(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    user: str
    json_payload: dict[str, Any] = Field(alias="json")


class PromptModelSpec(BaseModel):
    name: str
    description: str
    actions: list[str]


class RouterPromptConfig(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    preamble: list[str]
    schema_text: str = Field(alias="schema")
    rules: list[str]
    examples: list[PromptExample]
    models: list[PromptModelSpec]


def load_router_prompt_config(
    config_dir: Path | None = None,
    config_name: str = "router",
) -> RouterPromptConfig:
    if config_dir is None:
        config_dir = Path(__file__).resolve().parents[1] / "config"

    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=config_name)

    data = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(data, dict):
        raise ValueError("Router config must be a mapping.")

    try:
        return RouterPromptConfig.model_validate(data)
    except ValidationError as exc:
        message = exc.errors()[0].get("msg", "Invalid router config")
        raise ValueError(message) from exc
