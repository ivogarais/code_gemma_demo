from .base import BaseModel, ModelError, ModelInfo, ModelRegistry, ModelRequest, ModelResponse
from .wiki import WikiKnowledgeModel


def default_registry() -> ModelRegistry:
    return ModelRegistry([WikiKnowledgeModel()])


__all__ = [
    "BaseModel",
    "ModelError",
    "ModelInfo",
    "ModelRegistry",
    "ModelRequest",
    "ModelResponse",
    "WikiKnowledgeModel",
    "default_registry",
]
