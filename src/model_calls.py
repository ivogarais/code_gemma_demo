from __future__ import annotations

from typing import Any, Literal, Union

from pydantic import BaseModel, TypeAdapter, ValidationError


class WikiTitleArgs(BaseModel):
    title: str


class WikiSearchArgs(BaseModel):
    query: str


class WikiSummaryCall(BaseModel):
    model: Literal["wiki"]
    action: Literal["summary"]
    arguments: WikiTitleArgs


class WikiSearchCall(BaseModel):
    model: Literal["wiki"]
    action: Literal["search"]
    arguments: WikiSearchArgs


class WikiMetadataCall(BaseModel):
    model: Literal["wiki"]
    action: Literal["metadata"]
    arguments: WikiTitleArgs


WikiCall = Union[WikiSummaryCall, WikiSearchCall, WikiMetadataCall]
_WIKI_CALL_ADAPTER = TypeAdapter(WikiCall)


def validate_model_payload(
    payload: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    model_name = payload.get("model")
    if model_name == "wiki":
        try:
            call = _WIKI_CALL_ADAPTER.validate_python(payload)
        except ValidationError as exc:
            issue = exc.errors()[0]
            field = ".".join(str(item) for item in issue.get("loc", []))
            message = issue.get("msg", "Invalid wiki payload")
            return None, f"Wiki payload invalid at '{field}': {message}."
        return call.model_dump(), None

    return payload, None


