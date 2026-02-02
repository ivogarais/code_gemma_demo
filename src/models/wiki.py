from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from .base import BaseModel, ModelError, ModelRequest, ModelResponse


DEFAULT_USER_AGENT = "code-gemma-demo/0.1 (learning project)"


class WikiKnowledgeModel(BaseModel):
    name = "wiki"
    display_name = "Wiki Knowledge & Facts"
    actions = ("summary", "search", "metadata")
    description = "Wikipedia summaries, search results, and page metadata."

    def __init__(
        self,
        rest_base: str = "https://en.wikipedia.org/api/rest_v1",
        mediawiki_base: str = "https://en.wikipedia.org/w/rest.php/v1",
        user_agent: str = DEFAULT_USER_AGENT,
        timeout_s: int = 10,
    ) -> None:
        self.rest_base = rest_base.rstrip("/")
        self.mediawiki_base = mediawiki_base.rstrip("/")
        self.user_agent = user_agent
        self.timeout_s = timeout_s

    def run(self, request: ModelRequest) -> ModelResponse:
        action = request.action.lower().strip()
        if action not in self.actions:
            raise ModelError(
                f"Action '{action}' not supported. Available: {', '.join(self.actions)}"
            )

        if action == "summary":
            title = self._get_title(request)
            data = self._get_summary(title)
            return ModelResponse(text=self._format_summary(data), raw=data)

        if action == "search":
            query = self._get_query(request)
            data = self._get_search(query)
            return ModelResponse(text=self._format_search(query, data), raw=data)

        if action == "metadata":
            title = self._get_title(request)
            data = self._get_metadata(title)
            return ModelResponse(text=self._format_metadata(data), raw=data)

        raise ModelError(f"Unhandled action '{action}'.")

    def _get_title(self, request: ModelRequest) -> str:
        title = (
            request.payload.get("title")
            or request.payload.get("query")
            or request.payload.get("text")
            or request.payload.get("input")
        )
        if not title or not str(title).strip():
            raise ModelError("A 'title' value is required for this action.")
        return str(title).strip()

    def _get_query(self, request: ModelRequest) -> str:
        query = (
            request.payload.get("query")
            or request.payload.get("title")
            or request.payload.get("text")
            or request.payload.get("input")
        )
        if not query or not str(query).strip():
            raise ModelError("A 'query' value is required for this action.")
        return str(query).strip()

    def _get_summary(self, title: str) -> dict[str, Any]:
        safe_title = quote(title.replace(" ", "_"), safe="")
        url = f"{self.rest_base}/page/summary/{safe_title}"
        return self._request_json(url)

    def _get_search(self, query: str, limit: int = 5) -> dict[str, Any]:
        url = f"{self.mediawiki_base}/search/page"
        return self._request_json(url, {"q": query, "limit": limit})

    def _get_metadata(self, title: str) -> dict[str, Any]:
        safe_title = quote(title.replace(" ", "_"), safe="")
        url = f"{self.mediawiki_base}/page/{safe_title}/with_html"
        return self._request_json(url)

    def _request_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if params:
            url = f"{url}?{urlencode(params)}"

        headers = {
            "User-Agent": self.user_agent,
            "Api-User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        request = Request(url, headers=headers)

        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                payload = response.read().decode("utf-8")
        except HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="ignore")
            message = error_body.strip() or exc.reason
            raise ModelError(f"HTTP {exc.code} from Wikipedia API: {message}") from exc
        except URLError as exc:
            raise ModelError(f"Network error: {exc.reason}") from exc

        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ModelError(f"Invalid JSON response: {exc.msg}") from exc

    def _format_summary(self, data: dict[str, Any]) -> str:
        title = data.get("title") or data.get("displaytitle") or "Unknown title"
        description = data.get("description")
        extract = data.get("extract")

        lines = [title]
        if description:
            lines.append(description)
        lines.append("")
        lines.append(extract or "No summary available.")
        return "\n".join(lines)

    def _format_search(self, query: str, data: dict[str, Any]) -> str:
        results = data.get("pages") or data.get("results") or []
        if not results:
            return f"No results found for '{query}'."

        lines = [f"Top results for '{query}':"]
        for index, item in enumerate(results, start=1):
            title = (
                item.get("title")
                or item.get("key")
                or item.get("matched_title")
                or "Untitled"
            )
            snippet = item.get("description") or item.get("excerpt") or ""
            if snippet:
                lines.append(f"{index}. {title} - {snippet}")
            else:
                lines.append(f"{index}. {title}")
        return "\n".join(lines)

    def _format_metadata(self, data: dict[str, Any]) -> str:
        cleaned = {
            key: value
            for key, value in data.items()
            if key not in {"html", "source", "sections"}
        }

        lines = ["Metadata:"]
        for key in (
            "id",
            "key",
            "title",
            "page_id",
            "revision",
            "latest",
            "language",
            "timestamp",
            "license",
            "content_model",
            "content_format",
            "html_url",
        ):
            if key in cleaned:
                value = cleaned[key]
                if isinstance(value, dict) and "id" in value:
                    value = value["id"]
                lines.append(f"{key}: {value}")

        if len(lines) == 1:
            if cleaned:
                lines.append("Available keys: " + ", ".join(sorted(cleaned.keys())))
            else:
                lines.append("No metadata returned.")

        return "\n".join(lines)
