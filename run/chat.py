from __future__ import annotations

from pathlib import Path
import sys
import json

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.syntax import Syntax
from rich.table import Table

try:
    from src.client import ChatClient
except ModuleNotFoundError:  # Allows running via `python run/chat.py`.
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from src.client import ChatClient


def _render_models_table(client: ChatClient) -> Table:
    table = Table(title="Available Models", header_style="bold cyan")
    table.add_column("Name", style="bold")
    table.add_column("Display")
    table.add_column("Actions")
    table.add_column("Description")

    for model in client.list_models():
        table.add_row(
            model.name,
            model.display_name,
            ", ".join(model.actions),
            model.description,
        )

    return table


def _render_help_panel() -> Panel:
    lines = [
        "Tips:",
        "- Plain text uses FunctionGemma to choose a model/action.",
        "- Prefix with 'summary:' or 'metadata:' for direct lookups.",
        "- Paste JSON to call a function directly.",
        "- Commands: /models, /help, exit",
        "",
        "Example JSON:",
        '{"function":"wiki.summary","arguments":{"title":"Artificial intelligence"}}',
    ]
    return Panel("\n".join(lines), border_style="cyan", title="Help")


def _render_trace_panel(trace: dict) -> Panel:
    payload = json.dumps(trace, indent=2, ensure_ascii=True)
    syntax = Syntax(payload, "json", word_wrap=True)
    return Panel(syntax, border_style="blue", title="Execution Log")


def main() -> None:
    console = Console()
    client = ChatClient()

    console.print(
        Panel.fit(
            "[bold cyan]Wiki Knowledge Chat[/bold cyan]\n[dim]Function-call ready[/dim]",
            border_style="cyan",
        )
    )
    console.print(_render_models_table(client))
    console.print(_render_help_panel())

    while True:
        user_input = Prompt.ask("\n[bold yellow]You[/bold yellow]")
        lowered = user_input.strip().lower()

        if lowered in {"exit", "quit"}:
            console.print("\n[bold cyan]Goodbye![/bold cyan]")
            break

        if lowered == "/models":
            console.print(_render_models_table(client))
            continue

        if lowered == "/help":
            console.print(_render_help_panel())
            continue

        with console.status("[bold green]Working...", spinner="dots"):
            response = client.handle(user_input)

        if response.error:
            console.print(
                Panel(
                    response.text,
                    border_style="red",
                    title="Error",
                )
            )
            if response.trace:
                console.print(_render_trace_panel(response.trace))
            continue

        title = f"{response.model}:{response.action}"
        console.print(Panel(response.text, border_style="green", title=title))
        if response.trace:
            console.print(_render_trace_panel(response.trace))


if __name__ == "__main__":
    main()
