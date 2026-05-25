import asyncio
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.observability import configure_observability
from app.schemas import ToolName

from scripts.demo import (
    PRESETS,
    configure_demo_logging,
    parse_tool,
    run_compare,
    run_one,
)


console = Console()


HELP_TEXT = """
[bold cyan]Commands[/]
  [yellow]/tool[/] <auto|graph|vector|both>   Force a tool (or auto-route)
  [yellow]/compare[/] <on|off>                Toggle head-to-head mode (runs vector || graph)
  [yellow]/react[/] <on|off>                  Toggle ReAct loop (max 3 iters, agent can switch tools)
  [yellow]/preset[/] <name>                   Queue a built-in preset query
  [yellow]/presets[/]                         List available presets
  [yellow]/status[/]                          Show current mode
  [yellow]/help[/]                            This help
  [yellow]/quit[/] or [yellow]/exit[/]        Leave the session (Ctrl+D works too)

Any line that doesn't start with [yellow]/[/] is treated as a query and runs through the agent.
"""


def banner(state: dict) -> None:
    forced = state["forced"].value if state["forced"] else "auto"
    body = (
        "[bold cyan]SkyLine Supply-Chain Agent — Interactive Session[/]\n\n"
        f"[bold]Tool:[/]     {forced}\n"
        f"[bold]Compare:[/]  {'ON' if state['compare'] else 'OFF'}\n"
        f"[bold]ReAct:[/]    {'ON (loop)' if state['react'] else 'OFF (one-shot)'}\n\n"
        "[dim]Type [yellow]/help[/] for commands, [yellow]/quit[/] to exit[/]"
    )
    console.print(Panel(body, border_style="cyan"))


def print_status(state: dict) -> None:
    forced = state["forced"].value if state["forced"] else "auto"
    console.print(
        f"[green]tool=[/] {forced}   "
        f"[green]compare=[/] {'ON' if state['compare'] else 'OFF'}   "
        f"[green]react=[/] {'ON' if state['react'] else 'OFF'}"
    )


def handle_command(cmd: str, state: dict) -> bool:
    parts = cmd.strip().split(maxsplit=1)
    name = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if name in ("/quit", "/exit"):
        console.print("[dim]bye[/]")
        return True

    if name == "/help":
        console.print(HELP_TEXT)
        return False

    if name == "/status":
        print_status(state)
        return False

    if name == "/tool":
        try:
            state["forced"] = parse_tool(arg or "auto")
            print_status(state)
        except ValueError as exc:
            console.print(f"[red]{exc}[/]")
        return False

    if name == "/compare":
        if arg.lower() in ("on", "true", "1"):
            state["compare"] = True
        elif arg.lower() in ("off", "false", "0"):
            state["compare"] = False
        else:
            state["compare"] = not state["compare"]
        print_status(state)
        return False

    if name == "/react":
        if arg.lower() in ("on", "true", "1"):
            state["react"] = True
        elif arg.lower() in ("off", "false", "0"):
            state["react"] = False
        else:
            state["react"] = not state["react"]
        print_status(state)
        return False

    if name == "/preset":
        if arg in PRESETS:
            state["pending_query"] = PRESETS[arg]
            console.print(f"[cyan]queued preset [bold]{arg}[/]:[/] {PRESETS[arg]}")
        else:
            console.print(f"[red]unknown preset '{arg}'. Try /presets[/]")
        return False

    if name == "/presets":
        for n, q in PRESETS.items():
            console.print(f"  [bold cyan]{n:<18}[/] {q[:90]}{'...' if len(q) > 90 else ''}")
        return False

    console.print(f"[red]unknown command: {name}. Try /help[/]")
    return False


async def read_line(prompt: str) -> str:
    return await asyncio.to_thread(input, prompt)


async def main() -> None:
    configure_demo_logging()
    configure_observability()

    state: dict = {"forced": None, "compare": False, "react": False, "pending_query": None}
    banner(state)

    while True:
        try:
            if state["pending_query"]:
                line = state["pending_query"]
                state["pending_query"] = None
                console.print(f"\n[dim]>>>[/] [bold]{line}[/]")
            else:
                forced = state["forced"].value if state["forced"] else "auto"
                cmp_tag = " /compare" if state["compare"] else ""
                react_tag = " /react" if state["react"] else ""
                line = (await read_line(f"\n[{forced}{cmp_tag}{react_tag}] > ")).strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]bye[/]")
            break

        if not line:
            continue

        if line.startswith("/"):
            if handle_command(line, state):
                break
            continue

        try:
            if state["compare"]:
                await run_compare(line, react=state["react"])
            else:
                await run_one(line, state["forced"], react=state["react"])
        except KeyboardInterrupt:
            console.print("[yellow]interrupted[/]")
        except Exception as exc:
            console.print(f"[red]error: {type(exc).__name__}: {exc}[/]")


if __name__ == "__main__":
    asyncio.run(main())
