import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from rich.console import Console, Group
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import run_agent
from app.observability import configure_observability
from app.schemas import (
    AgentResponse,
    SemanticAnswer,
    SupplyChainImpactResponse,
    ToolName,
)


console = Console()


PRESETS: dict[str, str] = {
    "breaking-point": (
        "If SealPro goes offline due to a geopolitical disruption, which final products "
        "are at risk, through which sub-assemblies, and are there alternate suppliers "
        "for the hydraulic seal?"
    ),
    "component-lookup": (
        "What is component HS-003 and which suppliers ship it? Give me their lead times."
    ),
    "country-lookup": (
        "How many suppliers do we have in Germany and what components do they supply?"
    ),
    "bom-lookup": (
        "What sub-assemblies and components go into the WA-200 Wing Assembly?"
    ),
    "semantic": (
        "Tell me about carbon fiber sheets — what kind of material is it and where is "
        "it typically used in aerospace?"
    ),
    "both": (
        "Tell me about the hydraulic seal HS-003 — what material is it made of in general, "
        "and also list every supplier that ships it with their lead times."
    ),
}


NOISY_LOGGERS = (
    "httpx", "httpcore", "neo4j", "neo4j.notifications", "neo4j.pool",
    "openai", "anthropic", "chromadb", "urllib3",
)


def configure_demo_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-14s  %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def risk_color(level: str) -> str:
    return {"low": "green", "medium": "yellow", "high": "red", "critical": "bright_red"}.get(level, "white")


def print_header(query: str, mode: str) -> None:
    body = f"[bold]Query:[/]  {query}\n[bold]Mode:[/]   {mode}"
    console.print(Panel(body, title="[bold cyan]SkyLine Aerospace — Supply-Chain Agent[/]", border_style="cyan"))


def print_router(resp: AgentResponse) -> None:
    r = resp.router
    body = (
        f"[bold]Chosen tool:[/]  [yellow]{r.chosen_tool.value}[/]\n"
        f"[bold]Confidence:[/]   {r.confidence:.2f}\n"
        f"[bold]Signals:[/]      {', '.join(r.query_signals) if r.query_signals else '(none)'}\n\n"
        f"[bold]Reasoning:[/]\n{r.reasoning}"
    )
    console.print(Panel(body, title="[bold magenta]Reason node  -  RouterDecision[/]", border_style="magenta"))


def print_tool_execution(resp: AgentResponse) -> None:
    te = resp.tool_execution
    body = Syntax(te.raw_result_preview[:2000], "json", theme="monokai", word_wrap=True)
    title = f"[bold blue]Tool execution: {te.tool.value}  -  {te.latency_ms:.0f}ms[/]"
    console.print(Panel(body, title=title, border_style="blue"))


def render_impact(fa: SupplyChainImpactResponse) -> Group:
    header_lines = [
        f"[bold red]Disrupted supplier:[/]   {fa.disrupted_supplier}",
        f"[bold]Affected component:[/]   {fa.affected_component_name}  ({fa.affected_component_id})",
        f"[bold]Overall risk:[/]         [bold {risk_color(fa.overall_risk.value)}]{fa.overall_risk.value.upper()}[/]",
    ]

    prods = Table(title="Affected products (multi-hop traversal)", header_style="bold")
    prods.add_column("Product ID")
    prods.add_column("Name")
    prods.add_column("Via sub-assembly")
    prods.add_column("Monthly demand", justify="right")
    for p in fa.affected_products:
        prods.add_row(
            p.product_id,
            p.product_name,
            f"{p.via_subassembly_name} ({p.via_subassembly_id})",
            str(p.monthly_demand_units),
        )

    alts = Table(title="Alternate suppliers (reverse traversal)", header_style="bold")
    alts.add_column("Supplier ID")
    alts.add_column("Name")
    alts.add_column("Country")
    alts.add_column("Lead time (wk)", justify="right")
    alts.add_column("Risk")
    if not fa.alternate_suppliers:
        alts.add_row("[bright_red]NONE[/]", "[bright_red]single point of failure[/]", "", "", "")
    for a in fa.alternate_suppliers:
        alts.add_row(
            a.supplier_id,
            a.supplier_name,
            a.country,
            str(a.lead_time_weeks),
            f"[{risk_color(a.risk_rating.value)}]{a.risk_rating.value}[/]",
        )

    summary = f"\n[bold]Summary:[/]\n{fa.summary}"
    return Group("\n".join(header_lines), "", prods, "", alts, summary)


def render_semantic(fa: SemanticAnswer) -> str:
    sources = "\n  - " + "\n  - ".join(fa.sources) if fa.sources else "  (none)"
    return f"{fa.answer}\n\n[bold]Sources:[/]{sources}"


def print_final_answer(resp: AgentResponse) -> None:
    fa = resp.final_answer
    if isinstance(fa, SupplyChainImpactResponse):
        body = render_impact(fa)
    else:
        body = render_semantic(fa)
    console.print(Panel(body, title="[bold green]Synthesize node  -  Pydantic-validated final answer[/]", border_style="green"))


def print_metrics(resp: AgentResponse) -> None:
    tu = resp.token_usage
    t = Table(show_header=False, box=None)
    t.add_column(style="bold")
    t.add_column()
    t.add_row("Total latency", f"{resp.total_latency_ms:.0f} ms")
    t.add_row("Tool latency", f"{resp.tool_execution.latency_ms:.0f} ms")
    t.add_row("Model", tu.model)
    t.add_row("LLM calls", str(tu.llm_calls))
    t.add_row("Input tokens", f"{tu.input_tokens:,}")
    t.add_row("Output tokens", f"{tu.output_tokens:,}")
    t.add_row("Total tokens", f"{tu.total_tokens:,}")
    t.add_row("Cost (USD)", f"${tu.cost_usd:.4f}")
    console.print(Panel(t, title="[bold cyan]Metrics[/]", border_style="cyan"))


def print_scratchpad(resp: AgentResponse) -> None:
    if len(resp.scratchpad) <= 1:
        return
    t = Table(title=f"ReAct scratchpad — {resp.iterations} iteration(s)", header_style="bold")
    t.add_column("#", justify="right")
    t.add_column("Action")
    t.add_column("Latency", justify="right")
    t.add_column("Thought (truncated)")
    for s in resp.scratchpad:
        thought = s.thought if len(s.thought) <= 90 else s.thought[:87] + "..."
        t.add_row(
            str(s.iteration + 1),
            f"[yellow]{s.action.value}[/]",
            f"{s.tool_latency_ms:.0f}ms",
            thought,
        )
    finish = resp.finish_reasoning or "(natural finish)"
    console.print(Panel(t, title="[bold magenta]ReAct loop trace[/]", subtitle=f"finish: {finish}", border_style="magenta"))


async def run_one(query: str, forced: ToolName | None, react: bool = False) -> AgentResponse:
    mode_bits = []
    mode_bits.append(f"forced = {forced.value}" if forced else "autonomous routing")
    mode_bits.append("ReAct loop (max 3 iters)" if react else "one-shot")
    mode = " | ".join(mode_bits)
    print_header(query, mode)
    console.rule("[dim]live agent trace[/]", style="dim")
    resp = await run_agent(
        query,
        forced_tool=forced,
        endpoint="demo",
        max_iterations=3 if react else 1,
    )
    console.rule("[dim]end of trace[/]", style="dim")
    console.print()
    print_router(resp)
    print_scratchpad(resp)
    print_tool_execution(resp)
    print_final_answer(resp)
    print_metrics(resp)
    return resp


async def run_compare(query: str, react: bool = False) -> None:
    mode = (
        "head-to-head ReAct (vector-start || graph-start)"
        if react
        else "head-to-head one-shot (pure vector || pure graph)"
    )
    print_header(query, mode)
    console.rule("[dim]live agent trace (interleaved)[/]", style="dim")
    max_iter = 3 if react else 1
    vector_resp, graph_resp = await asyncio.gather(
        run_agent(query, forced_tool=ToolName.VECTOR, endpoint="demo.compare.vector", max_iterations=max_iter),
        run_agent(query, forced_tool=ToolName.GRAPH, endpoint="demo.compare.graph", max_iterations=max_iter),
    )
    console.rule("[dim]end of trace[/]", style="dim")
    console.print()

    console.print(Panel("[bold]VECTOR-START PIPELINE[/]", border_style="bright_blue"))
    print_router(vector_resp)
    print_scratchpad(vector_resp)
    print_tool_execution(vector_resp)
    print_final_answer(vector_resp)
    print_metrics(vector_resp)

    console.print(Panel("[bold]GRAPH-START PIPELINE[/]", border_style="bright_green"))
    print_router(graph_resp)
    print_scratchpad(graph_resp)
    print_tool_execution(graph_resp)
    print_final_answer(graph_resp)
    print_metrics(graph_resp)

    total_cost = vector_resp.token_usage.cost_usd + graph_resp.token_usage.cost_usd
    total_tokens = vector_resp.token_usage.total_tokens + graph_resp.token_usage.total_tokens
    v_seq = " → ".join(s.action.value for s in vector_resp.scratchpad) or "(none)"
    g_seq = " → ".join(s.action.value for s in graph_resp.scratchpad) or "(none)"
    verdict_body = (
        f"[bold]Vector-start:[/]  {vector_resp.iterations} iter(s)  [{v_seq}]  "
        f"total {vector_resp.total_latency_ms:.0f}ms  /  cost ${vector_resp.token_usage.cost_usd:.4f}\n"
        f"[bold]Graph-start:[/]   {graph_resp.iterations} iter(s)  [{g_seq}]  "
        f"total {graph_resp.total_latency_ms:.0f}ms  /  cost ${graph_resp.token_usage.cost_usd:.4f}\n"
        f"[bold]Both:[/]          ${total_cost:.4f}  /  {total_tokens:,} tokens"
    )
    console.print(Panel(verdict_body, title="[bold yellow]Verdict[/]", border_style="yellow"))


def parse_tool(s: str) -> ToolName | None:
    s = s.lower()
    if s == "auto":
        return None
    if s in ("graph", "graph_tool"):
        return ToolName.GRAPH
    if s in ("vector", "vector_tool"):
        return ToolName.VECTOR
    if s in ("both", "both_tools"):
        return ToolName.BOTH
    raise ValueError(f"unknown tool: {s}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="demo",
        description="Run the supply-chain agent in the terminal and see every ReAct step.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m scripts.demo --preset breaking-point\n"
            "  python -m scripts.demo --preset breaking-point --compare\n"
            "  python -m scripts.demo \"What is HS-003?\" --tool graph\n"
            "  python -m scripts.demo --list-presets\n"
        ),
    )
    p.add_argument("query", nargs="?", help="the user query (or use --preset)")
    p.add_argument("--tool", choices=["auto", "graph", "vector", "both"], default="auto",
                   help="force a specific tool (default: auto = let the agent decide)")
    p.add_argument("--compare", action="store_true",
                   help="run both pipelines concurrently and print verdict")
    p.add_argument("--react", action="store_true",
                   help="enable ReAct loop (max 3 iters, agent can switch tools). default: one-shot.")
    p.add_argument("--preset", choices=list(PRESETS.keys()),
                   help="use a canonical demo query")
    p.add_argument("--list-presets", action="store_true",
                   help="print available presets and exit")
    return p


async def main() -> None:
    args = build_argparser().parse_args()

    if args.list_presets:
        for name, q in PRESETS.items():
            console.print(f"[bold cyan]{name:<18}[/] {q}")
        return

    query = args.query if args.query else (PRESETS[args.preset] if args.preset else None)
    if query is None:
        build_argparser().error("either provide a query or pass --preset NAME")

    configure_demo_logging()
    configure_observability()

    if args.compare:
        await run_compare(query, react=args.react)
    else:
        await run_one(query, parse_tool(args.tool), react=args.react)


if __name__ == "__main__":
    asyncio.run(main())
