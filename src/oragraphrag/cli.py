"""Typer CLI: setup-db | init-db | graphify | query | sources | export | bench.

The CLI is intentionally thin: it parses args, loads config, and delegates
to the pipeline modules. Heavy lifting lives in pipeline_ingest.py and
pipeline_query.py.
"""

from __future__ import annotations

import asyncio
import functools
import importlib.util
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from oragraphrag.config import Config

app = typer.Typer(
    help="Graph RAG inside one Oracle AI Database: vectors, graph and embeddings.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


def _show_version(value: bool) -> None:
    if value:
        from oragraphrag import __version__

        console.print(f"oragraphrag {__version__}", highlight=False)
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False, "--version", callback=_show_version, is_eager=True, help="Print the version."
    ),
) -> None:
    pass


def _reports_errors(fn: Callable[..., None]) -> Callable[..., None]:
    """Turn the failures a user can act on into one line and exit code 1."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        from oragraphrag.graph import DatabaseError, GraphStoreError
        from oragraphrag.llm import LLMError

        try:
            fn(*args, **kwargs)
        except (GraphStoreError, LLMError) as e:
            err_console.print(f"[red]error:[/red] {escape(str(e))}", soft_wrap=True)
            raise typer.Exit(1) from e
        except DatabaseError as e:
            hint = " Has `oragraphrag init-db` been run?" if "ORA-00942" in str(e) else ""
            err_console.print(f"[red]database error:[/red] {escape(str(e))}{hint}", soft_wrap=True)
            raise typer.Exit(1) from e

    return wrapper


def _load_config(path: Path | None) -> Config:
    """Load Config from explicit path, then ./config.yaml, then defaults."""
    if path is not None:
        if not path.exists():
            console.print(f"[red]config file not found: {path}[/red]")
            raise typer.Exit(1)
        return Config.from_yaml(path)
    default = Path("config.yaml")
    if default.exists():
        return Config.from_yaml(default)
    return Config()


def _resolve_source(source: str | None) -> str | None:
    """Resolve a --source argument to a source_id.

    Accepts either a literal ``src_<hex>`` id (passed through unchanged) or a
    folder path (hashed via ``source_id_for_folder``). ``None`` stays ``None``.
    """
    if source is None:
        return None
    from oragraphrag.memory import source_id_for_folder

    return source if source.startswith("src_") else source_id_for_folder(source)


@app.command("setup-db")
@_reports_errors
def setup_db_cmd(
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
    admin_user: str = typer.Option("SYSTEM", "--admin-user", help="Administrator account."),
) -> None:
    """Create the application user in a new database.

    Reads the administrator password from the ORACLE_ADMIN_PASSWORD environment variable and
    the application user and password from the config. Safe to run again.
    """
    from oragraphrag.graph import GraphStore, GraphStoreError

    admin_password = os.environ.get("ORACLE_ADMIN_PASSWORD", "")
    if not admin_password:
        raise GraphStoreError("ORACLE_ADMIN_PASSWORD is not set")
    cfg = _load_config(config)
    store = GraphStore(cfg)
    created = store.provision_user(admin_password, admin_user=admin_user)
    console.print(
        f"[green]{cfg.oracle.username} {'created' if created else 'updated'}[/green] "
        f"on {cfg.oracle.dsn}"
    )
    if cfg.embeddings.provider != "oracle":
        return
    store.connect()
    try:
        model = cfg.embeddings.oracle.model.upper()
        if model in store.embedding_models():
            console.print(f"[green]{model} is loaded[/green]")
        else:
            console.print(
                f"[yellow]{model} is not in the database yet.[/yellow] "
                "Run scripts/load-model.sh before init-db."
            )
    finally:
        store.close()


@app.command("init-db")
@_reports_errors
def init_db_cmd(
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
    rebuild: bool = typer.Option(False, "--rebuild", help="Drop and recreate schema."),
) -> None:
    """Create tables, vector indexes, the property graph, and ontology axis rows."""
    from oragraphrag.embed import Embedder, build_axis_vectors
    from oragraphrag.graph import GraphStore

    cfg = _load_config(config)

    from oragraphrag.embed_backends import build_embed_backend

    async def _go() -> None:
        store = GraphStore(cfg)
        store.connect()
        try:
            emb = Embedder(cfg, backend=build_embed_backend(cfg, store))
            axes = await build_axis_vectors(emb)
            return store.init_db(
                rebuild=rebuild,
                axis_vectors={k: v.tolist() for k, v in axes.items()},
            )
        finally:
            store.close()

    index = asyncio.run(_go())
    if index != cfg.oracle.vector_index:
        console.print(
            "[yellow]Vector memory is too small for HNSW, so IVF indexes were built.[/yellow] "
            "Raise vector_memory_size, then run init-db --rebuild."
        )
    console.print(f"[green]init-db complete[/green] ({index.upper()} vector indexes)")


@app.command("graphify")
@_reports_errors
def graphify_cmd(
    folder: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder to ingest."),  # noqa: B008
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
    reextract: bool = typer.Option(
        False, "--reextract", help="Remove what this folder contributed, then ingest it again."
    ),
) -> None:
    """Walk a folder and ingest into the property graph."""
    from oragraphrag.embed import Embedder
    from oragraphrag.extract import Extractor
    from oragraphrag.graph import GraphStore
    from oragraphrag.ingest import buffer_spans, walk_folder
    from oragraphrag.llm import LLM
    from oragraphrag.memory import MemoryLayer, source_id_for_folder
    from oragraphrag.pipeline_ingest import IngestPipeline

    cfg = _load_config(config)
    source_id = source_id_for_folder(folder)
    store = GraphStore(cfg)
    store.connect()
    try:
        if reextract:
            store.clear_source(source_id)

        from oragraphrag.embed_backends import build_embed_backend

        emb = Embedder(cfg, backend=build_embed_backend(cfg, store))
        spans = walk_folder(folder)
        bufs = list(
            buffer_spans(
                spans,
                max_tokens=cfg.ingest.span_max_tokens,
                overlap_tokens=cfg.ingest.section_overlap_tokens,
            )
        )

        if importlib.util.find_spec("oracleagentmemory") is not None:
            # An extra index for other agents. It must never block the ingest itself.
            try:
                MemoryLayer(cfg, store).register_source(source_id, str(folder))
            except Exception as mem_err:
                err_console.print(
                    f"[yellow]oracleagentmemory: source not registered: {mem_err}[/yellow]"
                )

        async def _run_ingest() -> dict:
            async with LLM(cfg) as llm:
                extractor = Extractor(llm)
                pipeline = IngestPipeline(
                    cfg=cfg,
                    graph=store,
                    embedder=emb,
                    extractor=extractor,
                    source_id=source_id,
                )
                return await pipeline.run(bufs)

        stats = asyncio.run(_run_ingest())
        stats["source_id"] = source_id
        console.print_json(json.dumps(stats))
    finally:
        store.close()


@app.command("query")
@_reports_errors
def query_cmd(
    question: str = typer.Argument(..., help="The question to answer."),
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print what would be queried without touching the DB or LLM.",
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        help=(
            "Scope retrieval to a single source. Accepts either a folder path "
            "(hashed via source_id_for_folder) or a literal 'src_<hex>' id."
        ),
    ),
    explain: bool = typer.Option(
        False, "--explain", help="Show the axis weights, strongest edges and ranked evidence."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the full result as JSON."),
) -> None:
    """Answer a question from the indexed corpus."""
    cfg = _load_config(config)
    source_filter = _resolve_source(source)

    if dry_run:
        console.print(f"dry run: would query [bold]{question!r}[/bold]")
        console.print(f"config: provider={cfg.llm.provider}, dim={cfg.embeddings.dim}")
        if source_filter is not None:
            console.print(f"source_filter: {source_filter}")
        raise typer.Exit(0)

    from oragraphrag.embed import Embedder
    from oragraphrag.embed_backends import build_embed_backend
    from oragraphrag.graph import GraphStore
    from oragraphrag.llm import LLM
    from oragraphrag.pipeline_query import QueryPipeline

    store = GraphStore(cfg)
    store.connect()
    try:
        emb = Embedder(cfg, backend=build_embed_backend(cfg, store))

        async def _run_query() -> None:
            axes = store.axis_vectors()
            async with LLM(cfg) as llm:
                pipeline = QueryPipeline(
                    cfg=cfg,
                    graph=store,
                    embedder=emb,
                    llm=llm,
                    axis_vectors=axes,
                    source_filter=source_filter,
                )
                result = await pipeline.query(question)
                if as_json:
                    typer.echo(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
                    return
                if explain:
                    _print_explanation(result)
                # Rich would read [P1] as markup and drop the citation markers.
                console.print(result.answer.text, markup=False, highlight=False)
                if result.answer.citations:
                    console.print("\n[dim]Citations:[/dim]")
                    for line in result.citation_lines():
                        console.print(f"  {line}", markup=False, highlight=False)

        asyncio.run(_run_query())
    finally:
        store.close()


def _print_explanation(result: Any) -> None:
    table = Table(title="How this question weighted the graph", title_justify="left", box=None)
    table.add_column("axis")
    table.add_column("weight", justify="right")
    table.add_column("")
    for axis, amp in sorted(result.amplitudes.items(), key=lambda kv: -kv[1]):
        table.add_row(axis, f"{amp:.2f}", "█" * round(amp * 24))
    console.print(table)
    if result.edges_used:
        edges = Table(title="Strongest edges after reweighting", title_justify="left", box=None)
        for column in ("subject", "predicate", "object", "axis"):
            edges.add_column(column, overflow="fold")
        for column in ("base", "now"):
            edges.add_column(column, justify="right")
        for e in sorted(result.edges_used, key=lambda e: -e["weight"])[:8]:
            edges.add_row(
                escape(e.get("src_name") or "?"),
                escape(e["predicate"]),
                escape(e.get("dst_name") or "?"),
                e["ontology_axis"],
                f"{e['base_weight']:.2f}",
                f"{e['weight']:.2f}",
            )
        console.print()
        console.print(edges)
    console.print()


@app.command("sources")
@_reports_errors
def sources_cmd(
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
) -> None:
    """List the distinct source_ids currently in the property graph."""
    from oragraphrag.graph import GraphStore

    cfg = _load_config(config)
    store = GraphStore(cfg)
    store.connect()
    try:
        ids = store.list_sources()
        if not ids:
            console.print("[dim](no sources)[/dim]")
            return
        for sid in ids:
            console.print(sid)
    finally:
        store.close()


@app.command("export")
@_reports_errors
def export_cmd(
    out: Path = typer.Option(..., "--out", help="Output JSONL path."),  # noqa: B008
    format: str = typer.Option(
        "finetune",
        "--format",
        help="Output format. Currently only 'finetune' is supported.",
    ),
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
    source: str | None = typer.Option(
        None,
        "--source",
        help=(
            "Scope export to a single source. Accepts a folder path "
            "(hashed via source_id_for_folder) or a literal 'src_<hex>' id."
        ),
    ),
) -> None:
    """Export the accumulated graph as a JSONL fine-tuning corpus."""
    if format != "finetune":
        console.print(f"[red]unsupported format: {format!r}[/red]")
        raise typer.Exit(2)

    from oragraphrag.export import export_finetune
    from oragraphrag.graph import GraphStore

    cfg = _load_config(config)
    source_filter = _resolve_source(source)

    store = GraphStore(cfg)
    store.connect()
    try:
        count = export_finetune(store, out, source_filter=source_filter)
        console.print(f"[green]wrote {count} training examples to {out}[/green]")
    finally:
        store.close()


@app.command("bench")
@_reports_errors
def bench_cmd(
    suite: str = typer.Option(..., "--suite", help="Path to the bench suite JSONL."),
    systems: str = typer.Option(
        "oragraphrag", "--systems", help="Comma-separated baseline names."
    ),
    limit: int | None = typer.Option(
        None, "--limit", help="Cap the number of questions for smoke runs."
    ),
    concurrency: int = typer.Option(
        1, "--concurrency", min=1, help="Questions in flight. Above 1, latency includes queueing."
    ),
    out: Path = typer.Option(None, "--out", help="Write the full result here as JSON."),  # noqa: B008
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
) -> None:
    """Run the benchmark harness across one or more baselines."""
    from oragraphrag.bench.runner import run_suite

    cfg = _load_config(config)
    systems_list = [s.strip() for s in systems.split(",") if s.strip()]
    from oragraphrag.bench.baselines import REGISTRY

    unknown = sorted(set(systems_list) - set(REGISTRY))
    if unknown:
        console.print(f"[red]unknown system {unknown}; choose from {sorted(REGISTRY)}[/red]")
        raise typer.Exit(2)
    if not Path(suite).exists():
        console.print(f"[red]bench suite not found: {suite}[/red]")
        raise typer.Exit(1)
    result = asyncio.run(
        run_suite(
            cfg, suite=suite, systems=systems_list, limit=limit, concurrency=concurrency
        )
    )
    if out is not None:
        out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
        for system in result["systems"].values():
            del system["per_question"]
    console.print_json(json.dumps(result))
