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

import httpx
import typer
from dotenv import dotenv_values
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.progress import MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

from oragraphrag.config import Config, ConfigError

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
        except (GraphStoreError, LLMError, ConfigError) as e:
            err_console.print(f"[red]error:[/red] {escape(str(e))}", soft_wrap=True)
            raise typer.Exit(1) from e
        except ValidationError as e:
            for err in e.errors():
                where = ".".join(str(x) for x in err["loc"])
                err_console.print(
                    f"[red]config error:[/red] {escape(where)}: {escape(err['msg'])}",
                    soft_wrap=True,
                )
            raise typer.Exit(1) from e
        except (httpx.HTTPError, FileNotFoundError, NotImplementedError, ImportError) as e:
            message = str(e) or type(e).__name__
            err_console.print(f"[red]error:[/red] {escape(message)}", soft_wrap=True)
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
            err_console.print(f"[red]config file not found: {path}[/red]")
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

    Reads the administrator password from ORACLE_ADMIN_PASSWORD (exported or in .env) and
    the application user and password from the config. Safe to run again.
    """
    from oragraphrag.graph import GraphStore, GraphStoreError

    admin_password = os.environ.get("ORACLE_ADMIN_PASSWORD") or dotenv_values(".env").get(
        "ORACLE_ADMIN_PASSWORD"
    )
    if not admin_password:
        raise GraphStoreError("ORACLE_ADMIN_PASSWORD is not set (exported or in .env)")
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
    rebuild: bool = typer.Option(
        False, "--rebuild", help="Delete all indexed data and recreate the schema."
    ),
) -> None:
    """Create the tables, vector indexes and property graph."""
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
    folder: Path = typer.Argument(..., exists=True, file_okay=False, help="Folder to index."),  # noqa: B008
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
    reextract: bool = typer.Option(
        False, "--reextract", help="Remove what this folder contributed, then index it again."
    ),
) -> None:
    """Index a folder: new sections are added, changed and deleted ones are replaced."""
    from oragraphrag.embed import Embedder
    from oragraphrag.extract import Extractor
    from oragraphrag.graph import GraphStore, GraphStoreError
    from oragraphrag.ingest import buffer_spans, walk_folder
    from oragraphrag.llm import LLM
    from oragraphrag.memory import MemoryLayer, source_id_for_folder
    from oragraphrag.pipeline_ingest import IngestPipeline

    cfg = _load_config(config)
    source_id = source_id_for_folder(folder)
    store = GraphStore(cfg)
    store.connect()
    try:
        from oragraphrag.embed_backends import build_embed_backend

        emb = Embedder(cfg, backend=build_embed_backend(cfg, store))
        unreadable: dict[str, Exception] = {}
        spans = walk_folder(folder, on_error=unreadable.__setitem__)
        bufs = list(
            buffer_spans(
                spans,
                max_tokens=cfg.ingest.span_max_tokens,
                overlap_tokens=cfg.ingest.section_overlap_tokens,
            )
        )

        for name, reason in unreadable.items():
            err_console.print(
                f"[yellow]skipped {escape(name)}: {escape(str(reason))}[/yellow]", soft_wrap=True
            )
        if not bufs:
            raise GraphStoreError(f"no text found in .md, .txt or .pdf files under {folder}")

        if reextract:
            store.clear_source(source_id)
        store.record_source(source_id, str(folder.resolve()))
        removed = store.prune_source(
            source_id, keep=[b.hash for b in bufs], unreadable=unreadable
        )

        if importlib.util.find_spec("oracleagentmemory") is not None:
            # An extra index for other agents. It must never block the ingest itself.
            try:
                MemoryLayer(cfg, store).register_source(source_id, str(folder))
            except Exception as mem_err:
                err_console.print(
                    f"[yellow]oracleagentmemory: source not registered: {mem_err}[/yellow]"
                )

        async def _run_ingest() -> tuple[dict, list]:
            with Progress(
                SpinnerColumn(),
                TextColumn("reading sections"),
                MofNCompleteColumn(),
                console=err_console,
                transient=True,
            ) as progress:
                task = progress.add_task("", total=len(bufs))
                async with LLM(cfg) as llm:
                    pipeline = IngestPipeline(
                        cfg=cfg,
                        graph=store,
                        embedder=emb,
                        extractor=Extractor(llm),
                        source_id=source_id,
                        on_buffer=lambda: progress.advance(task),
                    )
                    return await pipeline.run(bufs), pipeline.failures

        stats, failures = asyncio.run(_run_ingest())
        stats = {**stats, "removed": removed, "source_id": source_id}
        console.print_json(json.dumps(stats))
        if stats["empty"]:
            err_console.print(
                f"[yellow]{stats['empty']} sections gave no facts. "
                "--reextract tries the whole folder again.[/yellow]",
                soft_wrap=True,
            )
        if failures:
            buf, reason = failures[0]
            raise GraphStoreError(
                f"{len(failures)} of {stats['buffers']} sections failed; run the command again "
                f"to retry them. First: {buf.doc_id}: {reason} (all: logs/extract-failures.jsonl)"
            )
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
        help="Show the settings without using the database or the LLM.",
    ),
    source: str | None = typer.Option(
        None,
        "--source",
        help=(
            "Search one folder only: its path, or the id that `oragraphrag sources` shows."
        ),
    ),
    explain: bool = typer.Option(
        False, "--explain", help="Also show the weights, links and facts used."
    ),
    as_json: bool = typer.Option(False, "--json", help="Print the full result as JSON."),
) -> None:
    """Answer a question from the indexed folders, with citations."""
    if not question.strip():
        raise typer.BadParameter("the question is empty")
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
                with err_console.status("answering"):
                    result = await pipeline.query(question)
                if as_json:
                    typer.echo(json.dumps(result.as_dict(), indent=2, ensure_ascii=False))
                    return
                if explain:
                    _print_explanation(result)
                if not result.evidence:
                    where = f"nothing indexed under {source}" if source else "nothing matched"
                    err_console.print(
                        f"[yellow]{escape(where)}.[/yellow] "
                        "`oragraphrag sources` lists the indexed folders.",
                        soft_wrap=True,
                    )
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
    if result.evidence:
        facts = Table(title="Evidence, best first", title_justify="left", box=None)
        facts.add_column("")
        facts.add_column("fact", overflow="fold")
        facts.add_column("source", overflow="fold")
        for n, p in enumerate(result.evidence[:8], start=1):
            source = f"{p['source_doc']}#{(p['source_span'] or '').split(' / ')[-1]}"
            facts.add_row(f"P{n}", escape(p["text"]), escape(source))
        console.print()
        console.print(facts)
    console.print()


@app.command("sources")
@_reports_errors
def sources_cmd(
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
    ids_only: bool = typer.Option(False, "--ids", help="Print only the source ids."),
) -> None:
    """List the indexed folders."""
    from oragraphrag.graph import GraphStore

    cfg = _load_config(config)
    store = GraphStore(cfg)
    store.connect()
    try:
        if ids_only:
            for sid in store.list_sources():
                typer.echo(sid)
            return
        rows = store.describe_sources()
        if not rows:
            console.print("[dim](no sources)[/dim]")
            err_console.print(
                "Index a folder first: oragraphrag graphify <folder>", highlight=False
            )
            return
        # One line per source, id first and never wrapped, so scripts can read it.
        for row in rows:
            when = f"{row['updated_at']:%Y-%m-%d %H:%M}" if row["updated_at"] else "?"
            typer.echo(
                f"{row['source_id']}  {row['documents']:>4} documents  {row['facts']:>6} facts  "
                f"{when}  {row['folder'] or '?'}"
            )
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
            "Export one folder only: its path, or the id that `oragraphrag sources` shows."
        ),
    ),
) -> None:
    """Write the indexed facts as JSONL for fine-tuning."""
    if format != "finetune":
        err_console.print(f"[red]unsupported format: {format!r}[/red]")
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
    suite: str = typer.Option(..., "--suite", help="JSONL file of questions and answers."),
    systems: str = typer.Option(
        "oragraphrag",
        "--systems",
        help="Comma-separated: naive_rag, oragraphrag_static, oragraphrag.",
    ),
    limit: int | None = typer.Option(
        None, "--limit", min=1, help="Only the first N questions."
    ),
    concurrency: int = typer.Option(
        1, "--concurrency", min=1, help="Questions in flight. Above 1, latency includes queueing."
    ),
    out: Path = typer.Option(None, "--out", help="Write the full result here as JSON."),  # noqa: B008
    config: Path = typer.Option(None, "--config", "-c", help="Path to config.yaml."),  # noqa: B008
) -> None:
    """Compare retrieval systems on a question suite."""
    from oragraphrag.bench.runner import run_suite

    cfg = _load_config(config)
    systems_list = [s.strip() for s in systems.split(",") if s.strip()]
    from oragraphrag.bench.baselines import REGISTRY

    unknown = sorted(set(systems_list) - set(REGISTRY))
    if unknown:
        err_console.print(f"[red]unknown system {unknown}; choose from {sorted(REGISTRY)}[/red]")
        raise typer.Exit(2)
    if not Path(suite).exists():
        err_console.print(f"[red]bench suite not found: {suite}[/red]")
        raise typer.Exit(1)
    if out is not None:
        # Now, not after a run that can take an hour.
        out.parent.mkdir(parents=True, exist_ok=True)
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
