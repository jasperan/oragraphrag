"""Visualization helpers for the notebook and the paper figures.

`render_subgraph_html` produces an interactive pyvis network used in the
demo notebook for showing per-query subgraph reweighting. `amplitude_heatmap_png`
produces a static matplotlib heatmap used in the notebook AND in the paper's
`paper/figures/edge_amplitude_heatmap.pdf` (matplotlib infers format from
the file extension).
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from oragraphrag.axes import ONTOLOGY_AXIS_NAMES

# The colours of docs/ask-why.png: one for the axis the question weighted most, one for the rest.
_GROUND, _TEXT, _STRONGEST, _OTHER = "#171b1c", "#f7f5f0", "#e5573f", "#5fa3ba"


def render_subgraph_html(
    edges: list[dict],
    *,
    activations: dict[bytes, float],
    out_path: Path,
) -> None:
    """Render a reweighted subgraph as an interactive pyvis HTML file.

    Edge thickness reflects `weight` (the post-amplitude value from
    `reweight_edges`); node size reflects `activation` (the PR score from
    `spreading_activation`). Nodes not present in `activations` get a
    small default size. Edges of the heaviest axis are red, the others blue.
    """
    from pyvis.network import Network

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    net = Network(
        directed=True,
        height="100vh",
        width="100%",
        bgcolor=_GROUND,
        font_color=_TEXT,
    )
    net.options.interaction.keyboard = {"enabled": True, "bindToWindow": False}
    strongest = max(edges, key=lambda e: e.get("weight", 0.0), default={})
    top_axis = strongest.get("ontology_axis")

    seen: set[bytes] = set()
    for e in edges:
        for n, name in ((e["src"], e.get("src_name")), (e["dst"], e.get("dst_name"))):
            if n in seen:
                continue
            seen.add(n)
            act = activations.get(n, 0.0)
            net.add_node(
                n.hex(),
                label=name or n.hex()[:8],
                value=max(act, 0.01) * 100,
                color={"background": _TEXT, "border": _TEXT},
                font={"size": 16, "color": _TEXT},
            )
        net.add_edge(
            e["src"].hex(),
            e["dst"].hex(),
            value=max(e.get("weight", 0.0), 0.01) * 10,
            title=f"{e.get('predicate', '?')} ({e.get('ontology_axis', '?')})",
            label=e.get("ontology_axis", ""),
            color=_STRONGEST if e.get("ontology_axis") == top_axis else _OTHER,
            scaling={"min": 1, "max": 9, "label": {"enabled": False}},
            font={"size": 13, "color": _TEXT, "strokeColor": _GROUND, "strokeWidth": 4},
        )

    net.write_html(str(out_path), open_browser=False, notebook=False)
    summary = f"Graph of {len(seen)} entities and {len(edges)} links."
    if top_axis:
        summary += f" The question weighted {top_axis} links most; those are red."
    out_path.write_text(_finish_page(out_path.read_text(encoding="utf-8"), summary), "utf-8")


def _finish_page(html: str, summary: str) -> str:
    """Give the pyvis page a title, a language, a text summary and no empty headings or margins."""
    for old, new in (
        ("<html>", '<html lang="en">'),
        (
            "<head>",
            "<head><title>OraGraphRAG: the links behind one question</title>"
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
        ),
        ("<center>\n<h1></h1>\n</center>", ""),
        ("<center>\n          <h1></h1>\n        </center>", ""),
        ('<div id="mynetwork"', f'<div id="mynetwork" role="group" aria-label="{escape(summary)}"'),
        (
            "</head>",
            f"<style>body{{margin:0;background:{_GROUND}}}.card{{border:0!important}}"
            "#mynetwork{border:0!important}"
            f"#mynetwork :focus-visible{{outline:3px solid {_OTHER};outline-offset:-3px}}"
            "</style></head>",
        ),
    ):
        html = html.replace(old, new)
    return html


def amplitude_heatmap_png(
    amps_per_question: list[tuple[str, dict[str, float]]],
    *,
    out_path: Path,
) -> None:
    """Render a question-by-axis amplitude heatmap to a PNG or PDF file.

    Output format is inferred from `out_path`'s extension by matplotlib.
    Used in the demo notebook and as `paper/figures/edge_amplitude_heatmap.pdf`.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    questions = [q for q, _ in amps_per_question]
    axes_names = list(ONTOLOGY_AXIS_NAMES)
    mat = np.array(
        [[float(a.get(n, 0.0)) for n in axes_names] for _, a in amps_per_question]
    )

    fig, ax = plt.subplots(figsize=(6, max(2.0, 0.4 * len(questions))))
    im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xticks(range(len(axes_names)))
    ax.set_xticklabels(axes_names, rotation=30, ha="right")
    ax.set_yticks(range(len(questions)))
    ax.set_yticklabels(questions, fontsize=8)
    fig.colorbar(im, ax=ax, label="amplitude")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
