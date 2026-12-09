"""The LangGraph state machine.

::

    START -> load_context --generate--> [5 section collectors, in parallel]
                 |  \\--resume--> send_emails                                 |
                 \\--skip--> END                                    dedupe_and_rank
                                                                             |
               +----------------------- retry ----------------------+    summarizer
               v                                                    |        |
           summarizer -> editor -> render_email -> quality_check ---+     editor ...
                                         ^           |  \\--fail--> fail_run -> END
                                         |           |--fallback--> apply_fallback --+
                                         +-----------------------------------------+
                                                     \\--pass--> finalize_content --dry-run--> END
                                                                        \\--> send_emails -> END
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from app.agents.digest import SECTION_ORDER
from app.agents.nodes.collect import collector_node_name, make_collector_node, make_dedupe_and_rank
from app.agents.nodes.context import make_load_context
from app.agents.nodes.deliver import make_fail_run, make_finalize_content, make_send_emails
from app.agents.nodes.quality import (
    make_apply_fallback,
    make_quality_check,
    make_render_email,
    route_after_qc,
)
from app.agents.nodes.summarize import make_editor, make_summarizer
from app.agents.state import Deps, GraphState, Route

COLLECTOR_NODES = [collector_node_name(c) for c in SECTION_ORDER]


def route_after_context(state: GraphState) -> list[str] | str:
    """Fan out to all collectors, jump straight to sending, or stop."""
    route = state.get("route")
    if route == Route.GENERATE:
        return COLLECTOR_NODES
    if route == Route.RESUME:
        return "send_emails"
    return END


def route_after_finalize(state: GraphState) -> str:
    """Dry runs stop after writing the preview."""
    return END if state.get("dry_run") else "send_emails"


def build_graph(deps: Deps) -> Any:
    """Compile the pipeline graph with the given dependencies."""
    graph = StateGraph(GraphState)

    graph.add_node("load_context", make_load_context(deps))
    for category in SECTION_ORDER:
        graph.add_node(collector_node_name(category), make_collector_node(category, deps))
    graph.add_node("dedupe_and_rank", make_dedupe_and_rank(deps))
    graph.add_node("summarizer", make_summarizer(deps))
    graph.add_node("editor", make_editor(deps))
    graph.add_node("render_email", make_render_email(deps))
    graph.add_node("quality_check", make_quality_check(deps))
    graph.add_node("apply_fallback", make_apply_fallback(deps))
    graph.add_node("finalize_content", make_finalize_content(deps))
    graph.add_node("send_emails", make_send_emails(deps))
    graph.add_node("fail_run", make_fail_run(deps))

    graph.add_edge(START, "load_context")
    graph.add_conditional_edges(
        "load_context", route_after_context, [*COLLECTOR_NODES, "send_emails", END]
    )
    for node in COLLECTOR_NODES:
        graph.add_edge(node, "dedupe_and_rank")
    graph.add_edge("dedupe_and_rank", "summarizer")
    graph.add_edge("summarizer", "editor")
    graph.add_edge("editor", "render_email")
    graph.add_edge("render_email", "quality_check")
    max_retries = deps.settings.qc_max_retries
    graph.add_conditional_edges(
        "quality_check",
        lambda state: route_after_qc(state, max_retries),
        {
            "pass": "finalize_content",
            "retry": "summarizer",
            "fallback": "apply_fallback",
            "fail": "fail_run",
        },
    )
    graph.add_edge("apply_fallback", "render_email")
    graph.add_conditional_edges(
        "finalize_content", route_after_finalize, {"send_emails": "send_emails", END: END}
    )
    graph.add_edge("send_emails", END)
    graph.add_edge("fail_run", END)
    return graph.compile()
