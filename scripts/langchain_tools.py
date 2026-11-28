"""LangChain tools and a local-LLM agent over the horizon ScienceBase graph.

The tools are thin wrappers around ``graph_queries`` (which an MCP server can
reuse unchanged). The agent talks to any OpenAI-compatible endpoint; by
default the local llama.cpp server (start it with ``--jinja`` so tool calls
work).

Environment (or repo .env):
    LLM_BASE_URL   default http://localhost:8080/v1
    LLM_MODEL      default "local" (llama.cpp serves whatever it loaded)
    LLM_API_KEY    default "not-needed"
    NEO4J_*        see load_neo4j.py

Usage:
    python scripts/langchain_tools.py                       # interactive chat
    python scripts/langchain_tools.py "who publishes the most irrigation data?"
    python scripts/langchain_tools.py -v "..."              # show tool calls
"""

import argparse
import functools
import json
import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))

from langchain.agents import create_agent  # noqa: E402
from langchain.tools import tool  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

import graph_queries as gq  # noqa: E402
from load_neo4j import read_env  # noqa: E402

MAX_TOOL_CHARS = 4000  # keep any single tool result well inside an 8k context
HISTORY_TURNS = 3

SYSTEM_PROMPT = """You are a research assistant for the USGS ScienceBase catalog of \
water-use science: data releases, publications, projects and the people and \
science centers behind them. The catalog is stored in a knowledge graph you \
can only reach through your tools.

Rules:
- Always use tools to answer questions about the catalog; never invent \
titles, DOIs, people, or numbers.
- Start broad (search_catalog, find_by_keyword, find_by_person, \
catalog_overview), then call get_resource with an id from the results for \
details.
- Resource ids are 24-character ScienceBase ids like 64920eb0d34ef77fcb004e3f. \
DOIs look like 10.5066/P9NJJKR7. Both work wherever an identifier is asked for.
- When you mention a resource, include its title and DOI (or id).
- If a tool returns an error or nothing, adjust the arguments and try once \
more, then say what you could not find.
- Be concise."""


def _json_tool(fn):
    """Serialize results compactly and turn exceptions into tool errors the
    model can read and recover from."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            result = fn(*args, **kwargs)
        except (ValueError, LookupError) as e:
            return json.dumps({"error": str(e)})
        except Exception as e:  # neo4j/network problems
            return json.dumps({"error": f"{type(e).__name__}: {e}"})
        result = gq.fit(result, MAX_TOOL_CHARS)
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str)

    return wrapper


ResourceType = Literal["dataset", "data release", "publication", "project", "collection"]


@tool
@_json_tool
def search_catalog(query: str, resource_type: ResourceType | None = None,
                   start_year: int | None = None, end_year: int | None = None,
                   limit: int = 8) -> str:
    """Full-text search of catalog titles, descriptions and citations.

    Use for topic questions such as "irrigation withdrawals Arizona".
    Optionally restrict to a resource_type and to resources whose time
    period or publication date falls within start_year..end_year.
    Returns ids, titles, types, issue dates and DOIs ranked by relevance.
    """
    return gq.search_resources(query, resource_type, start_year, end_year, limit)


@tool
@_json_tool
def get_resource(identifier: str) -> str:
    """Get full details for one resource by ScienceBase id or DOI: description,
    citation, creators, contacts, science center, mission area, keywords,
    time period, bounding box, parent, number of child items and files, and
    related publications."""
    return gq.get_resource(identifier)


@tool
@_json_tool
def find_by_person(name: str,
                   role: Literal["creator", "contributor", "contact", "publisher"] | None = None,
                   limit: int = 10) -> str:
    """Find resources linked to a person or organization by name (fuzzy, e.g.
    "Amy Read" or "Westenbroek"), optionally only in one role. Returns the
    best-matching name, other close name matches, and their resources with
    the roles they held."""
    return gq.find_by_person(name, role, limit)


@tool
@_json_tool
def find_collaborators(name: str, limit: int = 8) -> str:
    """List people who co-authored resources with the named person, with the
    number of shared resources and example titles."""
    return gq.find_collaborators(name, limit)


@tool
@_json_tool
def find_by_keyword(keyword: str, resource_type: ResourceType | None = None,
                    limit: int = 10) -> str:
    """Find resources tagged with a subject or place keyword (USGS Thesaurus,
    ISO topic categories, GNIS place names), e.g. "groundwater",
    "thermoelectric", "Colorado River". More precise than search_catalog
    for controlled-vocabulary subjects."""
    return gq.find_by_keyword(keyword, resource_type, limit)


@tool
@_json_tool
def find_by_area(west: float, south: float, east: float, north: float,
                 text: str | None = None, start_year: int | None = None,
                 end_year: int | None = None, limit: int = 10) -> str:
    """Find resources whose geographic extent overlaps a bounding box given in
    decimal degrees (longitudes negative in the US). Smallest, most local
    extents come first. Optionally filter by a text phrase in the title or
    description and by year range.
    Example boxes: Arizona west=-114.8 south=31.3 east=-109.0 north=37.0;
    Florida west=-87.6 south=24.5 east=-80.0 north=31.0."""
    return gq.find_by_area(west, south, east, north, text, start_year, end_year, limit)


@tool
@_json_tool
def find_overlapping(identifier: str | None = None, person: str | None = None,
                     resource_type: ResourceType | None = "data release",
                     max_extent_deg2: float = 100.0, limit: int = 10) -> str:
    """Find resources from the same geographic area as one resource
    (identifier = ScienceBase id or DOI) or as everything a person created
    (person = name), in ONE call. Give exactly one of identifier or person.
    Use this instead of chaining find_by_person, get_resource and
    find_by_area. National-scale extents (> max_extent_deg2 square degrees)
    are ignored because they overlap everything."""
    return gq.find_overlapping(identifier, person, resource_type, max_extent_deg2, limit)


@tool
@_json_tool
def get_hierarchy(identifier: str, limit: int = 15) -> str:
    """Show where a resource sits in the catalog tree: its ancestors (parent
    projects/collections up to the root) and its direct children."""
    return gq.get_hierarchy(identifier, limit)


@tool
@_json_tool
def list_files(identifier: str, file_type: str | None = None, limit: int = 10) -> str:
    """List downloadable files for a resource with names, media types, sizes
    and download URLs. file_type filters by media type or extension, e.g.
    "csv", "zip", "xml", "netcdf"."""
    return gq.list_files(identifier, file_type, True, limit)


@tool
@_json_tool
def catalog_overview(
    group_by: Literal["science_center", "mission_area", "type", "keyword", "year"] = "science_center",
    limit: int = 10,
) -> str:
    """Summary counts of catalog resources grouped by USGS science center,
    mission area, resource type, top USGS Thesaurus keyword, or publication
    year. Use for "how many", "which center has the most", or trend questions."""
    return gq.catalog_overview(group_by, limit)


TOOLS = [
    search_catalog, get_resource, find_by_person, find_collaborators,
    find_by_keyword, find_by_area, find_overlapping, get_hierarchy, list_files,
    catalog_overview,
]


def build_llm(temperature: float = 0.1) -> ChatOpenAI:
    env = read_env()
    import os

    def get(k, default):
        return os.environ.get(k) or env.get(k) or default

    return ChatOpenAI(
        base_url=get("LLM_BASE_URL", "http://localhost:8080/v1"),
        model=get("LLM_MODEL", "local"),
        api_key=get("LLM_API_KEY", "not-needed"),
        temperature=temperature,
        timeout=300,
    )


def build_agent(llm=None):
    return create_agent(llm or build_llm(), tools=TOOLS, system_prompt=SYSTEM_PROMPT)


def ask(agent, question: str, history: list | None = None, verbose: bool = False,
        recursion_limit: int = 16) -> str:
    """Run one question through the agent; returns the final answer text."""
    messages = list(history or []) + [HumanMessage(question)]
    result = agent.invoke({"messages": messages}, {"recursion_limit": recursion_limit})
    new = result["messages"][len(messages):]
    if verbose:
        for m in new:
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    print(f"  -> {tc['name']}({json.dumps(tc['args'])})", file=sys.stderr)
            elif isinstance(m, ToolMessage):
                print(f"  <- {m.name}: {m.content[:200]}", file=sys.stderr)
    final = next((m for m in reversed(new) if isinstance(m, AIMessage) and not m.tool_calls), None)
    return final.content if final else "(no answer)"


def chat(verbose: bool = False) -> None:
    agent = build_agent()
    history: list = []
    print("Ask about the USGS water-use catalog (Ctrl-D to quit).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        answer = ask(agent, q, history, verbose)
        print(f"\n{answer}")
        # Keep only question/answer pairs (not tool traffic) to fit small contexts.
        history = (history + [HumanMessage(q), AIMessage(answer)])[-2 * HISTORY_TURNS:]


def main():
    ap = argparse.ArgumentParser(description="Chat with the horizon catalog graph")
    ap.add_argument("question", nargs="*", help="ask one question and exit")
    ap.add_argument("-v", "--verbose", action="store_true", help="print tool calls")
    args = ap.parse_args()
    try:
        if args.question:
            print(ask(build_agent(), " ".join(args.question), verbose=args.verbose))
        else:
            chat(args.verbose)
    finally:
        gq.close()


if __name__ == "__main__":
    main()
