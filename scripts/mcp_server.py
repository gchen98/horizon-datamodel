"""MCP server exposing the horizon ScienceBase knowledge graph (read-only).

Wraps the same ``graph_queries`` functions the LangChain tools use.

Run:
    python scripts/mcp_server.py                   # stdio (Claude Code / Desktop)
    python scripts/mcp_server.py --http [--port 8000]   # streamable HTTP at /mcp

Register with Claude Code:
    claude mcp add horizon -- python /abs/path/scripts/mcp_server.py
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Annotated, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastmcp import FastMCP  # noqa: E402
from fastmcp.exceptions import ToolError  # noqa: E402
from mcp.types import ToolAnnotations  # noqa: E402
from pydantic import Field  # noqa: E402

import graph_queries as gq  # noqa: E402

mcp = FastMCP(
    "horizon-sciencebase",
    instructions=(
        "Read-only access to a Neo4j knowledge graph of USGS ScienceBase "
        "water-use catalog items: data releases, publications, projects, the "
        "people and organizations who created them, USGS science centers, "
        "mission areas, keywords, spatial extents, and downloadable files. "
        "Start with search_catalog, find_by_keyword, find_by_person or "
        "catalog_overview, then call get_resource with an id or DOI from the "
        "results. Identifiers are 24-hex-character ScienceBase ids or DOIs "
        "(10.5066/...)."
    ),
)

READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)

ResourceType = Literal["dataset", "data release", "publication", "project", "collection"]
Identifier = Annotated[str, Field(description="ScienceBase id (e.g. 64920eb0d34ef77fcb004e3f), ScienceBase URL, or DOI (e.g. 10.5066/P9NJJKR7)")]
Limit = Annotated[int, Field(ge=1, le=gq.MAX_LIMIT, description="Maximum results")]
Year = Annotated[int | None, Field(ge=1800, le=2100)]


# Per-result size cap for small-context local models (~1 token per 3-4 chars).
# Override with HORIZON_MAX_RESULT_CHARS when the client has a bigger window.
MAX_RESULT_CHARS = int(os.environ.get("HORIZON_MAX_RESULT_CHARS", "3500"))


def _call(fn, *args):
    try:
        return gq.fit(fn(*args), MAX_RESULT_CHARS)
    except (ValueError, LookupError) as e:
        raise ToolError(str(e)) from e


@mcp.tool(annotations=READ_ONLY)
def search_catalog(
    query: Annotated[str, Field(description="Free-text topic, e.g. 'irrigation withdrawals Arizona'")],
    resource_type: ResourceType | None = None,
    start_year: Annotated[Year, Field(description="Only resources covering or issued in/after this year")] = None,
    end_year: Annotated[Year, Field(description="Only resources covering or issued in/before this year")] = None,
    limit: Limit = 10,
) -> list[dict] | dict:
    """Full-text search of catalog titles, descriptions, purposes and citations, ranked by relevance."""
    return _call(gq.search_resources, query, resource_type, start_year, end_year, limit)


@mcp.tool(annotations=READ_ONLY)
def get_resource(identifier: Identifier) -> dict:
    """Full details for one resource: description, citation, creators, contacts, science
    center, mission area, keywords, time period, bounding box, parent, child and file
    counts, and related publications."""
    return _call(gq.get_resource, identifier)


@mcp.tool(annotations=READ_ONLY)
def find_by_person(
    name: Annotated[str, Field(description="Person or organization name; fuzzy, e.g. 'Amy Read'")],
    role: Literal["creator", "contributor", "contact", "publisher"] | None = None,
    limit: Limit = 15,
) -> dict:
    """Resources linked to a person or organization, with the roles they held. Also returns
    other close name matches."""
    return _call(gq.find_by_person, name, role, limit)


@mcp.tool(annotations=READ_ONLY)
def find_collaborators(
    name: Annotated[str, Field(description="Person name; fuzzy")],
    limit: Limit = 10,
) -> dict:
    """People who co-created resources with the named person, ranked by shared resources."""
    return _call(gq.find_collaborators, name, limit)


@mcp.tool(annotations=READ_ONLY)
def find_by_keyword(
    keyword: Annotated[str, Field(description="Subject or place keyword, e.g. 'groundwater', 'thermoelectric', 'Colorado River'")],
    resource_type: ResourceType | None = None,
    limit: Limit = 15,
) -> dict:
    """Resources tagged with matching controlled-vocabulary keywords (USGS Thesaurus,
    ISO topic categories, GNIS place names, ScienceBase vocabularies)."""
    return _call(gq.find_by_keyword, keyword, resource_type, limit)


@mcp.tool(annotations=READ_ONLY)
def find_by_area(
    west: Annotated[float, Field(ge=-180, le=180, description="West longitude, decimal degrees")],
    south: Annotated[float, Field(ge=-90, le=90, description="South latitude")],
    east: Annotated[float, Field(ge=-180, le=180, description="East longitude")],
    north: Annotated[float, Field(ge=-90, le=90, description="North latitude")],
    text: Annotated[str | None, Field(description="Optional phrase that must appear in title or description")] = None,
    start_year: Year = None,
    end_year: Year = None,
    limit: Limit = 15,
) -> list[dict] | dict:
    """Resources whose bounding box overlaps the given box; most local (smallest) extents first."""
    return _call(gq.find_by_area, west, south, east, north, text, start_year, end_year, limit)


@mcp.tool(annotations=READ_ONLY)
def find_overlapping(
    identifier: Annotated[str | None, Field(description="Find resources overlapping this resource's area (ScienceBase id or DOI)")] = None,
    person: Annotated[str | None, Field(description="Or: find resources overlapping the areas of everything this person created")] = None,
    resource_type: ResourceType | None = "data release",
    max_extent_deg2: Annotated[float, Field(gt=0, description="Ignore extents larger than this many square degrees (national datasets overlap everything; Arizona is ~36)")] = 100.0,
    limit: Limit = 10,
) -> dict:
    """Resources from the same geographic area as a given resource or as a person's work,
    in ONE call (bounding-box overlap). Give exactly one of identifier or person. Use this
    instead of chaining find_by_person, get_resource and find_by_area."""
    return _call(gq.find_overlapping, identifier, person, resource_type, max_extent_deg2, limit)


@mcp.tool(annotations=READ_ONLY)
def get_hierarchy(identifier: Identifier, limit: Limit = 20) -> dict:
    """Where a resource sits in the catalog tree: ancestors up to the root, and direct children."""
    return _call(gq.get_hierarchy, identifier, limit)


@mcp.tool(annotations=READ_ONLY)
def list_files(
    identifier: Identifier,
    file_type: Annotated[str | None, Field(description="Media type or extension filter, e.g. 'csv', 'zip', 'xml'")] = None,
    include_services: Annotated[bool, Field(description="Also include web services and landing pages")] = False,
    limit: Limit = 20,
) -> list[dict] | dict:
    """Downloadable files (and optionally service links) for a resource, largest first."""
    return _call(gq.list_files, identifier, file_type, not include_services, limit)


@mcp.tool(annotations=READ_ONLY)
def catalog_overview(
    group_by: Literal["science_center", "mission_area", "type", "keyword", "year"] = "science_center",
    limit: Limit = 15,
) -> list[dict] | dict:
    """Resource counts grouped by science center, mission area, type, top USGS Thesaurus
    keyword, or publication year."""
    return _call(gq.catalog_overview, group_by, limit)


def main():
    ap = argparse.ArgumentParser(description="horizon ScienceBase MCP server")
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    try:
        if args.http:
            mcp.run(transport="http", host=args.host, port=args.port)
        else:
            mcp.run(show_banner=False)
    finally:
        gq.close()


if __name__ == "__main__":
    main()
