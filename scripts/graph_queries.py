"""Read-only queries over the horizon ScienceBase graph in Neo4j.

This module has no LangChain dependency so the same functions can back
LangChain tools, an MCP server, or a notebook. Every function returns small,
JSON-serializable dicts/lists sized for a local LLM with a short context
window (long text is truncated, lists are capped).

See ``load_neo4j.py`` for the graph model.
"""

import re
from datetime import date, datetime
from functools import lru_cache
from typing import Any

from neo4j import GraphDatabase, RoutingControl
from neo4j.time import Date, DateTime

from load_neo4j import neo4j_settings

MAX_LIMIT = 25
TEXT_CHARS = 400

RESOURCE_TYPES = {
    "dataset": "Dataset",
    "data release": "DataRelease",
    "datarelease": "DataRelease",
    "publication": "Publication",
    "project": "Project",
    "collection": "Collection",
}

LUCENE_SPECIAL = re.compile(r'([+\-&|!(){}\[\]^"~*?:\\/])')


# --------------------------------------------------------------------------
# Plumbing
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _driver_and_db():
    s = neo4j_settings()
    driver = GraphDatabase.driver(
        s["uri"], auth=(s["user"], s["password"]), notifications_min_severity="OFF"
    )
    return driver, s["database"]


def close() -> None:
    if _driver_and_db.cache_info().currsize:
        _driver_and_db()[0].close()
        _driver_and_db.cache_clear()


def _clean(value: Any) -> Any:
    if isinstance(value, (Date, DateTime)):
        value = value.to_native()
    if isinstance(value, (date, datetime)):
        return value.isoformat()[:10]
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v not in (None, "", [])}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _run(query: str, **params) -> list[dict]:
    driver, db = _driver_and_db()
    records, _, _ = driver.execute_query(
        "CYPHER 25 " + query, params, database_=db, routing_=RoutingControl.READ
    )
    return [_clean(r.data()) for r in records]


def _limit(n: int | None, default: int = 10) -> int:
    return max(1, min(int(n or default), MAX_LIMIT))


def _truncate(text: str | None, n: int = TEXT_CHARS) -> str | None:
    if not text:
        return text
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= n else text[: n - 3].rsplit(" ", 1)[0] + "..."


def _lucene(text: str, fuzzy: bool = False) -> str:
    """Turn free text into a safe Lucene query (all terms optional, ranked)."""
    terms = [LUCENE_SPECIAL.sub(r"\\\1", t) for t in text.split() if t.strip()]
    if not terms:
        raise ValueError("query must not be empty")
    if fuzzy:
        terms = [f"{t}~" if len(t) > 3 else t for t in terms]
    return " ".join(terms)


def _type_label(resource_type: str | None) -> str | None:
    if not resource_type:
        return None
    label = RESOURCE_TYPES.get(resource_type.strip().lower())
    if not label:
        raise ValueError(f"resource_type must be one of {sorted(set(RESOURCE_TYPES))}")
    return label


# Compact projection of a Resource used in list results.
RESOURCE_SUMMARY = """{
  id: r.usgsIdentifier,
  title: r.title,
  types: [l IN labels(r) WHERE l <> 'Resource'],
  issued: r.issued,
  doi: r.doi
}"""


# --------------------------------------------------------------------------
# Queries
# --------------------------------------------------------------------------
def search_resources(query: str, resource_type: str | None = None,
                     start_year: int | None = None, end_year: int | None = None,
                     limit: int = 10) -> list[dict]:
    """Full-text search over title, description, purpose and citation."""
    label = _type_label(resource_type)
    return _run(
        f"""
        MATCH (r:Resource)
        SEARCH r IN (FULLTEXT INDEX resource_text FOR $q LIMIT 200) SCORE AS score
        WITH r, score
        WHERE ($label IS NULL OR $label IN labels(r))
          AND ($start IS NULL OR coalesce(r.endDate, r.issued) >= date({{year: $start}}))
          AND ($end IS NULL OR coalesce(r.startDate, r.issued) <= date({{year: $end, month: 12, day: 31}}))
        RETURN {RESOURCE_SUMMARY} AS resource, round(score, 2) AS score
        ORDER BY score DESC LIMIT $limit
        """,
        q=_lucene(query), label=label, start=start_year, end=end_year, limit=_limit(limit),
    )


def _resolve_id(identifier: str) -> str:
    """Accept a ScienceBase id, ScienceBase URL, DOI, or doi.org URL."""
    ident = identifier.strip()
    m = re.search(r"([0-9a-f]{24})", ident)
    if m:
        return m.group(1)
    doi = re.search(r"(10\.\d{4,9}/\S+)", ident, re.IGNORECASE)
    if doi:
        rows = _run(
            "MATCH (r:Resource) WHERE toUpper(r.doi) = toUpper($doi) "
            "RETURN r.usgsIdentifier AS id LIMIT 1",
            doi=doi.group(1).rstrip("."),
        )
        if rows:
            return rows[0]["id"]
    raise LookupError(f"no resource found for identifier {identifier!r}")


def get_resource(identifier: str) -> dict:
    """Full detail card for one resource (ScienceBase id or DOI)."""
    rid = _resolve_id(identifier)
    rows = _run(
        """
        MATCH (r:Resource {usgsIdentifier: $rid})
        OPTIONAL MATCH (r)-[:IS_PART_OF]->(p:Resource)
        OPTIONAL MATCH (r)-[:MANAGED_BY]->(c:ScienceCenter)
        OPTIONAL MATCH (r)-[:IN_MISSION_AREA]->(m:MissionArea)
        CALL (r) {
          OPTIONAL MATCH (r)-[l:CREATED_BY]->(a:Agent)
          WITH a, l ORDER BY l.position
          RETURN collect(a.name) AS creators
        }
        CALL (r) {
          OPTIONAL MATCH (r)-[:HAS_CONTACT]->(a:Agent)
          RETURN collect(DISTINCT a.name + coalesce(' <' + a.email + '>', '')) AS contacts
        }
        CALL (r) {
          OPTIONAL MATCH (r)-[:HAS_KEYWORD]->(k:Keyword)
          WITH k WHERE k IS NOT NULL
          RETURN collect(DISTINCT k.concept)[0..20] AS keywords
        }
        CALL (r) {
          OPTIONAL MATCH (r)-[l:RELATED_TO]->(w:RelatedWork)
          WITH l, w WHERE w IS NOT NULL
          RETURN collect({relation: l.type, doi: w.doi, citation: left(w.description, 200)}) AS related
        }
        CALL (r) {
          OPTIONAL MATCH (child:Resource)-[:IS_PART_OF]->(r)
          RETURN count(child) AS children
        }
        CALL (r) {
          OPTIONAL MATCH (r)-[:HAS_DISTRIBUTION]->(d:Distribution)
          RETURN count(d) AS distributions,
                 count(CASE WHEN d.downloadable THEN 1 END) AS files
        }
        RETURN r {.*, location: null, created: null, harvested: null} AS r,
               p {id: p.usgsIdentifier, title: p.title} AS parent,
               c.name AS scienceCenter, m.name AS missionArea,
               creators, contacts, keywords, related, children, distributions, files
        """,
        rid=rid,
    )
    if not rows:
        raise LookupError(f"no resource with id {rid}")
    row = rows[0]
    r = row.pop("r")
    bbox = None
    if r.get("west") is not None:
        bbox = {k: r.pop(k) for k in ("west", "south", "east", "north")}
    card = {
        "id": rid,
        "title": r.get("title"),
        "categories": r.get("sbCategories"),
        "url": r.get("url"),
        "doi": r.get("doi"),
        "issued": r.get("issued"),
        "temporal": {"start": r.get("startDate"), "end": r.get("endDate")},
        "description": _truncate(r.get("description"), 800),
        "purpose": _truncate(r.get("purpose")),
        "citation": r.get("citation"),
        "boundingBox": bbox,
        **row,
    }
    return _clean(card)


def find_by_person(name: str, role: str | None = None, limit: int = 15) -> dict:
    """Resources a person or organization created, contributed to, or is contact for."""
    rels = {
        None: ["CREATED_BY", "CONTRIBUTED_BY", "HAS_CONTACT", "HAS_METADATA_CONTACT", "PUBLISHED_BY"],
        "creator": ["CREATED_BY"], "author": ["CREATED_BY"],
        "contributor": ["CONTRIBUTED_BY"], "contact": ["HAS_CONTACT", "HAS_METADATA_CONTACT"],
        "publisher": ["PUBLISHED_BY"],
    }.get(role.lower() if role else None)
    if rels is None:
        raise ValueError("role must be one of creator, contributor, contact, publisher")
    agents = _run(
        """
        MATCH (a:Agent)
        SEARCH a IN (FULLTEXT INDEX agent_text FOR $q LIMIT 5) SCORE AS score
        RETURN a.key AS key, a.name AS name, a.orcid AS orcid, score
        ORDER BY score DESC
        """,
        q=_lucene(name, fuzzy=True),
    )
    if not agents:
        return {"matches": [], "resources": []}
    best = agents[0]
    resources = _run(
        f"""
        MATCH (a:Agent {{key: $key}})<-[l]-(r:Resource)
        WHERE type(l) IN $rels
        WITH r, collect(DISTINCT CASE type(l)
            WHEN 'CREATED_BY' THEN 'creator'
            WHEN 'CONTRIBUTED_BY' THEN 'contributor: ' + l.role
            WHEN 'HAS_CONTACT' THEN 'point of contact'
            WHEN 'HAS_METADATA_CONTACT' THEN 'metadata contact'
            ELSE 'publisher' END) AS roles
        RETURN {RESOURCE_SUMMARY} AS resource, roles
        ORDER BY r.issued DESC LIMIT $limit
        """,
        key=best["key"], rels=rels, limit=_limit(limit, 15),
    )
    return {
        "person": {k: best[k] for k in ("name", "orcid") if best.get(k)},
        "otherMatches": sorted({a["name"] for a in agents[1:]} - {best["name"]}),
        "resources": resources,
    }


def find_collaborators(name: str, limit: int = 10) -> dict:
    """People who co-created resources with the named person."""
    found = find_by_person(name, role="creator", limit=1)
    if not found.get("person"):
        return {"collaborators": []}
    rows = _run(
        """
        MATCH (a:Agent {name: $name})<-[:CREATED_BY]-(r:Resource)-[:CREATED_BY]->(o:Agent)
        WHERE o <> a
        RETURN o.name AS name, count(DISTINCT r) AS sharedResources,
               collect(DISTINCT r.title)[0..2] AS examples
        ORDER BY sharedResources DESC LIMIT $limit
        """,
        name=found["person"]["name"], limit=_limit(limit),
    )
    return {"person": found["person"]["name"], "collaborators": rows}


def find_by_keyword(keyword: str, resource_type: str | None = None, limit: int = 15) -> dict:
    """Resources tagged with keywords matching the text (USGS Thesaurus, places, etc.)."""
    label = _type_label(resource_type)
    keywords = _run(
        """
        MATCH (k:Keyword)
        SEARCH k IN (FULLTEXT INDEX keyword_text FOR $q LIMIT 10) SCORE AS score
        RETURN k.key AS key, k.concept AS concept, k.scheme AS scheme, score
        ORDER BY score DESC
        """,
        q=_lucene(keyword),
    )
    if not keywords:
        return {"keywords": [], "resources": []}
    top = keywords[0]["score"]
    keywords = [k for k in keywords if k["score"] >= 0.6 * top]
    concepts = sorted({k["concept"].lower() for k in keywords})
    resources = _run(
        f"""
        MATCH (k:Keyword)<-[:HAS_KEYWORD]-(r:Resource)
        WHERE k.key IN $keys AND ($label IS NULL OR $label IN labels(r))
        WITH r, collect(DISTINCT k.concept) AS matched
        RETURN {RESOURCE_SUMMARY} AS resource, matched
        ORDER BY size(matched) DESC, r.issued DESC LIMIT $limit
        """,
        keys=[k["key"] for k in keywords], label=label, limit=_limit(limit, 15),
    )
    return {"matchedKeywords": concepts[:8], "resources": resources}


def find_by_area(west: float, south: float, east: float, north: float,
                 query: str | None = None, start_year: int | None = None,
                 end_year: int | None = None, limit: int = 15) -> list[dict]:
    """Resources whose bounding box overlaps the given box (decimal degrees)."""
    if west > east or south > north:
        raise ValueError("expected west <= east and south <= north")
    return _run(
        f"""
        MATCH (r:Resource)
        WHERE r.west IS NOT NULL
          AND r.west <= $east AND r.east >= $west
          AND r.south <= $north AND r.north >= $south
          AND ($text IS NULL OR toLower(r.title + ' ' + coalesce(r.description, '')) CONTAINS toLower($text))
          AND ($start IS NULL OR coalesce(r.endDate, r.issued) >= date({{year: $start}}))
          AND ($end IS NULL OR coalesce(r.startDate, r.issued) <= date({{year: $end, month: 12, day: 31}}))
        WITH r, (r.east - r.west) * (r.north - r.south) AS area
        RETURN {RESOURCE_SUMMARY} AS resource,
               [r.west, r.south, r.east, r.north] AS bbox
        ORDER BY area ASC LIMIT $limit
        """,
        west=west, south=south, east=east, north=north, text=query,
        start=start_year, end=end_year, limit=_limit(limit, 15),
    )


def get_hierarchy(identifier: str, limit: int = 20) -> dict:
    """Ancestors (up to the root) and direct children of a resource."""
    rid = _resolve_id(identifier)
    rows = _run(
        f"""
        MATCH (r:Resource {{usgsIdentifier: $rid}})
        CALL (r) {{
          OPTIONAL MATCH path = (r)-[:IS_PART_OF*1..10]->(:Resource)
          WITH path ORDER BY length(path) DESC LIMIT 1
          RETURN [n IN tail(nodes(path)) | {{id: n.usgsIdentifier, title: coalesce(n.title, '(not harvested)')}}] AS ancestors
        }}
        CALL (r) {{
          OPTIONAL MATCH (c:Resource)-[:IS_PART_OF]->(r)
          WITH c ORDER BY c.title LIMIT $limit
          WITH c WHERE c IS NOT NULL
          RETURN collect({{id: c.usgsIdentifier, title: c.title,
                           types: [l IN labels(c) WHERE l <> 'Resource']}}) AS children
        }}
        RETURN r.title AS title, ancestors, children
        """,
        rid=rid, limit=_limit(limit, 20),
    )
    return rows[0] if rows else {}


def list_files(identifier: str, media_type: str | None = None,
               downloadable_only: bool = True, limit: int = 20) -> list[dict]:
    """Files and service links (distributions) for a resource."""
    rid = _resolve_id(identifier)
    return _run(
        """
        MATCH (:Resource {usgsIdentifier: $rid})-[:HAS_DISTRIBUTION]->(d:Distribution)
        WHERE (NOT $dl OR d.downloadable)
          AND ($mt IS NULL OR toLower(coalesce(d.mediaType, '')) CONTAINS toLower($mt)
               OR toLower(coalesce(d.name, '')) ENDS WITH toLower($mt))
        RETURN d.name AS name, d.title AS title, d.mediaType AS mediaType,
               d.byteSize AS bytes, d.url AS url
        ORDER BY d.byteSize DESC LIMIT $limit
        """,
        rid=rid, dl=downloadable_only, mt=media_type, limit=_limit(limit, 20),
    )


def catalog_overview(group_by: str = "science_center", limit: int = 15) -> list[dict]:
    """Counts of resources grouped by science center, mission area, type, or keyword."""
    queries = {
        "science_center": "MATCH (r:Resource)-[:MANAGED_BY]->(g:ScienceCenter) RETURN g.name AS name, count(r) AS resources",
        "mission_area": "MATCH (r:Resource)-[:IN_MISSION_AREA]->(g:MissionArea) RETURN g.name AS name, count(r) AS resources",
        "type": "MATCH (r:Resource {harvested: true}) UNWIND labels(r) AS name WITH name, r WHERE name <> 'Resource' RETURN name, count(r) AS resources",
        "keyword": "MATCH (r:Resource)-[:HAS_KEYWORD]->(k:Keyword) WHERE k.scheme = 'USGS Thesaurus' RETURN k.concept AS name, count(r) AS resources",
        "year": "MATCH (r:Resource) WHERE r.issued IS NOT NULL RETURN toString(r.issued.year) AS name, count(r) AS resources",
    }
    if group_by not in queries:
        raise ValueError(f"group_by must be one of {sorted(queries)}")
    order = "name DESC" if group_by == "year" else "resources DESC"
    return _run(f"{queries[group_by]} ORDER BY {order} LIMIT $limit", limit=_limit(limit, 15))
