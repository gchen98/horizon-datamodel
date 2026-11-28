"""Load harvested ScienceBase items into Neo4j as a knowledge graph.

Items are parsed with ``json2pydantic`` into horizon models and written with
idempotent ``UNWIND ... MERGE`` batches, so the script can be re-run safely.

Graph model
-----------
(:Resource {usgsIdentifier, title, description, identifier, doi, ...})
    extra labels: :Dataset (validated horizon Dataset), :DataRelease,
                  :Publication, :Project, :Collection (has children)
    location (WGS84 point), west/east/south/north bbox, startDate/endDate
(:Resource)-[:IS_PART_OF]->(:Resource)          parent may be a stub (harvested=false)
(:Resource)-[:CREATED_BY {position}]->(:Agent)
(:Resource)-[:CONTRIBUTED_BY {role}]->(:Agent)
(:Resource)-[:HAS_CONTACT]->(:Agent)
(:Resource)-[:HAS_METADATA_CONTACT]->(:Agent)
(:Resource)-[:PUBLISHED_BY]->(:Agent)
    :Agent also labelled :Person or :Organization
(:Agent)-[:AFFILIATED_WITH]->(:Organization)     from creator affiliation text
(:Resource)-[:MANAGED_BY]->(:ScienceCenter)
(:Resource)-[:IN_MISSION_AREA]->(:MissionArea)
(:Resource)-[:HAS_KEYWORD]->(:Keyword {concept, scheme, type})
(:Resource)-[:HAS_DISTRIBUTION]->(:Distribution {url, title, mediaType, ...})
(:Resource)-[:RELATED_TO {type, primary}]->(:RelatedWork {identifier, doi})

Connection settings come from the environment, falling back to the repo's
.env file: NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE.

Usage:
    python scripts/load_neo4j.py [--glob 'water_use/*.json'] [--dry-run]
"""

import argparse
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from neo4j import GraphDatabase
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent))

from json2pydantic import (  # noqa: E402
    RAW_GLOB,
    REPO_ROOT,
    Dataset,
    _dataset_fields,
    load_items,
    parse_item,
)

log = logging.getLogger(__name__)

BATCH_SIZE = 500


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
def read_env(path: Path = REPO_ROOT / ".env") -> dict[str, str]:
    """Minimal .env reader (later assignments win; comments ignored)."""
    env: dict[str, str] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$", line)
            if m:
                env[m[1]] = m[2].strip("'\"")
    return env


def neo4j_settings() -> dict[str, str]:
    file_env = read_env()

    def get(key: str, default: str | None = None) -> str | None:
        return os.environ.get(key) or file_env.get(key) or default

    return {
        "uri": get("NEO4J_URI", "neo4j://127.0.0.1:7687"),
        "user": get("NEO4J_USERNAME", "neo4j"),
        "password": get("NEO4J_PASSWORD"),
        "database": get("NEO4J_DATABASE", "neo4j"),
    }


# --------------------------------------------------------------------------
# Model -> rows
# --------------------------------------------------------------------------
def agent_key(entity) -> str:
    """Stable key used to merge the same person/org across resources."""
    if entity.entity_id:
        return f"sb:{entity.entity_id}"
    if entity.nameIdentifier:
        return entity.nameIdentifier
    if entity.email:
        return f"mailto:{entity.email.lower()}"
    return f"name:{entity.name.strip().lower()}"


def agent_row(entity) -> dict[str, Any]:
    name_type = entity.nameType.value if entity.nameType else None
    return {
        "key": agent_key(entity),
        "name": entity.name,
        "nameType": name_type,
        "kind": "Organization" if name_type == "Organizational" else "Person" if name_type else None,
        "orcid": entity.nameIdentifier,
        "email": entity.email,
        "entityId": entity.entity_id,
    }


def keyword_key(kw) -> str:
    return f"{(kw.conceptScheme or '').lower()}|{kw.concept.strip().lower()}"


class GraphRows:
    """Accumulates parameter rows for each Cypher batch."""

    def __init__(self):
        self.resources: list[dict] = []
        self.parents: list[dict] = []
        self.agents: dict[str, dict] = {}
        self.agent_links: list[dict] = []  # {rid, key, rel, position, role}
        self.affiliations: list[dict] = []
        self.keywords: list[dict] = []
        self.distributions: list[dict] = []
        self.relations: list[dict] = []
        self.centers: list[dict] = []
        self.missions: list[dict] = []

    # ---- helpers ----------------------------------------------------------
    def _agent(self, rid: str, entity, rel: str, **props) -> None:
        row = agent_row(entity)
        existing = self.agents.setdefault(row["key"], row)
        # Fill gaps if a later mention carries more detail.
        for k, v in row.items():
            if existing.get(k) is None and v is not None:
                existing[k] = v
        self.agent_links.append(
            {"rid": rid, "key": row["key"], "rel": rel,
             "position": props.get("position"), "role": props.get("role")}
        )

    # ---- main entry -------------------------------------------------------
    def add(self, item: dict, resource, parts: dict[str, Any]) -> None:
        rid = resource.usgsIdentifier
        cats = set(item.get("browseCategories", []))
        sys_types = set(item.get("systemTypes", []))

        labels = []
        if isinstance(resource, Dataset):
            labels.append("Dataset")
        if "Data Release" in sys_types:
            labels.append("DataRelease")
        if resource.usgsAssetType.value == "Publication":
            labels.append("Publication")
        if "Project" in cats:
            labels.append("Project")
        if resource.usgsHasPart:
            labels.append("Collection")

        temporal = parts.get("temporal")
        spatial = parts.get("spatial")
        bbox = spatial.bbox if spatial else None
        centroid = spatial.centroid if spatial else None
        identifier = str(resource.identifier) if resource.identifier else None

        self.resources.append({
            "rid": rid,
            "labels": labels,
            "props": {
                "title": resource.title,
                "description": resource.description,
                "identifier": identifier,
                "doi": identifier.removeprefix("https://doi.org/") if identifier and "doi.org/" in identifier else None,
                "url": f"https://www.sciencebase.gov/catalog/item/{rid}",
                "assetType": resource.usgsAssetType.value,
                "accessRights": resource.accessRights.value,
                "hasPart": resource.usgsHasPart,
                "created": resource.usgsCreated,
                "modified": resource.usgsModified,
                "citation": parts.get("usgsCitation"),
                "purpose": parts.get("usgsPurpose"),
                "issued": parts.get("issued"),
                "startDate": temporal.startDate if temporal else None,
                "endDate": temporal.endDate if temporal else None,
                "west": float(bbox.westBoundLongitude) if bbox else None,
                "east": float(bbox.eastBoundLongitude) if bbox else None,
                "south": float(bbox.southBoundLatitude) if bbox else None,
                "north": float(bbox.northBoundLatitude) if bbox else None,
                "sbCategories": sorted(cats),
                "sbSystemTypes": sorted(sys_types),
                "maintenanceFrequency": item.get("maintenanceUpdateFrequency"),
                "harvested": True,
            },
            "lon": float(centroid.pointLongitude) if centroid else None,
            "lat": float(centroid.pointLatitude) if centroid else None,
        })

        if resource.isPartOf:
            self.parents.append({"rid": rid, "parent": resource.isPartOf})

        for c in parts.get("creator") or []:
            self._agent(rid, c, "CREATED_BY", position=c.position)
            if c.affiliation:
                self.affiliations.append({"key": agent_key(c), "org": c.affiliation})
        for c in parts.get("qualifiedAttribution") or []:
            self._agent(rid, c, "CONTRIBUTED_BY", role=c.contributorType.value)
        if parts.get("contactPoint"):
            self._agent(rid, parts["contactPoint"], "HAS_CONTACT")
        if parts.get("usgsMetadataContactPoint"):
            self._agent(rid, parts["usgsMetadataContactPoint"], "HAS_METADATA_CONTACT")
        if parts.get("publisher"):
            self._agent(rid, parts["publisher"], "PUBLISHED_BY")

        if ds := parts.get("usgsDataSource"):
            self.centers.append({"rid": rid, "id": ds.dataSourceId or ds.name, "name": ds.name})
        if ma := parts.get("usgsMissionArea"):
            self.missions.append({"rid": rid, "id": ma.missionAreaId or ma.name, "name": ma.name})

        for kw in parts.get("keyword") or []:
            self.keywords.append({
                "rid": rid, "key": keyword_key(kw), "concept": kw.concept,
                "scheme": kw.conceptScheme, "type": kw.conceptType,
            })

        for d in parts.get("distribution") or []:
            url = str(d.downloadURL or d.accessURL or "")
            if not url:
                continue
            self.distributions.append({
                "rid": rid, "key": f"{rid}|{url}",
                "props": {
                    "url": url, "title": d.title, "name": d.name,
                    "description": d.description, "mediaType": d.mediaType,
                    "byteSize": d.byteSize, "modified": d.modified,
                    "checksum": d.checksum.checksumValue if d.checksum else None,
                    "checksumAlgorithm": d.checksum.algorithm if d.checksum else None,
                    "downloadable": d.downloadURL is not None,
                },
            })

        for r in parts.get("relation") or []:
            if r.dataciteRelationType.value == "IsPartOf":
                continue  # represented by IS_PART_OF
            is_doi = r.relatedIdentifierType.value == "DOI"
            self.relations.append({
                "rid": rid,
                "identifier": f"https://doi.org/{r.relatedIdentifier}" if is_doi else r.relatedIdentifier,
                "doi": r.relatedIdentifier if is_doi else None,
                "description": r.description,
                "type": r.dataciteRelationType.value,
                "primary": r.isPrimaryRelatedIdentifier,
            })

    def resolve_agents(self) -> int:
        """Merge agents that share an email or ORCID onto one canonical key.

        ScienceBase sometimes omits the party id on a contact, which would
        otherwise create a second node for the same person keyed by email.
        The canonical key prefers a ScienceBase party id. Returns the number
        of agents merged away.
        """
        canonical: dict[str, str] = {}
        rank = lambda k: (not k.startswith("sb:"), not k.startswith("https://orcid"), k)  # noqa: E731
        by_ident: dict[str, list[str]] = {}
        for key, a in self.agents.items():
            # Org contacts sometimes carry a person's email; never merge an
            # organization with a person.
            is_org = a.get("kind") == "Organization"
            for ident in (a.get("email") and a["email"].lower(), a.get("orcid")):
                if ident:
                    by_ident.setdefault(f"{is_org}|{ident}", []).append(key)
        for keys in by_ident.values():
            # Resolve through any key already merged so groups chain together.
            group = {canonical.get(k, k) for k in keys}
            target = min(group, key=rank)
            for k in keys + list(group):
                if k != target:
                    canonical[k] = target
        # Flatten chains.
        for k in list(canonical):
            while canonical[k] in canonical:
                canonical[k] = canonical[canonical[k]]
        for old, new in canonical.items():
            src, dst = self.agents.pop(old, None), self.agents[new]
            for k, v in (src or {}).items():
                if dst.get(k) is None and v is not None:
                    dst[k] = v
        for row in self.agent_links + self.affiliations:
            row["key"] = canonical.get(row["key"], row["key"])
        # Drop links that became duplicates after merging.
        seen, links = set(), []
        for l in self.agent_links:
            sig = (l["rid"], l["key"], l["rel"], l["role"])
            if sig not in seen:
                seen.add(sig)
                links.append(l)
        self.agent_links = links
        return len(canonical)

    def affiliation_rows(self) -> list[dict]:
        """Resolve affiliation text to an existing Organization agent by
        name when possible, otherwise to an 'org:<name>' agent."""
        orgs_by_name = {
            a["name"].strip().lower(): key
            for key, a in self.agents.items()
            if a["kind"] == "Organization"
        }
        out, seen = [], set()
        for row in self.affiliations:
            name = row["org"].strip().lower()
            org_key = orgs_by_name.get(name, f"org:{name}")
            if (row["key"], org_key) not in seen and org_key != row["key"]:
                seen.add((row["key"], org_key))
                out.append({**row, "orgKey": org_key})
        return out

    def summary(self) -> dict[str, int]:
        return {
            "resources": len(self.resources), "parent links": len(self.parents),
            "agents": len(self.agents), "agent links": len(self.agent_links),
            "keyword links": len(self.keywords), "distributions": len(self.distributions),
            "related works": len(self.relations), "science centers": len(self.centers),
            "mission areas": len(self.missions),
        }


def build_rows(pattern: str) -> GraphRows:
    """Parse the catalog and collect graph rows.

    The parse is ``parse_catalog`` item by item, keeping the raw item next to
    its model. Items that only validate as a plain CatalogedResource
    (projects, folders, citations) still get their contacts, keywords,
    spatial extent, etc. from the same component mappers.
    """
    rows = GraphRows()
    kinds = Counter()
    for item in load_items(pattern):
        try:
            resource = parse_item(item)
        except (ValidationError, KeyError) as e:
            log.warning("skipping %s: %s", item.get("id"), e)
            continue
        if isinstance(resource, Dataset):
            parts = dict(resource)
        else:
            try:
                parts = _dataset_fields(item)
            except ValidationError as e:
                log.warning("no components for %s: %s", item["id"], e)
                parts = {}
        kinds[type(resource).__name__] += 1
        rows.add(item, resource, parts)
    log.info("parsed %s", dict(kinds))
    log.info("merged %d duplicate agents by email/ORCID", rows.resolve_agents())
    return rows


# --------------------------------------------------------------------------
# Cypher
# --------------------------------------------------------------------------
SCHEMA = [
    "CREATE CONSTRAINT resource_id IF NOT EXISTS FOR (r:Resource) REQUIRE r.usgsIdentifier IS UNIQUE",
    "CREATE CONSTRAINT agent_key IF NOT EXISTS FOR (a:Agent) REQUIRE a.key IS UNIQUE",
    "CREATE CONSTRAINT keyword_key IF NOT EXISTS FOR (k:Keyword) REQUIRE k.key IS UNIQUE",
    "CREATE CONSTRAINT distribution_key IF NOT EXISTS FOR (d:Distribution) REQUIRE d.key IS UNIQUE",
    "CREATE CONSTRAINT related_id IF NOT EXISTS FOR (w:RelatedWork) REQUIRE w.identifier IS UNIQUE",
    "CREATE CONSTRAINT center_id IF NOT EXISTS FOR (c:ScienceCenter) REQUIRE c.id IS UNIQUE",
    "CREATE CONSTRAINT mission_id IF NOT EXISTS FOR (m:MissionArea) REQUIRE m.id IS UNIQUE",
    "CREATE INDEX resource_doi IF NOT EXISTS FOR (r:Resource) ON (r.doi)",
    "CREATE INDEX keyword_concept IF NOT EXISTS FOR (k:Keyword) ON (k.concept)",
    "CREATE INDEX agent_name IF NOT EXISTS FOR (a:Agent) ON (a.name)",
    "CREATE POINT INDEX resource_location IF NOT EXISTS FOR (r:Resource) ON (r.location)",
    "CREATE FULLTEXT INDEX resource_text IF NOT EXISTS FOR (r:Resource) "
    "ON EACH [r.title, r.description, r.purpose, r.citation]",
    "CREATE FULLTEXT INDEX keyword_text IF NOT EXISTS FOR (k:Keyword) ON EACH [k.concept]",
    "CREATE FULLTEXT INDEX agent_text IF NOT EXISTS FOR (a:Agent) ON EACH [a.name]",
]

Q_RESOURCES = """
UNWIND $rows AS row
MERGE (r:Resource {usgsIdentifier: row.rid})
SET r += row.props
SET r.location = CASE WHEN row.lon IS NULL THEN null
                      ELSE point({longitude: row.lon, latitude: row.lat}) END
WITH r, row
SET r:$(row.labels)
"""

Q_PARENTS = """
UNWIND $rows AS row
MATCH (c:Resource {usgsIdentifier: row.rid})
MERGE (p:Resource {usgsIdentifier: row.parent})
  ON CREATE SET p.harvested = false,
                p.url = 'https://www.sciencebase.gov/catalog/item/' + row.parent
MERGE (c)-[:IS_PART_OF]->(p)
"""

Q_AGENTS = """
UNWIND $rows AS row
MERGE (a:Agent {key: row.key})
SET a.name = row.name, a.nameType = row.nameType, a.orcid = row.orcid,
    a.email = row.email, a.entityId = row.entityId
WITH a, row WHERE row.kind IS NOT NULL
SET a:$(row.kind)
"""

# One query per relationship type keeps the types static (indexable, readable).
Q_AGENT_LINK = """
UNWIND $rows AS row
MATCH (r:Resource {{usgsIdentifier: row.rid}})
MATCH (a:Agent {{key: row.key}})
MERGE (r)-[l:{rel}{merge_props}]->(a)
SET l.position = row.position
"""
# Same agent may hold several contributor roles on one resource.
AGENT_LINK_MERGE_PROPS = {"CONTRIBUTED_BY": " {role: row.role}"}

Q_AFFILIATIONS = """
UNWIND $rows AS row
MATCH (a:Agent {key: row.key})
MERGE (o:Agent {key: row.orgKey})
  ON CREATE SET o.name = row.org, o.nameType = 'Organizational'
SET o:Organization
MERGE (a)-[:AFFILIATED_WITH]->(o)
"""

Q_KEYWORDS = """
UNWIND $rows AS row
MATCH (r:Resource {usgsIdentifier: row.rid})
MERGE (k:Keyword {key: row.key})
  ON CREATE SET k.concept = row.concept, k.scheme = row.scheme, k.type = row.type
MERGE (r)-[:HAS_KEYWORD]->(k)
"""

Q_DISTRIBUTIONS = """
UNWIND $rows AS row
MATCH (r:Resource {usgsIdentifier: row.rid})
MERGE (d:Distribution {key: row.key})
SET d += row.props
MERGE (r)-[:HAS_DISTRIBUTION]->(d)
"""

Q_RELATIONS = """
UNWIND $rows AS row
MATCH (r:Resource {usgsIdentifier: row.rid})
MERGE (w:RelatedWork {identifier: row.identifier})
SET w.doi = row.doi, w.description = coalesce(w.description, row.description)
MERGE (r)-[l:RELATED_TO {type: row.type}]->(w)
SET l.primary = row.primary
WITH r, w WHERE w.doi IS NOT NULL
MATCH (other:Resource {doi: w.doi})
MERGE (w)-[:SAME_AS]->(other)
"""

Q_CENTERS = """
UNWIND $rows AS row
MATCH (r:Resource {usgsIdentifier: row.rid})
MERGE (c:ScienceCenter {id: row.id}) SET c.name = row.name
MERGE (r)-[:MANAGED_BY]->(c)
"""

Q_MISSIONS = """
UNWIND $rows AS row
MATCH (r:Resource {usgsIdentifier: row.rid})
MERGE (m:MissionArea {id: row.id}) SET m.name = row.name
MERGE (r)-[:IN_MISSION_AREA]->(m)
"""


def batches(rows: list, size: int = BATCH_SIZE) -> Iterable[list]:
    for i in range(0, len(rows), size):
        yield rows[i:i + size]


def write(driver, database: str, query: str, rows: list, label: str) -> None:
    if not rows:
        return
    for chunk in batches(rows):
        driver.execute_query(query, rows=chunk, database_=database)
    log.info("wrote %-22s %6d rows", label, len(rows))


def load(rows: GraphRows, settings: dict[str, str]) -> None:
    if not settings["password"]:
        sys.exit("NEO4J_PASSWORD is not set (environment or .env)")
    db = settings["database"]
    with GraphDatabase.driver(settings["uri"], auth=(settings["user"], settings["password"])) as driver:
        driver.verify_connectivity()
        for stmt in SCHEMA:
            driver.execute_query(stmt, database_=db)
        driver.execute_query("CALL db.awaitIndexes(300)", database_=db)

        write(driver, db, Q_RESOURCES, rows.resources, "resources")
        write(driver, db, Q_PARENTS, rows.parents, "IS_PART_OF")
        write(driver, db, Q_AGENTS, list(rows.agents.values()), "agents")
        for rel in sorted({l["rel"] for l in rows.agent_links}):
            query = Q_AGENT_LINK.format(rel=rel, merge_props=AGENT_LINK_MERGE_PROPS.get(rel, ""))
            write(driver, db, query,
                  [l for l in rows.agent_links if l["rel"] == rel], rel)
        write(driver, db, Q_AFFILIATIONS, rows.affiliation_rows(), "AFFILIATED_WITH")
        write(driver, db, Q_KEYWORDS, rows.keywords, "keywords")
        write(driver, db, Q_DISTRIBUTIONS, rows.distributions, "distributions")
        write(driver, db, Q_RELATIONS, rows.relations, "related works")
        write(driver, db, Q_CENTERS, rows.centers, "science centers")
        write(driver, db, Q_MISSIONS, rows.missions, "mission areas")

        counts, _, _ = driver.execute_query(
            "MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS n ORDER BY n DESC",
            database_=db,
        )
        print("Node counts:", {r["label"]: r["n"] for r in counts})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--glob", default=RAW_GLOB, help="harvested JSON files to load")
    ap.add_argument("--dry-run", action="store_true", help="parse and count rows only")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    rows = build_rows(args.glob)
    print("Rows:", rows.summary())
    if not args.dry_run:
        load(rows, neo4j_settings())


if __name__ == "__main__":
    main()
