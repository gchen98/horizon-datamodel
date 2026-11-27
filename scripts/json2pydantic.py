"""Parse harvested ScienceBase item JSON into horizon pydantic models.

Each harvested page (e.g. ``water_use/offset_00100.json``) is a ScienceBase
search response with an ``items`` list. Every item becomes a
``CatalogedResource``. When an item carries enough metadata to satisfy the
richer ``Dataset`` model (citation, publication date, creators, contacts...),
it is returned as a ``Dataset`` (a ``CatalogedResource`` subclass) so that the
relationships needed for the graph load (creators, keywords, distributions,
parent/child, related publications) are preserved.

Usage:
    python scripts/json2pydantic.py [GLOB]     # default: water_use/*.json
"""

import glob
import json
import logging
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from horizon.CatalogedResource import (  # noqa: E402
    AccessRightsEnum,
    CatalogedResource,
    UsgsAssetTypeEnum,
)
from horizon.Dataset import (  # noqa: E402
    AlternateIdentifier,
    AlternateIdentifierTypeEnum,
    DataciteRelationTypeEnum,
    Dataset,
    Keyword,
    PeriodOfTime,
    RelatedIdentifier,
    RelatedIdentifierTypeEnum,
    UsgsDataSource,
    UsgsMissionArea,
)
from horizon.Distribution import Checksum, Distribution  # noqa: E402
from horizon.Entity import (  # noqa: E402
    Contributor,
    ContributorTypeEnum,
    Creator,
    Entity,
    NameTypeEnum,
)
from horizon.License import License  # noqa: E402
from horizon.Location import BoundingBox, Centroid, Location  # noqa: E402

log = logging.getLogger(__name__)

RAW_GLOB = str(REPO_ROOT / "water_use" / "*.json")

# ScienceBase item JSON has no license field. USGS-authored data are U.S.
# public domain; this default is applied only when nothing better is known.
DEFAULT_LICENSE = License(
    licenseIdentifier="CC0-1.0",
    license="Creative Commons Zero v1.0 Universal (U.S. Government public domain)",
    licenseUri="https://creativecommons.org/publicdomain/zero/1.0/",
    licenseIdentifierScheme="SPDX",
    schemeUri="https://spdx.org/licenses/",
)

# Used when a USGS data release has no Publisher contact (USGS is always the
# publisher of a USGS data release). 18139 is ScienceBase's party id for USGS.
USGS_PUBLISHER = {
    "name": "U.S. Geological Survey",
    "oldPartyId": 18139,
    "contactType": "organization",
}

CREATOR_ROLES = {"originator", "author", "creator"}

# ScienceBase contact "type" -> DataCite contributorType
CONTRIBUTOR_ROLES = {
    "distributor": ContributorTypeEnum.Distributor,
    "funding agency": ContributorTypeEnum.Sponsor,
    "funder": ContributorTypeEnum.Sponsor,
    "principal investigator": ContributorTypeEnum.ProjectLeader,
    "project chief": ContributorTypeEnum.ProjectLeader,
    "co-investigator": ContributorTypeEnum.Researcher,
    "participant": ContributorTypeEnum.ProjectMember,
    "cooperator/partner": ContributorTypeEnum.Sponsor,
    "editor": ContributorTypeEnum.Editor,
    "curator": ContributorTypeEnum.DataCurator,
    "custodian": ContributorTypeEnum.DataManager,
    "data owner": ContributorTypeEnum.RightsHolder,
    "contact": ContributorTypeEnum.ContactPerson,
    "material request contact": ContributorTypeEnum.ContactPerson,
    "process contact": ContributorTypeEnum.ContactPerson,
    "fiscal agent": ContributorTypeEnum.Sponsor,
    "institution": ContributorTypeEnum.HostingInstitution,
    "contributor": ContributorTypeEnum.Other,
}

# Roles that are mapped onto dedicated Dataset fields instead of
# qualifiedAttribution.
DEDICATED_ROLES = CREATOR_ROLES | {
    "point of contact",
    "metadata contact",
    "publisher",
    "sdc data owner",
    "usgs mission area",
}

# ScienceBase webLink types that describe a related resource rather than an
# access point to this resource.
RELATION_WEBLINK_TYPES = {
    "related_primary_publication": (DataciteRelationTypeEnum.IsSupplementTo, True),
    "related_publication": (DataciteRelationTypeEnum.IsReferencedBy, False),
    "method": (DataciteRelationTypeEnum.IsDocumentedBy, False),
}

ALT_ID_TYPES = {
    "ark": AlternateIdentifierTypeEnum.ARK,
    "igsn": AlternateIdentifierTypeEnum.IGSN,
    "lsid": AlternateIdentifierTypeEnum.LSID,
    "purl": AlternateIdentifierTypeEnum.PURL,
    "file identifier": AlternateIdentifierTypeEnum.MetadataIdentifier,
}

DOI_RE = re.compile(r"(10\.\d{4,9}/\S+)", re.IGNORECASE)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def load_items(pattern: str = RAW_GLOB) -> list[dict[str, Any]]:
    """Return every raw ScienceBase item from the harvested page files."""
    return [
        item
        for f in sorted(glob.glob(pattern))
        for item in json.loads(Path(f).read_text())["items"]
    ]


def _parse_date(value: str | None) -> date | None:
    """Parse 'YYYY', 'YYYY-MM' or 'YYYY-MM-DD[...]' into a date."""
    if not value:
        return None
    value = value.strip()
    for fmt, length in (("%Y-%m-%d", 10), ("%Y-%m", 7), ("%Y", 4)):
        try:
            return datetime.strptime(value[:length], fmt).date()
        except ValueError:
            continue
    return None


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        d = _parse_date(value)
        return datetime(d.year, d.month, d.day) if d else None


def _dates_by_type(item: dict) -> dict[str, str]:
    """Lower-cased date type -> dateString (first occurrence wins)."""
    out: dict[str, str] = {}
    for d in item.get("dates", []):
        out.setdefault((d.get("type") or "").lower(), d.get("dateString"))
    return out


def _doi(item: dict) -> str | None:
    for ident in item.get("identifiers", []):
        if (ident.get("type") or "").lower() == "doi":
            m = DOI_RE.search(ident.get("key", ""))
            if m:
                return m.group(1)
    return None


def _is_usgs_release(item: dict) -> bool:
    return "Data Release" in item.get("systemTypes", []) or "U.S. Geological Survey data release" in (
        item.get("citation") or ""
    )


def _role(contact: dict) -> str:
    return (contact.get("type") or "").strip().lower()


# --------------------------------------------------------------------------
# Entities
# --------------------------------------------------------------------------
def _name_type(contact: dict) -> NameTypeEnum | None:
    ctype = (contact.get("contactType") or "").lower()
    if ctype == "organization":
        return NameTypeEnum.organizational
    if ctype == "person":
        email = (contact.get("email") or "").lower()
        return (
            NameTypeEnum.usgs_personal
            if email.endswith("@usgs.gov")
            else NameTypeEnum.personal
        )
    return None


def _entity_kwargs(contact: dict) -> dict[str, Any]:
    orcid = contact.get("orcId")
    party = contact.get("oldPartyId")
    return {
        "entity_id": str(party) if party is not None else None,
        "name": (contact.get("name") or "").strip() or "Unknown",
        "nameType": _name_type(contact),
        "nameIdentifier": f"https://orcid.org/{orcid}" if orcid else None,
        "email": contact.get("email"),
    }


def _affiliation(contact: dict) -> str | None:
    org = contact.get("organization") or {}
    return org.get("displayText") or None


def to_entity(contact: dict) -> Entity:
    return Entity(**_entity_kwargs(contact))


def to_creator(contact: dict, position: int) -> Creator:
    return Creator(
        **_entity_kwargs(contact),
        position=position,
        affiliation=_affiliation(contact),
    )


def to_contributor(contact: dict, position: int) -> Contributor:
    return Contributor(
        **_entity_kwargs(contact),
        position=position,
        affiliation=_affiliation(contact),
        contributorType=CONTRIBUTOR_ROLES.get(_role(contact), ContributorTypeEnum.Other),
    )


# --------------------------------------------------------------------------
# Other Dataset components
# --------------------------------------------------------------------------
def to_keywords(item: dict) -> list[Keyword]:
    keywords, seen = [], set()
    for tag in item.get("tags", []):
        concept = (tag.get("name") or "").strip()
        scheme = tag.get("scheme")
        if not concept:
            continue
        if scheme in (None, "", "None"):
            scheme = None
        key = (concept.lower(), scheme)
        if key in seen:
            continue
        seen.add(key)
        keywords.append(
            Keyword(concept=concept, conceptScheme=scheme, conceptType=tag.get("type"))
        )
    return keywords


def to_location(item: dict) -> Location | None:
    spatial = item.get("spatial") or {}
    bb = spatial.get("boundingBox")
    pt = spatial.get("representationalPoint")
    if not bb and not pt:
        return None
    bbox = (
        BoundingBox(
            westBoundLongitude=str(bb["minX"]),
            eastBoundLongitude=str(bb["maxX"]),
            southBoundLatitude=str(bb["minY"]),
            northBoundLatitude=str(bb["maxY"]),
        )
        if bb
        else None
    )
    centroid = (
        Centroid(pointLongitude=str(pt[0]), pointLatitude=str(pt[1]))
        if pt and len(pt) == 2
        else None
    )
    return Location(bbox=bbox, centroid=centroid)


def to_distributions(item: dict) -> list[Distribution]:
    dists: list[Distribution] = []
    landing = (item.get("link") or {}).get("url")
    if landing:
        dists.append(Distribution(title="Data Landing Page", accessURL=landing))

    for f in item.get("files", []):
        cs = f.get("checksum") or {}
        dists.append(
            Distribution(
                title=f.get("title") or "Data File",
                name=f.get("name"),
                mediaType=f.get("contentType"),
                downloadURL=f.get("downloadUri") or f.get("url"),
                byteSize=f.get("size"),
                checksum=(
                    Checksum(algorithm=cs["type"], checksumValue=cs["value"].lower())
                    if cs.get("type") and cs.get("value")
                    else None
                ),
                modified=_parse_datetime(f.get("dateUploaded")),
                useForPreview=f.get("useForPreview"),
            )
        )

    for link in item.get("distributionLinks", []):
        dists.append(
            Distribution(
                title=link.get("typeLabel") or link.get("title") or "Data Service",
                description=link.get("title"),
                accessURL=link["uri"],
            )
        )

    for link in item.get("webLinks", []):
        if (link.get("type") or "").lower() in RELATION_WEBLINK_TYPES:
            continue
        try:
            dists.append(
                Distribution(
                    title=link.get("typeLabel") or link.get("type") or "Web Link",
                    description=link.get("title"),
                    accessURL=link["uri"],
                )
            )
        except ValidationError:
            log.debug("skipping invalid webLink %s on %s", link.get("uri"), item["id"])
    return dists


def to_relations(item: dict) -> list[RelatedIdentifier]:
    relations, seen = [], set()

    parent = item.get("parentId")
    if parent:
        relations.append(
            RelatedIdentifier(
                dataciteRelationType=DataciteRelationTypeEnum.IsPartOf,
                relatedIdentifier=f"https://www.sciencebase.gov/catalog/item/{parent}",
                isPrimaryRelatedIdentifier=False,
                relatedIdentifierType=RelatedIdentifierTypeEnum.URL,
                description="ScienceBase parent item",
            )
        )

    for link in item.get("webLinks", []):
        rel = RELATION_WEBLINK_TYPES.get((link.get("type") or "").lower())
        uri = link.get("uri")
        if not rel or not uri or uri in seen:
            continue
        seen.add(uri)
        relation_type, primary = rel
        m = DOI_RE.search(uri)
        relations.append(
            RelatedIdentifier(
                dataciteRelationType=relation_type,
                relatedIdentifier=m.group(1) if m else uri,
                isPrimaryRelatedIdentifier=primary,
                relatedIdentifierType=(
                    RelatedIdentifierTypeEnum.DOI if m else RelatedIdentifierTypeEnum.URL
                ),
                description=link.get("title"),
            )
        )
    return relations


def to_alternate_identifiers(item: dict) -> list[AlternateIdentifier]:
    alts = []
    for ident in item.get("identifiers", []):
        itype = (ident.get("type") or "").lower()
        key = ident.get("key")
        if not key or itype == "doi":
            continue
        alts.append(
            AlternateIdentifier(
                alternateIdentifier=str(key),
                alternateIdentifierType=ALT_ID_TYPES.get(
                    itype, AlternateIdentifierTypeEnum.LocalIdentifier
                ),
            )
        )
    return alts


# --------------------------------------------------------------------------
# Item -> model
# --------------------------------------------------------------------------
def _asset_type(item: dict) -> UsgsAssetTypeEnum:
    cats = {c.lower() for c in item.get("browseCategories", [])}
    types = {t.lower() for t in item.get("browseTypes", [])}
    if "publication" in cats or "citation" in types or "journal citation" in types:
        return UsgsAssetTypeEnum.publication
    if "software" in cats:
        return UsgsAssetTypeEnum.software
    if "model" in cats:
        return UsgsAssetTypeEnum.model
    # Data, Data Release*, Project, Folder, etc. The horizon enum has no
    # "Project"/"Collection" value yet, so they fall back to Data.
    return UsgsAssetTypeEnum.data


def _base_fields(item: dict) -> dict[str, Any]:
    prov = item.get("provenance") or {}
    dates = _dates_by_type(item)
    created = _parse_datetime(prov.get("dateCreated") or dates.get("datecreated"))
    modified = _parse_datetime(prov.get("lastUpdated") or dates.get("lastupdated")) or created
    doi = _doi(item)
    self_url = (item.get("link") or {}).get("url")
    return {
        "usgsIdentifier": item["id"],
        "identifier": f"https://doi.org/{doi}" if doi else self_url,
        "title": item["title"],
        "usgsAssetType": _asset_type(item),
        "usgsHasPart": item.get("hasChildren"),
        "isPartOf": item.get("parentId"),
        "usgsCreated": created,
        "usgsModified": modified,
        "description": item.get("summary") or item.get("body") or "",
        # Anything harvested from the public ScienceBase API is public.
        "accessRights": AccessRightsEnum.public,
    }


def _dataset_fields(item: dict) -> dict[str, Any]:
    contacts = item.get("contacts", [])
    by_role: dict[str, list[dict]] = {}
    for c in contacts:
        by_role.setdefault(_role(c), []).append(c)

    def first(*roles: str) -> dict | None:
        for r in roles:
            if by_role.get(r):
                return by_role[r][0]
        return None

    creators = [
        to_creator(c, pos)
        for pos, c in enumerate((c for c in contacts if _role(c) in CREATOR_ROLES), 1)
    ]
    contributors = [
        to_contributor(c, pos)
        for pos, c in enumerate(
            (c for c in contacts if _role(c) not in DEDICATED_ROLES and c.get("name")), 1
        )
    ]

    first_creator = next((c for c in contacts if _role(c) in CREATOR_ROLES), None)
    poc = first("point of contact", "contact", "principal investigator", "metadata contact")
    poc = poc or first_creator
    meta = first("metadata contact") or poc
    publisher = first("publisher")
    if publisher is None and _is_usgs_release(item):
        publisher = USGS_PUBLISHER
    owner = first("sdc data owner", "data owner")
    mission = first("usgs mission area")

    dates = _dates_by_type(item)
    start, end = _parse_date(dates.get("start")), _parse_date(dates.get("end"))

    fields: dict[str, Any] = {
        "usgsCitation": item.get("citation"),
        "issued": _parse_date(dates.get("publication") or dates.get("release")),
        "modified": _parse_datetime((item.get("provenance") or {}).get("lastUpdated")),
        "temporal": PeriodOfTime(startDate=start, endDate=end) if start or end else None,
        "creator": creators,
        "contactPoint": to_entity(poc) if poc else None,
        "usgsMetadataContactPoint": to_entity(meta) if meta else None,
        "usgsDataSource": (
            UsgsDataSource(name=owner["name"], dataSourceId=str(owner.get("oldPartyId", "")))
            if owner
            else None
        ),
        "usgsMissionArea": (
            UsgsMissionArea(
                name=mission["name"],
                missionAreaId=str((mission.get("organization") or {}).get("directoryId", "")),
            )
            if mission
            else None
        ),
        "qualifiedAttribution": contributors or None,
        "publisher": to_entity(publisher) if publisher else None,
        "distribution": to_distributions(item),
        "license": DEFAULT_LICENSE,
        "usgsPurpose": item.get("purpose"),
        "keyword": to_keywords(item) or None,
        "spatial": to_location(item),
        "relation": to_relations(item) or None,
        "alternateIdentifier": to_alternate_identifiers(item) or None,
    }
    return fields


def parse_item(item: dict) -> CatalogedResource:
    """Convert one ScienceBase item into a Dataset, or a CatalogedResource
    when the item lacks the metadata a Dataset requires."""
    base = _base_fields(item)
    try:
        return Dataset(**base, **_dataset_fields(item))
    except ValidationError as e:
        missing = sorted({".".join(map(str, err["loc"])) for err in e.errors()})
        log.debug("%s is not a full Dataset (%s)", item["id"], ", ".join(missing))
        return CatalogedResource(**base)


def parse_catalog(pattern: str = RAW_GLOB) -> list[CatalogedResource]:
    """Parse every harvested ScienceBase item matching ``pattern``.

    Items that cannot be parsed even as a CatalogedResource are logged and
    skipped.
    """
    resources: list[CatalogedResource] = []
    for item in load_items(pattern):
        try:
            resources.append(parse_item(item))
        except (ValidationError, KeyError) as e:
            log.warning("skipping %s: %s", item.get("id"), e)
    return resources


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pattern = sys.argv[1] if len(sys.argv) > 1 else RAW_GLOB
    resources = parse_catalog(pattern)
    kinds = Counter(type(r).__name__ for r in resources)
    assets = Counter(r.usgsAssetType.value for r in resources)
    print(f"Parsed {len(resources)} resources from {pattern}")
    print(f"  model types: {dict(kinds)}")
    print(f"  asset types: {dict(assets)}")


if __name__ == "__main__":
    main()
