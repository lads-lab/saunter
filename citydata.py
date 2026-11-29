import json, re, shutil, subprocess
from pathlib import Path

import time
from urllib.parse import quote
import numpy as np
import requests

import re
from math import radians, sin, cos, asin, sqrt

import geopandas as gpd
import networkx as nx
import osmnx as ox
from shapely.geometry import shape

HEADERS = {"User-Agent": "walking-route-planner/0.1 (personal project; your-email@example.com)"}
CACHE = Path("data/wiki_cache.json")
NON_WP = {"commonswiki", "specieswiki", "metawiki", "wikidatawiki", "mediawikiwiki",
          "foundationwiki", "incubatorwiki"}

DATA = Path("data")
EXTRACTS = DATA / "extracts"
CITIES = DATA / "cities"         

POI_TAGS = {
    "tourism": ["attraction", "museum", "viewpoint", "artwork", "gallery"],
    "historic": ["castle", "monument", "memorial", "ruins", "archaeological_site", "fort"],
    "leisure": ["park"],
}

ox.settings.useful_tags_way = sorted(
    set(ox.settings.useful_tags_way)
    | {"foot", "sidewalk", "sidewalk:both", "sidewalk:left", "sidewalk:right"}
)

_HIGHWAY_BAD = re.compile(
    r"abandoned|bus_guideway|construction|cycleway|motor|no|planned|platform"
    r"|proposed|raceway|razed|rest_area|services"
)
_EXCLUDE_IF_MATCHES = {
    "area": "yes", "access": "private", "foot": "no", "service": "private",
    "sidewalk": "separate", "sidewalk:both": "separate",
    "sidewalk:left": "separate", "sidewalk:right": "separate",
}

SPARQL = "https://query.wikidata.org/sparql"
BAD_TYPES = {"Q5"}

def _vals(v):
    return v if isinstance(v, list) else [v]


def _walkable(d):
    hw = d.get("highway")
    if not hw or any(_HIGHWAY_BAD.search(h) for h in _vals(hw)):
        return False
    for key, pat in _EXCLUDE_IF_MATCHES.items():
        v = d.get(key)
        if v is not None and any(re.search(pat, x) for x in _vals(v)):
            return False
    return True


def _osmium(*args):
    subprocess.run(["osmium", *map(str, args)], check=True)


def _pick_extract(bounds):
    pbfs = sorted(EXTRACTS.glob("*.osm.pbf"))
    if not pbfs:
        raise FileNotFoundError(f"No .osm.pbf files in {EXTRACTS}")
    if len(pbfs) == 1:
        return pbfs[0]
    minx, miny, maxx, maxy = bounds
    best = None
    for p in pbfs:
        out = subprocess.run(
            ["osmium", "fileinfo", "-g", "header.boxes", str(p)],
            capture_output=True, text=True, check=True,
        ).stdout
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", out)]
        if len(nums) < 4:
            continue
        x0, y0, x1, y1 = nums[:4]
        if x0 <= minx and y0 <= miny and x1 >= maxx and y1 >= maxy:
            area = (x1 - x0) * (y1 - y0)
            if best is None or area < best[0]:
                best = (area, p)
    if best is None:
        raise ValueError("No extract in data/extracts/ contains this place; download another or pass pbf=")
    return best[1]


def load_city(place, pbf=None, force=False):
    slug = re.sub(r"[^a-z0-9]+", "-", place.lower()).strip("-")
    out = CITIES / slug
    graph_f, pois_f = out / "walk.graphml", out / "pois.parquet"
    if graph_f.exists() and pois_f.exists() and not force:
        return ox.load_graphml(graph_f), gpd.read_parquet(pois_f)

    if shutil.which("osmium") is None:
        raise RuntimeError("osmium-tool not found on PATH")
    out.mkdir(parents=True, exist_ok=True)

    boundary_f = out / "boundary.geojson"
    if boundary_f.exists():
        geom = shape(json.loads(boundary_f.read_text()))
    else:
        geom = ox.geocode_to_gdf(place).geometry.iloc[0]
        if geom.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"{place!r} resolved to a {geom.geom_type}, not an area; make the query more specific")
        boundary_f.write_text(json.dumps(geom.__geo_interface__))

    pbf = Path(pbf) if pbf else _pick_extract(geom.bounds)
    city_pbf = out / "city.osm.pbf"
    _osmium("extract", "-p", boundary_f, "-s", "smart", pbf, "-o", city_pbf, "--overwrite")

    _osmium("tags-filter", city_pbf, "w/highway", "-o", out / "highways.osm.pbf", "--overwrite")
    _osmium("cat", out / "highways.osm.pbf", "-o", out / "highways.osm", "--overwrite")
    _osmium("tags-filter", city_pbf, "nwr/tourism", "nwr/historic", "nwr/leisure=park",
            "-o", out / "pois.osm.pbf", "--overwrite")
    _osmium("cat", out / "pois.osm.pbf", "-o", out / "pois.osm", "--overwrite")

    G = ox.graph.graph_from_xml(str(out / "highways.osm"),
                                bidirectional=True, simplify=False, retain_all=True)
    G.remove_edges_from([(u, v, k) for u, v, k, d in G.edges(keys=True, data=True)
                         if not _walkable(d)])
    G.remove_nodes_from(list(nx.isolates(G)))
    G = ox.truncate.largest_component(G)
    G = ox.simplification.simplify_graph(G)
    ox.save_graphml(G, graph_f)

    pois = ox.features.features_from_xml(str(out / "pois.osm"), tags=POI_TAGS)
    pois = pois.drop(columns=[c for c in ("nodes", "members") if c in pois.columns])
    pois = pois.reset_index()
    pois.to_parquet(pois_f)

    return G, pois


def _load_cache():
    return json.loads(CACHE.read_text()) if CACHE.exists() else {}


def _save_cache(cache):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(cache))


def wikidata_stats(qids):
    """{qid: {"sitelinks": n_wikipedia_editions, "enwiki": title or None}}"""
    cache = _load_cache()
    todo = [q for q in set(qids) if q not in cache]
    for i in range(0, len(todo), 50):
        chunk = todo[i:i + 50]
        r = requests.get("https://www.wikidata.org/w/api.php", headers=HEADERS, timeout=30, params={
            "action": "wbgetentities", "ids": "|".join(chunk),
            "props": "sitelinks", "format": "json"})
        r.raise_for_status()
        for q, ent in r.json().get("entities", {}).items():
            sl = ent.get("sitelinks", {})
            wp = [k for k in sl if k.endswith("wiki") and k not in NON_WP]
            cache[q] = {"sitelinks": len(wp), "enwiki": sl.get("enwiki", {}).get("title")}
        time.sleep(0.2)
    _save_cache(cache)
    return {q: cache[q] for q in qids if q in cache}


def enwiki_views(title, start="20251101", end="20261031"):
    """Total English Wikipedia views (human traffic) over the date range."""
    cache = _load_cache()
    key = f"views:{title}"
    if key in cache:
        return cache[key]
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
           f"en.wikipedia/all-access/user/{quote(title.replace(' ', '_'), safe='')}"
           f"/monthly/{start}/{end}")
    r = requests.get(url, headers=HEADERS, timeout=30)
    views = 0 if r.status_code == 404 else sum(i["views"] for i in r.json()["items"])
    if r.status_code not in (200, 404):
        r.raise_for_status()
    cache[key] = views
    _save_cache(cache)
    time.sleep(0.05)
    return views

def pois_scoring(G, pois):
    pts = pois.geometry.representative_point()
    pois["lon"], pois["lat"] = pts.x, pts.y
    pois["node"] = ox.distance.nearest_nodes(G, pois["lon"].values, pois["lat"].values)
    pois = pois.drop_duplicates("node").reset_index() 
    has = lambda col: pois[col].notna() if col in pois else False
    pois = pois[has("name")]

    qids = pois["wikidata"].dropna().unique().tolist() if "wikidata" in pois else []
    # stats = wikidata_stats(qids)
    info = wikidata_types(qids)
    def wikidata_ok(row, max_km=3.0):
        q = row.get("wikidata")
        i = info.get(q) if isinstance(q, str) else None
        if i is None:
            return False
        if set(i["types"]) & BAD_TYPES:
            return False
        if i["coord"] and haversine_km(row["lat"], row["lon"], *i["coord"]) > max_km:
            return False
        return True

    # print(stats)
    pois["wd_ok"] = pois.apply(wikidata_ok, axis=1)
    stats = wikidata_stats(pois.loc[pois.wd_ok, "wikidata"].tolist())
    pois = dedupe_by_qid(pois)
    pois["sitelinks"] = pois["wikidata"].map(lambda q: stats.get(q, {}).get("sitelinks", 0)).where(pois.wd_ok, 0)
    pois["enwiki"] = pois["wikidata"].map(lambda q: stats.get(q, {}).get("enwiki")).where(pois.wd_ok)
    has = lambda col: pois[col].notna() if col in pois else False
    pois = pois[has("enwiki")]
    pois["views"] = pois["enwiki"].map(lambda t: enwiki_views(t) if isinstance(t, str) else 0)
    pois["score"] = 1 + np.log1p(5*pois["sitelinks"]) + 0.5 * np.log10(1 + 5*pois["views"])

    return pois

def wikidata_types(qids):
    """{qid: {"types": set of P31 QIDs, "coord": (lat, lon) or None}}"""
    cache = _load_cache()
    todo = [q for q in set(qids) if f"info:{q}" not in cache]
    for i in range(0, len(todo), 100):
        chunk = todo[i:i + 100]
        values = " ".join(f"wd:{q}" for q in chunk)
        query = f"""
        SELECT ?item ?type ?coord WHERE {{
          VALUES ?item {{ {values} }}
          OPTIONAL {{ ?item wdt:P31 ?type }}
          OPTIONAL {{ ?item wdt:P625 ?coord }}
        }}"""
        r = requests.post(SPARQL, data={"query": query}, timeout=60,
                          headers={**HEADERS, "Accept": "application/sparql-results+json"})
        r.raise_for_status()
        found = {q: {"types": set(), "coord": None} for q in chunk}
        for b in r.json()["results"]["bindings"]:
            q = b["item"]["value"].rsplit("/", 1)[-1]
            if q not in found:
                continue                      # e.g. a merged or redirected item
            if "type" in b:
                found[q]["types"].add(b["type"]["value"].rsplit("/", 1)[-1])
            if "coord" in b and found[q]["coord"] is None:
                m = re.match(r"Point\(([-\d.eE+]+) ([-\d.eE+]+)\)", b["coord"]["value"])
                if m:
                    found[q]["coord"] = (float(m.group(2)), float(m.group(1)))   # WKT is lon lat
        for q, v in found.items():
            cache[f"info:{q}"] = {"types": sorted(v["types"]), "coord": v["coord"]}
        time.sleep(1)
    _save_cache(cache)
    return {q: cache[f"info:{q}"] for q in qids if f"info:{q}" in cache}


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = radians(lat1), radians(lat2)
    a = sin((p2 - p1) / 2) ** 2 + cos(p1) * cos(p2) * sin(radians(lon2 - lon1) / 2) ** 2
    return 6371 * 2 * asin(sqrt(a))

def dedupe_by_qid(pois, max_dist_m=300):
    pois = pois.copy()
    pois["_richness"] = pois.notna().sum(axis=1)
    has_q = pois["wikidata"].notna() & pois["wd_ok"]

    keep_idx = list(pois.index[~has_q])              
    for _, g in pois[has_q].groupby("wikidata"):
        kept = []                                 
        for idx, row in g.sort_values("_richness", ascending=False).iterrows():
            if all(haversine_km(row["lat"], row["lon"], la, lo) * 1000 > max_dist_m
                   for _, la, lo in kept):
                kept.append((idx, row["lat"], row["lon"]))
        keep_idx += [i for i, _, _ in kept]

    return pois.loc[keep_idx].drop(columns="_richness").sort_index()

def zoom_to(ax, df, pad_frac=0.15, min_span=0.004):
    minx, maxx = df["lon"].min(), df["lon"].max()
    miny, maxy = df["lat"].min(), df["lat"].max()
    dx = max(maxx - minx, min_span)          
    dy = max(maxy - miny, min_span)          
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    ax.set_xlim(cx - dx * (0.5 + pad_frac), cx + dx * (1.5 + pad_frac))
    ax.set_ylim(cy - dy * (0.5 + pad_frac), cy + dy * (0.5 + pad_frac))

def plot(G, pois, start=None, n=10, zoom=True, annotate=False):
    fig, ax = ox.plot_graph(
        G,
        node_size=0,
        edge_color="#cccccc",
        edge_linewidth=0.8,
        bgcolor="white",
        show=False,
        close=False,
    )
    top = pois.nlargest(n, "score")
    if zoom:
        zoom_to(ax, top)
    top.plot(ax=ax, color="crimson", markersize=40, zorder=3)
    if annotate:
        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            ax.annotate(f"{rank}. {row['enwiki']}", (row["lon"], row["lat"]),
                xytext=(4, 4), textcoords="offset points", fontsize=8, zorder=4)
    if start:
        ax.scatter(start[1], start[0], c="blue")