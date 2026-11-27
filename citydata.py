import json, re, shutil, subprocess
from pathlib import Path

import geopandas as gpd
import networkx as nx
import osmnx as ox
from shapely.geometry import shape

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
    """One extract -> use it. Several -> smallest whose header bbox contains the place."""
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
    """Return (walk_graph, pois_gdf) for `place`, building and caching on first use."""
    slug = re.sub(r"[^a-z0-9]+", "-", place.lower()).strip("-")
    out = CITIES / slug
    graph_f, pois_f = out / "walk.graphml", out / "pois.parquet"
    if graph_f.exists() and pois_f.exists() and not force:
        return ox.load_graphml(graph_f), gpd.read_parquet(pois_f)

    if shutil.which("osmium") is None:
        raise RuntimeError("osmium-tool not found on PATH")
    out.mkdir(parents=True, exist_ok=True)

    # 1. Place boundary (one Nominatim request, then cached)
    boundary_f = out / "boundary.geojson"
    if boundary_f.exists():
        geom = shape(json.loads(boundary_f.read_text()))
    else:
        geom = ox.geocode_to_gdf(place).geometry.iloc[0]
        if geom.geom_type not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"{place!r} resolved to a {geom.geom_type}, not an area; make the query more specific")
        boundary_f.write_text(json.dumps(geom.__geo_interface__))

    # 2. Cut the city out of the regional extract, then split into network and POIs
    pbf = Path(pbf) if pbf else _pick_extract(geom.bounds)
    city_pbf = out / "city.osm.pbf"
    _osmium("extract", "-p", boundary_f, "-s", "smart", pbf, "-o", city_pbf, "--overwrite")

    _osmium("tags-filter", city_pbf, "w/highway", "-o", out / "highways.osm.pbf", "--overwrite")
    _osmium("cat", out / "highways.osm.pbf", "-o", out / "highways.osm", "--overwrite")
    _osmium("tags-filter", city_pbf, "nwr/tourism", "nwr/historic", "nwr/leisure=park",
            "-o", out / "pois.osm.pbf", "--overwrite")
    _osmium("cat", out / "pois.osm.pbf", "-o", out / "pois.osm", "--overwrite")

    # 3. Walking graph: load raw, apply the walk filter, then simplify
    G = ox.graph.graph_from_xml(str(out / "highways.osm"),
                                bidirectional=True, simplify=False, retain_all=True)
    G.remove_edges_from([(u, v, k) for u, v, k, d in G.edges(keys=True, data=True)
                         if not _walkable(d)])
    G.remove_nodes_from(list(nx.isolates(G)))
    G = ox.truncate.largest_component(G)
    G = ox.simplification.simplify_graph(G)
    ox.save_graphml(G, graph_f)

    # 4. POIs
    pois = ox.features.features_from_xml(str(out / "pois.osm"), tags=POI_TAGS)
    pois = pois.drop(columns=[c for c in ("nodes", "members") if c in pois.columns])
    pois = pois.reset_index()
    pois.to_parquet(pois_f)

    return G, pois

