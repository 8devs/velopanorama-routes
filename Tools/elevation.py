"""Feine Höhen aus offenen Landesdaten, für Strecken mit `landscape` gleich `ign`, `swiss`, `tinitaly`, `spain` oder `canarias`.

ign       RGE ALTI, 1 m, IGN Frankreich (Géoplateforme, WMS), Licence Ouverte 2.0
swiss     swissALTI3D, 2 m, Bundesamt für Landestopografie swisstopo (STAC), freie Nutzung mit Quellenangabe
tinitaly  TINITALY 1.1, 10 m, INGV (WCS), CC BY 4.0
spain     MDT05, 5 m, Instituto Geográfico Nacional Spanien (WCS), CC BY 4.0 scne.es; `canarias` dasselbe für die Kanaren
`base` (Terrain Tiles) füllt, was außerhalb des Landes liegt; an der Grenze wird weich übergeblendet.
"""
import concurrent.futures as cf, io, json, re
import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

EPSG = {"ign": 3857, "swiss": 2056, "tinitaly": 32632, "spain": 25830, "canarias": 4083}
CELL = {"ign": 8.0, "swiss": 2.0, "tinitaly": 10.0, "spain": 5.0, "canarias": 5.0}  # Bildpunkt in Einheiten der Projektion; bei `ign` (Web-Mercator) sind das in den Alpen knapp 6 m am Boden
STAC = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissalti3d/items"

class Source:
    """Höhen rund um eine Strecke. `x0`, `z0`, `x1`, `z1`: Ausschnitt in Metern der Strecke, `base(X, Z)`: Ersatzhöhen."""
    def __init__(s, kind, fetch, pr, x0, z0, x1, z1, base, sea=False):
        s.kind, s.pr, s.base, s.cell = kind, pr, base, CELL[kind]; s.tf = Transformer.from_crs(4326, EPSG[kind], always_xy=True)
        ex, ez = np.meshgrid(np.linspace(x0, x1, 9), np.linspace(z0, z1, 9)); e, n = s.project(ex, ez); pad = 12 * s.cell
        s.e0, s.n1, M = getattr(s, "_" + kind)(fetch, e.min() - pad, n.min() - pad, e.max() + pad, n.max() + pad)
        s.holes = ~np.isfinite(M) | (M < -400); s.M = np.where(s.holes, 0, M).astype(np.float32); s.share = 1 - s.holes.mean()
        # Randstreifen von 200 m, in dem die Landesdaten in die Ersatzhöhen übergehen
        s.trust = np.clip(distance_transform_edt(~s.holes) * s.cell / 200, 0, 1).astype(np.float32) if s.holes.any() and not sea else None  # an der Küste sind die Lücken Meer, kein Übergang
    def project(s, x, z): return s.tf.transform(*s.pr.inv(x, z))
    def _look(s, x, z, blur=0.0):
        e, n = s.project(x, z); q = [(s.n1 - n) / s.cell - .5, (e - s.e0) / s.cell - .5]; M = s.M
        if blur > .3:
            w = gaussian_filter((~s.holes).astype(np.float32), blur); M = np.where(w > 1e-3, gaussian_filter(M, blur) / np.maximum(w, 1e-3), 0)
        h = map_coordinates(M, q, order=1, mode="nearest").astype(np.float32); return h, 1.0 if s.trust is None else map_coordinates(s.trust, q, order=1, mode="nearest")
    def grid(s, size, n):
        """Raster der Strecke, gemittelt über die Zelle, damit Kanten Form behalten, aber einzelne Messpunkte nicht zacken."""
        c = (np.arange(n) + .5) * size / n - size / 2; X, Z = np.meshgrid(c, c); ground = np.hypot(*np.subtract(s.project(100.0, 0.0), s.project(0.0, 0.0))) / 100  # Einheiten je Meter
        h, t = s._look(X, Z, blur=.42 * size / n * ground / s.cell); return h if s.trust is None else (h * t + s.base(X, Z) * (1 - t)).astype(np.float32)
    def sea(s, size, n):
        """Meerzellen des Rasters: Lücken in den Landesdaten"""
        c = (np.arange(n) + .5) * size / n - size / 2; e, m = s.project(*np.meshgrid(c, c)); return map_coordinates(s.holes.astype(np.float32), [(s.n1 - m) / s.cell - .5, (e - s.e0) / s.cell - .5], order=1, mode="nearest") > .5
    def at(s, P):
        h, t = s._look(P[:, 0], P[:, 1]); return h if s.trust is None else h * t + s.base(P[:, 0], P[:, 1]) * (1 - t)

    def _tiles(s, fetch, e0, n0, e1, n1, span, one, workers=4):
        """Mosaik aus Kacheln der Kantenlänge `span`; `one(e, n)` liefert die Kachel mit der unteren linken Ecke."""
        a0, a1, b0, b1 = int(e0 // span), int(e1 // span), int(n0 // span), int(n1 // span); k = int(round(span / s.cell)); M = np.full(((b1 - b0 + 1) * k, (a1 - a0 + 1) * k), np.nan, np.float32)
        def put(t):
            a = one(t[0] * span, t[1] * span)
            if a is not None: M[(b1 - t[1]) * k:(b1 - t[1] + 1) * k, (t[0] - a0) * k:(t[0] - a0 + 1) * k] = a
        with cf.ThreadPoolExecutor(workers) as ex: list(ex.map(put, [(a, b) for a in range(a0, a1 + 1) for b in range(b0, b1 + 1)]))
        return a0 * span, (b1 + 1) * span, M
    def _ign(s, fetch, *box):
        span = 1024 * s.cell  # kleine Kacheln, viele zugleich: Der Dienst rechnet große Bilder langsam
        def one(e, n):
            u = f"https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES&STYLES=&FORMAT=image/x-bil;bits=32&CRS=EPSG:3857&BBOX={e:.0f},{n:.0f},{e + span:.0f},{n + span:.0f}&WIDTH=1024&HEIGHT=1024"
            return np.frombuffer(fetch(u), "<f4").reshape(1024, 1024)
        return s._tiles(fetch, *box, span, one, 6)
    def _tinitaly(s, fetch, *box):
        span = 10000
        def one(e, n):
            u = f"https://tinitaly.pi.ingv.it/TINItaly_1_1/wcs?SERVICE=WCS&VERSION=1.0.0&REQUEST=GetCoverage&COVERAGE=TINItaly_1_1:tinitaly_dem&CRS=EPSG:32632&RESPONSE_CRS=EPSG:32632&BBOX={e},{n},{e + span},{n + span}&WIDTH=1000&HEIGHT=1000&FORMAT=GeoTIFF"
            b = fetch(u)
            if b"No raster data found" in b[:600]: return None  # ganz im Ausland, etwa nördlich des Brenners
            a = np.asarray(Image.open(io.BytesIO(b)), np.float32); return np.where(a <= 0, np.nan, a)
        return s._tiles(fetch, *box, span, one, 2)
    def _spain(s, fetch, *box):
        span, zone = 2000, EPSG[s.kind]
        def one(e, n):
            u = f"https://servicios.idee.es/wcs-inspire/mdt?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=Elevacion{zone}_5&SUBSET=x({e:.0f},{e + span:.0f})&SUBSET=y({n:.0f},{n + span:.0f})&FORMAT=image/tiff"
            a = np.asarray(Image.open(io.BytesIO(fetch(u))), np.float32); assert a.shape == (400, 400), (u, a.shape); return np.where(a <= 0, np.nan, a)  # Null ist Meer
        return s._tiles(fetch, *box, span, one, 4)
    _canarias = _spain
    def _swiss(s, fetch, *box):
        back = Transformer.from_crs(2056, 4326, always_xy=True); lo, la = back.transform([box[0], box[2], box[0], box[2]], [box[1], box[1], box[3], box[3]])
        url, newest = f"{STAC}?bbox={min(lo):.4f},{min(la):.4f},{max(lo):.4f},{max(la):.4f}&limit=100", {}
        while url:
            r = json.loads(fetch(url)); url = next((l["href"] for l in r.get("links", []) if l["rel"] == "next"), None)
            for f in r["features"]:
                year, e, n = map(int, re.match(r"swissalti3d_(\d+)_(\d+)-(\d+)", f["id"]).groups()); href = next((a["href"] for k, a in f["assets"].items() if "_2_2056" in k and k.endswith(".tif")), None)
                if href and year > newest.get((e, n), (0,))[0]: newest[(e, n)] = (year, href)
        def one(e, n):
            t = newest.get((e // 1000, n // 1000)); return None if t is None else np.asarray(Image.open(io.BytesIO(fetch(t[1]))), np.float32)
        return s._tiles(fetch, *box, 1000, one, 8)
