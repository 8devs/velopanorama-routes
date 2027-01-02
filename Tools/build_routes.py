#!/usr/bin/env python3
"""Erzeugt die Streckenpakete der App aus offenen Geodaten.

Quellen: OpenStreetMap (Straßenverlauf, Landnutzung, Gebäude, Orte; ODbL),
Terrain Tiles auf AWS Open Data (Höhen, Terrarium-Kodierung).
Aufruf: <venv>/bin/python Tools/build_routes.py [--gelaende|--schilder] [route-id ...] (virtuelle Umgebung außerhalb des Repositorys, siehe README)
`--gelaende` erneuert nur Gelände, Gewässer und Bewuchs von Strecken mit dem Schlüssel `landscape`; Straße, Häuser und Orte bleiben, wie sie sind.
`--schilder` erneuert nur die Ortsschilder (`signs`).
"""
import os, concurrent.futures as cf, hashlib, io, json, math, struct, sys, threading, time, urllib.parse, urllib.request, zlib
from pathlib import Path
import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates, label
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union
import landscape

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "Tools/.cache"; OUT = ROOT / "App/Resources/Routes"; TOURS = ROOT / "App/Resources/Tours"
UA = {"User-Agent": "terrain-route-builder/1.0"}
GATES = {"openstreetmap.de": threading.Semaphore(1), "overpass": threading.Semaphore(1)}
# Öffentliche Overpass-Instanz mit eigenem Kontingent, per Umgebungsvariable wechselbar. Immer nur eine Anfrage zur Zeit.
OVERPASS = os.environ.get("OVERPASS_URL", "https://overpass-api.de/api/interpreter")
NEAR, FAR = 2048, 1024
STEP = 5.0

def fetch(url, data=None, tries=6):
    # Overpass-Antworten sind unabhängig von der gewählten Instanz
    hosts = [url] + (["https://overpass-api.de/api/interpreter", "https://maps.mail.ru/osm/tools/overpass/api/interpreter"] if data else [])
    keys = [CACHE / hashlib.sha1((u + (data or "")).encode()).hexdigest() for u in hosts]; f = keys[0]
    for k in keys:
        if k.exists(): return k.read_bytes()
    err = None; gate = next((g for k, g in GATES.items() if k in url), None)
    for i in range(tries):
        try:
            if gate: gate.acquire()
            req = urllib.request.Request(url, headers=UA, data=urllib.parse.urlencode({"data": data}).encode() if data else None)
            try: b = urllib.request.urlopen(req, timeout=120).read()
            finally:
                if gate: time.sleep(10 if "overpass" in url else 1.5); gate.release()
            if data and b'"remark"' in b[-600:] and b"error" in b[-600:]: raise RuntimeError("overpass remark")
            CACHE.mkdir(parents=True, exist_ok=True); f.write_bytes(b); return b
        except Exception as e:
            err = e; time.sleep(45 * (i + 1) if "overpass" in url else 6 * (i + 1))
    raise RuntimeError(f"{url[:90]}: {err}")

class Proj:
    """Lokales Meter-Raster: x nach Osten, z nach Süden."""
    def __init__(s, lon, lat): s.lon, s.lat, s.k = lon, lat, math.cos(math.radians(lat)) * 111320
    def fwd(s, lon, lat): return ((np.asarray(lon) - s.lon) * s.k, -(np.asarray(lat) - s.lat) * 110574)
    def inv(s, x, z): return (np.asarray(x) / s.k + s.lon, -np.asarray(z) / 110574 + s.lat)

def height_grid(proj, x0, z0, size, n, zoom):
    c = (np.arange(n) + .5) * size / n
    X, Z = np.meshgrid(x0 + c, z0 + c); lon, lat = proj.inv(X, Z)
    N = 2 ** zoom
    px = (lon + 180) / 360 * N * 256
    r = np.radians(lat); py = (1 - np.log(np.tan(r) + 1 / np.cos(r)) / np.pi) / 2 * N * 256
    tx0, tx1 = int(px.min() // 256), int(px.max() // 256); ty0, ty1 = int(py.min() // 256), int(py.max() // 256)
    M = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256), np.float32)
    def one(t):
        a = np.asarray(Image.open(io.BytesIO(fetch(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{zoom}/{t[0]}/{t[1]}.png"))).convert("RGB"), np.float32)
        M[(t[1] - ty0) * 256:(t[1] - ty0 + 1) * 256, (t[0] - tx0) * 256:(t[0] - tx0 + 1) * 256] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    with cf.ThreadPoolExecutor(12) as ex: list(ex.map(one, [(x, y) for x in range(tx0, tx1 + 1) for y in range(ty0, ty1 + 1)]))
    return map_coordinates(M, [py - ty0 * 256 - .5, px - tx0 * 256 - .5], order=1, mode="nearest").astype(np.float32)

def gentle_shore(G, size, slope):
    """Das grobe Meerrelief schneidet die Küste als Stufe ab: Land steigt vom Wasser höchstens mit `slope` an."""
    wet = G <= 8          # Meer samt der flachen Uferzone
    if not wet.any(): return G
    d = distance_transform_edt(~wet) * (size / len(G))
    return np.where(wet, G, np.minimum(G, 8 + slope * d)).astype(G.dtype)

def fine_source(R, pr, size):
    """Feine Höhen des Landes, wenn `landscape` eine Quelle aus elevation.py nennt"""
    if R.get("landscape") not in ("ign", "swiss", "tinitaly", "spain", "canarias"): return None
    import elevation
    n = NEAR; half = size / 2; rough = height_grid(pr, -half, -half, size, n, 13)
    def base(x, z): return map_coordinates(rough, [(np.asarray(z) + half) / (size / n) - .5, (np.asarray(x) + half) / (size / n) - .5], order=1, mode="nearest")
    return elevation.Source(R["landscape"], fetch, pr, -half, -half, half, half, base, R.get("sea", False))

def overpass(bbox, body):
    q = f"[out:json][timeout:110][bbox:{bbox}];({body});out geom;"
    return json.loads(fetch(OVERPASS, q))["elements"]

CLS = {}
for k, c in {"natural=wood":1,"landuse=forest":1,"natural=scrub":7,"natural=heath":7,"natural=water":2,"landuse=residential":3,"landuse=commercial":3,"landuse=retail":3,"landuse=industrial":3,"tourism=camp_site":3,"landuse=farmland":4,"landuse=orchard":4,"landuse=vineyard":4,"landuse=olive_orchard":4,"natural=bare_rock":5,"natural=scree":5,"natural=lava":5,"natural=cliff":5,"natural=beach":6,"natural=sand":6,"landuse=meadow":8,"landuse=grass":8,"leisure=park":8,"leisure=golf_course":8,"natural=grassland":8,"leisure=garden":8,"natural=glacier":9}.items(): CLS[tuple(k.split("="))] = c

def polys(e, proj):
    def pts(g): x, z = proj.fwd([p["lon"] for p in g], [p["lat"] for p in g]); return list(zip(x.tolist(), z.tolist()))
    if e["type"] == "way":
        g = e.get("geometry", [])
        return [(pts(g), [])] if len(g) > 3 and g[0] == g[-1] else []
    outer = [LineString(pts(m["geometry"])) for m in e.get("members", []) if m.get("role") != "inner" and len(m.get("geometry", [])) > 1]
    inner = [LineString(pts(m["geometry"])) for m in e.get("members", []) if m.get("role") == "inner" and len(m.get("geometry", [])) > 1]
    hol = [list(p.exterior.coords) for p in polygonize(unary_union(inner))] if inner else []
    return [(list(p.exterior.coords), hol) for p in polygonize(unary_union(outer))] if outer else []

def landuse(land, pr, size):
    """Klassenraster aus OSM-Flächen, große zuerst, damit kleine darüberliegen."""
    cell = size / NEAR; img = Image.new("L", (NEAR, NEAR), 0); dr = ImageDraw.Draw(img); items = []
    for e in land:
        t = e.get("tags", {}); c = next((CLS[(k, v)] for k, v in t.items() if (k, v) in CLS), None)
        if c is None: continue
        for o, h in polys(e, pr): items.append((abs(Polygon(o).area), c, o, h))
    px = lambda o: [((a + size / 2) / cell, (b + size / 2) / cell) for a, b in o]
    for A, c, o, h in sorted(items, key=lambda i: -i[0]):
        if h:
            m = Image.new("1", (NEAR, NEAR), 0); d2 = ImageDraw.Draw(m); d2.polygon(px(o), fill=1)
            for q in h: d2.polygon(px(q), fill=0)
            img.paste(c, mask=m)
        elif len(o) > 2: dr.polygon(px(o), fill=c)
    return np.array(img)

LAND = 'nwr[natural~"^(wood|scrub|heath|water|bare_rock|scree|lava|beach|sand|grassland)$"];nwr[landuse~"^(residential|commercial|retail|industrial|forest|farmland|orchard|vineyard|meadow|grass)$"];nwr[leisure~"^(park|golf_course)$"];'.replace("nwr", "way") + 'relation[natural~"^(wood|scrub|water|bare_rock)$"];relation[landuse=forest];'

# Hochgebirge: Geröll, Fels, Wald und Gletscher bis zum Rand des Nahbereichs, sonst nur nahe der Straße
LAND_WIDE = LAND.replace("beach|sand|grassland", "beach|sand|grassland|glacier").replace("scrub|water|bare_rock)", "scrub|water|bare_rock|scree|glacier|heath|grassland)")
def land_of(R, pr, P, size):
    if R.get("landscape") in ("ign", "swiss", "tinitaly", "spain", "canarias") and not R.get("land_near"): return overpass(around(pr, np.array([[-size / 2, -size / 2], [size / 2, size / 2]]), 0), LAND_WIDE)
    return overpass(around(pr, P, 1300), LAND)

def around(pr, P, pad):
    """Ausschnitt um die Strecke für Overpass"""
    lo, la = pr.inv([P[:, 0].min() - pad, P[:, 0].max() + pad], [P[:, 1].max() + pad, P[:, 1].min() - pad]); return f"{la[0]:.5f},{lo[0]:.5f},{la[1]:.5f},{lo[1]:.5f}"

def folder(R): return TOURS if R.get("tour") else OUT

def write_terrain(R, H, F, C):
    parts = [pack(np.clip(np.round((H + 500) * 10), 0, 65535)), pack(np.clip(np.round((F + 500) * 10), 0, 65535)), pack(C.astype(np.uint16))]
    (folder(R) / f"{R['id']}.terrain").write_bytes(b"VPT1" + struct.pack("<3I", *map(len, parts)) + b"".join(parts)); return sum(map(len, parts))

def pack(a):  # zeilenweise Differenzen, dann Deflate: verlustfrei und klein
    a = a.astype(np.uint16); d = a.copy(); d[:, 1:] = a[:, 1:] - a[:, :-1]
    b = d.astype("<u2").view(np.uint8).reshape(-1, 2)
    raw = b[:, 0].tobytes() + b[:, 1].tobytes()
    c = zlib.compressobj(9, zlib.DEFLATED, -15); return c.compress(raw) + c.flush()

def resample(P, step, loop=False):
    """Gleichmäßige Stützpunkte. Beim Rundkurs ein offener Ring: der Schritt vom letzten zum ersten Punkt ist gleich lang wie alle anderen."""
    if loop: P = np.r_[P, P[:1]]
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; n = max(2, int(round(s[-1] / step)))
    t = np.linspace(0, s[-1], n + 1)
    if loop: t = t[:-1]
    return np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]

def widen(P, limit):
    """Spitzen Kehren einen befahrbaren Radius geben: Wo sich die Richtung auf 10 m um mehr als `limit` (Bogenmaß) dreht, rückt der Scheitel nach außen."""
    P = resample(P, 1.0, False)
    for _ in range(60):
        d = np.diff(P, axis=0); h = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); turn = np.zeros(len(P)); turn[5:-6] = h[10:] - h[:-10]; bad = np.flatnonzero(abs(turn) > limit)
        if not len(bad): return P
        for run in np.split(bad, np.flatnonzero(np.diff(bad) > 8) + 1):
            a = run[np.argmax(abs(turn[run]))]
            if a < 20 or a > len(P) - 21: continue
            u = P[a] - (P[a - 14] + P[a + 14]) / 2; u /= np.linalg.norm(u) + 1e-9; v = np.array([-u[1], u[0]]); i = np.arange(max(a - 30, 0), min(a + 31, len(P)))
            P[i] += .5 * (np.exp(-.5 * ((i - a) / 11.0) ** 2) * np.tanh((P[i] - P[a]) @ v / 2.0))[:, None] * v
        P = resample(np.c_[gaussian_filter1d(P[:, 0], 1.0, mode="nearest"), gaussian_filter1d(P[:, 1], 1.0, mode="nearest")], 1.0, False)
    raise RuntimeError("Kehren lassen sich nicht auf den Radius weiten")

def infill(R, pr, P, B):
    """[eigen] Dichte alte Ortsdurchfahrt: Häuserzeilen in den Lücken der Kartendaten, `infill` = [[von m, bis m], …]."""
    def box(b):
        c, s, w, d = math.cos(b[4]), math.sin(b[4]), b[2] / 2, b[3] / 2
        return Polygon([(b[0] + c * u - s * v, b[1] + s * u + c * v) for u, v in ((-w, -d), (w, -d), (w, d), (-w, d))])
    rng, road, out = np.random.default_rng(3), LineString(P), []
    taken = [box(b).buffer(.3) for b in B] + [Point(*pr.fwd(e["lon"], e["lat"])).buffer(max(e["size"]) / 2 + 6) for e in R.get("sights", [])]
    for a, e in R.get("infill", []):
        for side, row in ((-1, 0), (1, 0), (-1, 1), (1, 1)):
            s = a + rng.uniform(0, 4)
            while s < e:
                w, d, h = rng.uniform(7, 12), rng.uniform(7, 9), rng.uniform(4.6, 6.4)
                p, q = np.array(road.interpolate(s).coords[0]), np.array(road.interpolate(s + 2).coords[0]); t = (q - p) / np.hypot(*(q - p)); off = 6.0 + d / 2 + row * (d + rng.uniform(3, 7))
                c = p + np.array([-t[1], t[0]]) * side * off
                b = [round(float(c[0]), 1), round(float(c[1]), 1), round(w, 1), round(d, 1), round(math.atan2(t[1], t[0]), 3), round(h, 1)]; f = box(b)
                if f.distance(road) > 5.4 and not any(f.intersects(o) for o in taken) and (row == 0 or rng.random() < .7): out.append(b); taken.append(f.buffer(.2))
                s += w + rng.uniform(.3, 1.6)
    return out

def build(R):
    loop = bool(R.get("loop")); edge = "wrap" if loop else "nearest"  # Rundkurs: Glättung läuft über die Naht
    if "line" in R: ll = R["line"]  # Stück einer Tour, siehe tours()
    else:
        via = ";".join(f"{a},{b}" for a, b in R["via"] + R["via"][:1] * loop)
        bike = R.get("profile") == "bike"  # Radprofil mit Schritten, um Schieben (Einbahn, Fußweg) zu erkennen
        r = json.loads(fetch(f"https://routing.openstreetmap.de/routed-{R.get('profile', 'car')}/route/v1/driving/{via}?overview=full&geometries=geojson&continue_straight=true" + "&steps=true" * bike))["routes"][0]
        push = [s.get("name") or "?" for l in r["legs"] for s in l["steps"] if s["mode"] != "cycling" and s["distance"] > 0] if bike else []
        if push: raise RuntimeError(f"Rad müsste geschoben werden: {', '.join(push)}")
        ll = np.array(r["geometry"]["coordinates"])
    mid = (ll.min(0) + ll.max(0)) / 2; pr = Proj(*mid)
    x, z = pr.fwd(ll[:, 0], ll[:, 1]); P = np.c_[x, z]
    P = P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > .05]]
    if loop:
        if np.hypot(*(P[-1] - P[0])) > 1: raise RuntimeError(f"Rundkurs nicht geschlossen: {np.hypot(*(P[-1] - P[0])):.0f} m")
        P = P[:-1] if np.hypot(*(P[-1] - P[0])) < .05 else P
    soft = lambda q: np.c_[gaussian_filter1d(q[:, 0], 4.5, mode=edge), gaussian_filter1d(q[:, 1], 4.5, mode=edge)]
    P = resample(P, 1.0, loop); G = soft(P); P = 2 * G - soft(G) if R.get("tight") else G  # `tight`: enge Kehren behalten ihren Radius, die einfache Glättung zieht sie zusammen
    if R.get("widen"): P = widen(P, R["widen"])
    P = resample(P, STEP, loop)
    ext = max(np.ptp(P[:, 0]), np.ptp(P[:, 1])); size = float(max(R.get("near_min", 9000), ext + 7000)); far = float(max(R.get("far_min", 60000), size * 2.4))
    src = fine_source(R, pr, size); H = src.grid(size, NEAR) if src else height_grid(pr, -size / 2, -size / 2, size, NEAR, 13); F = height_grid(pr, -far / 2, -far / 2, far, FAR, 10)
    if "shore" in R: H = gentle_shore(H, size, R["shore"]); F = gentle_shore(F, far, R["shore"])
    cell = size / NEAR
    land = land_of(R, pr, P, size)
    ln = pr.inv(P[::20, 0], P[::20, 1]); poly = ",".join(f"{b:.5f},{a:.5f}" for a, b in zip(*ln))
    near = overpass(around(pr, P, 1300), f'way(around:140,{poly})[building];way(around:12,{poly})[highway][tunnel~"yes|building_passage|avalanche_protector"];way(around:12,{poly})[highway][bridge=yes];node(around:700,{poly})[place~"^(town|village|hamlet|suburb|locality|neighbourhood)$"][name];node(around:500,{poly})[tourism=viewpoint][name];node(around:500,{poly})[natural=beach][name];')
    if R.get("landmarks"):  # Wasserfälle, Gipfel und Felswände, die man von der Straße aus sieht, auch weiter weg
        rad = R["landmarks"]
        near += overpass(around(pr, P, rad), f'node(around:{rad},{poly})[waterway=waterfall][name];node(around:{rad},{poly})[natural~"^(peak|cliff|rock)$"][name];node(around:{rad},{poly})[tourism=viewpoint][name];')
    for e in R.get("sights", []):  # Dome und große Kirchen stehen mitten in der Stadt, auch weiter weg von der Straße als deren Häuser
        if e["kind"] in ("wormsdom", "mainzdom", "gothic", "liebfrauen"):
            x, z = pr.fwd(e["lon"], e["lat"]); seen_ways = {(q["type"], q["id"]) for q in near}
            near += [q for q in overpass(around(pr, np.array([[x, z]]), 340), f'way(around:320,{e["lat"]},{e["lon"]})[building];') if (q["type"], q["id"]) not in seen_ways]
    L = landuse(land, pr, size)
    # Meer: zusammenhängende Flächen auf Meereshöhe. Seen: große ebene Flächen im Höhenmodell.
    gy, gx = np.gradient(gaussian_filter(H, 1)); flat = (np.hypot(gx, gy) / cell < .004)
    lake = R.get("lake_level")  # Pegel eines Bergsees, der die Wasserfläche der Strecke bildet
    lab, n = label(flat); cnt = np.bincount(lab.ravel()); water = np.zeros((NEAR, NEAR), bool); level = 0.0
    for i in np.argsort(-cnt):
        if i == 0 or cnt[i] * cell * cell < 1.5e6: continue
        m = lab == i; hh = float(np.median(H[m]))
        if lake is not None:
            if abs(hh - lake) < 4: water |= m
        elif (R["theme"] != "garda" and hh < .6) or (R["theme"] == "garda" and 60 < hh < 69): water |= m; level = 65.0 if hh > 50 else 0.0
    if lake is not None:  # Bergsee: nur der See selbst wird Wasser; tiefere Täler hebt H2 unten auf den Pegel
        level = float(lake); water |= (L == 2) & (abs(H - lake) < 3)
    elif R["theme"] != "garda": water |= H <= .4
    else: level = 65.0; water |= H <= 65.6
    # Pfützen aus Messfehlern entfernen; Straße und Häuser stehen immer an Land
    lw, _ = label(water); aw = np.bincount(lw.ravel()) * cell * cell; aw[0] = 0; water = np.isin(lw, np.flatnonzero(aw > 30000))
    ry = np.clip(((P[:, 1] + size / 2) / cell).astype(int), 0, NEAR - 1); rx = np.clip(((P[:, 0] + size / 2) / cell).astype(int), 0, NEAR - 1)
    # Straße
    def samp(G, sz, n, q): return map_coordinates(G, [(q[:, 1] + sz / 2) / (sz / n) - .5, (q[:, 0] + sz / 2) / (sz / n) - .5], order=1, mode="nearest")
    e0 = src.at(P) if src else samp(H, size, NEAR, P); free = np.ones(len(P), bool); tun = np.zeros(len(P), bool); bri = np.zeros(len(P), bool)
    for e in near:
        t = e.get("tags", {})
        if e["type"] == "way" and "highway" in t and len(e.get("geometry", [])) > 1:
            a, b = pr.fwd([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]]); q = LineString(np.c_[a, b])
            if q.length < 15: continue
            d = np.array([q.distance(Point(p)) for p in P]) < 7
            if "tunnel" in t: tun |= d
            else: bri |= d
    free &= ~(tun | bri); s = np.arange(len(P)) * STEP
    if free.sum() > 10: e0 = np.interp(s, s[free], e0[free], period=len(P) * STEP if loop else None)
    e0 = np.maximum(e0, level + 2.2)
    el = gaussian_filter1d(e0, R.get("smooth", 70) / STEP, mode=edge)
    dif = (lambda a: np.diff(np.r_[a, a[:1]])) if loop else np.diff  # beim Rundkurs zählt der Schritt über die Naht mit
    gmax = R.get("max_grade", 11) / 100  # An Felswänden misst das 30-m-Höhenmodell neben der Straße; Höchstwert je Strecke
    goal = el.copy()
    for turn in range(400):
        # Das Kappen steiler Stellen verschiebt alles dahinter. Mit feinen Höhen holt ein weiter Ausgleich die Straße immer wieder auf das Gelände zurück.
        if src and turn < 300: el = el + gaussian_filter1d(goal - el, 200 / STEP, mode=edge)
        g = dif(el) / STEP
        if abs(g).max() <= gmax: break
        g = gaussian_filter1d(np.clip(g, -gmax * .97, gmax * .97), 3, mode=edge)
        if loop: g = g - g.mean(); k = np.r_[0, np.cumsum(g[:-1]) * STEP]  # Summe null: die Runde endet auf der Starthöhe
        else: k = np.r_[0, np.cumsum(g) * STEP]
        el = k + (el - k).mean()
    # Kreuzt sich die Strecke auf einer Ebene selbst, müssen beide Durchfahrten gleich hoch liegen (Kehren und Brücken nicht)
    pairs = np.array([(i, j) for i, j in cKDTree(P).query_pairs(14) if min(abs(i - j), len(P) - abs(i - j) if loop else abs(i - j)) * STEP > 120 and abs(el[i] - el[j]) < 1.6], int).reshape(-1, 2)
    for _ in range(80 if len(pairs) else 0):
        d = np.zeros(len(el)); c = np.zeros(len(el)); g = (el[pairs[:, 1]] - el[pairs[:, 0]]) / 2
        np.add.at(d, pairs[:, 0], g); np.add.at(d, pairs[:, 1], -g); np.add.at(c, pairs[:, 0], 1); np.add.at(c, pairs[:, 1], 1)
        el = el + gaussian_filter1d(d / np.maximum(c, 1), 40 / STEP, mode=edge)
    el = np.maximum(el, level + 1.8)
    cc = (np.arange(NEAR) + .5) * cell - size / 2; dry = np.zeros((NEAR, NEAR), bool)
    def disc(x, z, rad):
        a0, a1 = np.searchsorted(cc, (x - rad, x + rad)); b0, b1 = np.searchsorted(cc, (z - rad, z + rad))
        dry[b0:b1, a0:a1] |= (cc[a0:a1][None] - x) ** 2 + (cc[b0:b1][:, None] - z) ** 2 < rad * rad
    for q in P[::2]: disc(q[0], q[1], 14)
    for e in near:
        if "building" in e.get("tags", {}) and len(e.get("geometry", [])) > 3:
            a, b = pr.fwd([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]]); disc(a.mean(), b.mean(), float(np.hypot(np.ptp(a), np.ptp(b))) / 2 + 14)
    water &= ~dry; H = np.where(dry, np.maximum(H, level + 1.6), H)
    # Gelände an die geglättete Straße anpassen, damit sie am Hang liegt statt in einem Graben
    band = 260.0; ox = np.flatnonzero((cc > P[:, 0].min() - band) & (cc < P[:, 0].max() + band)); oz = np.flatnonzero((cc > P[:, 1].min() - band) & (cc < P[:, 1].max() + band))
    GX, GZ = np.meshgrid(cc[ox], cc[oz]); use = ~tun; tree = cKDTree(P[use]); dq, iq = tree.query(np.c_[GX.ravel(), GZ.ravel()], k=16, distance_upper_bound=band)
    delta = np.r_[(gaussian_filter1d(el, 2, mode="wrap" if loop else "reflect") - samp(gaussian_filter(H, .8), size, NEAR, P))[use], 0.0]; wq = np.where(np.isfinite(dq), 1 / (dq ** 2 + 60), 0)
    shift = (wq * delta[iq]).sum(1) / np.maximum(wq.sum(1), 1e-9); t = np.clip((band - dq[:, 0]) / (band - 30), 0, 1); t = np.where(np.isfinite(dq[:, 0]), t * t * (3 - 2 * t), 0)
    sub = np.ix_(oz, ox); H = H.copy(); H[sub] = np.where(water[sub], H[sub], np.maximum(H[sub] + (shift * t).reshape(GX.shape), level + .8))
    out = L.copy(); out[water] = 2; sea = water
    H2 = np.maximum(H, level + .5); H2[sea] = np.minimum(H[sea], level - 3)
    # Fernbereich: Wasserflächen absenken, trockene Senken über den Pegel heben
    if R["theme"] == "garda" or lake is not None:
        flo, fhi = (62, 68) if lake is None else (lake - 3, lake + 3)
        fc = far / FAR; g1, g2 = np.gradient(F); lb, _ = label((np.hypot(g1, g2) / fc < .006) & (F > flo) & (F < fhi)); ct = np.bincount(lb.ravel()); ct[0] = 0
        fw = np.isin(lb, np.flatnonzero(ct * fc * fc > 2e6))
    else: fw = F <= .6
    F = np.where(fw, np.minimum(F, level - 6), np.maximum(F, level + 1.5))
    # Gebäude als ausgerichtete Quader
    line = LineString(np.r_[P, P[:1]] if loop else P); B = []
    for e in near:
        if "building" in e.get("tags", {}) and len(e.get("geometry", [])) > 3:
            a, b = pr.fwd([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]]); pg = Polygon(np.c_[a, b])
            if not pg.is_valid or pg.area < 18: continue
            rr = list(pg.minimum_rotated_rectangle.exterior.coords); w = math.dist(rr[0], rr[1]); d = math.dist(rr[1], rr[2])
            cx, cz = pg.minimum_rotated_rectangle.centroid.coords[0]; ds = pg.minimum_rotated_rectangle.distance(line)
            if ds < 4.2 or max(w, d) > 90: continue
            t = e["tags"]
            try: lv = float(t.get("building:levels", 0))
            except ValueError: lv = 0
            hgt = lv * 3 if lv else (3.2 if pg.area < 40 else 6.2 if pg.area < 160 else 8.6 if pg.area < 600 else 10)
            B.append([round(cx, 1), round(cz, 1), round(w, 1), round(d, 1), round(math.atan2(rr[1][1] - rr[0][1], rr[1][0] - rr[0][0]), 3), round(min(hgt, 45), 1)])
    B += infill(R, pr, P, B)
    pois, seen = [], set()
    for e in near:
        if e["type"] == "node" and e["id"] not in seen and e["tags"].get("name") not in R.get("drop", []):  # Orte aus der zweiten Abfrage nicht doppelt
            seen.add(e["id"]); a, b = pr.fwd(e["lon"], e["lat"]); dd = np.hypot(P[:, 0] - a, P[:, 1] - b); i = int(dd.argmin())
            t = e["tags"]; kind = t.get("place") or t.get("tourism") or ("waterfall" if t.get("waterway") == "waterfall" else t.get("natural", "beach"))
            pois.append({"name": t["name"], "kind": kind, "m": int(i * STEP), "off": int(dd[i])})
    for e in R.get("places", []):  # Ortsteile, die in OpenStreetMap kein eigener Ort am Weg sind, und die Ortseinfahrt der Stadt
        a, b = pr.fwd(e["lon"], e["lat"]); dd = np.hypot(P[:, 0] - a, P[:, 1] - b); i = int(dd.argmin()); pois.append({"name": e["name"], "kind": "village", "m": int(i * STEP), "off": int(dd[i])})
    if names := R.get("rename"):  # Aufschrift wie auf der Ortstafel („Mainz-Laubenheim“), als Ortsteil zählt er wie ein Dorf
        for p in pois:
            if p["name"] in names and p["kind"] in ("village", "suburb"): p |= {"name": names[p["name"]], "kind": "village"}
    pois.sort(key=lambda p: p["m"])
    def rng(m):
        i = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); return [[int(a * STEP), int(b * STEP)] for a, b in zip(i[::2], i[1::2]) if b - a > 3]
    if loop: P, el = np.r_[P, P[:1]], np.r_[el, el[:1]]  # letzter Stützpunkt = erster, Länge = Umfang
    up = float(np.clip(np.diff(el), 0, None).sum())
    if R.get("tour"): R["sights"] = churches(near, pr, line, R)
    if R.get("churches"): R["sights"] = R.get("sights", []) + [c for c in churches(near, pr, line, R | {"onion": False}) if all(math.dist(pr.fwd(c["lon"], c["lat"]), pr.fwd(e["lon"], e["lat"])) > 70 for e in R.get("sights", []))]
    under = []
    if R.get("underpass"):  # Flachland: Ein kurzer „Tunnel“ ist eine Unterführung unter einer Bahn oder Straße, kein Berg
        under = [r for r in rng(tun) if r[1] - r[0] <= 80]
    meta = {k: R[k] for k in ("id", "name", "region", "theme", "text", "videos")} | {
        "length": round(len(el[1:]) * STEP), "ascent": round(up), "descent": round(up - (el[-1] - el[0])), "waterLevel": level,
        "origin": [float(pr.lon), float(pr.lat)], "nearSize": size, "farSize": far, "nearN": NEAR, "farN": FAR, "step": STEP,
        "x": [round(v, 2) for v in P[:, 0].tolist()], "z": [round(v, 2) for v in P[:, 1].tolist()], "h": [round(v, 2) for v in el.tolist()],
        "tunnels": [r for r in rng(tun) if r not in under], "bridges": rng(bri), "buildings": B, "pois": pois} | ({"underpasses": under} if under else {}) | ({"loop": True} if loop else {}) | ({"tour": R["tour"]} if R.get("tour") else {})
    if boards := signs(meta): meta["signs"] = boards
    meta |= extra_boards(R, meta)
    if R.get("arches"):  # Betonbogenbrücken: Lage auf der Straße in Streckenmetern
        P2 = np.c_[meta["x"], meta["z"]]
        def at(lon, lat): x, z = pr.fwd(lon, lat); return int(np.hypot(P2[:, 0] - x, P2[:, 1] - z).argmin()) * STEP
        meta["arches"] = [sorted([at(a[0], a[1]), at(a[2], a[3])]) + [a[4]] for a in R["arches"]]
    if R.get("rows"): meta["trees"] = tree_rows(pr, np.c_[meta["x"], meta["z"]], R["rows"])
    if R.get("crops"): meta["crops"] = crops(pr, np.c_[meta["x"], meta["z"]], R["crops"])
    if R.get("rails"): meta["rails"] = rails(pr, np.c_[meta["x"], meta["z"]], R["rails"])
    if R.get("turbines"): meta["turbines"] = turbines(pr, np.c_[meta["x"], meta["z"]], R["turbines"])
    if s := R.get("redsoil"):  # Steillagen mit rotem Boden: Achse von–nach (Länge, Breite) und Halbmesser in Metern
        (ax, az), (bx, bz) = pr.fwd(*s["from"]), pr.fwd(*s["to"]); meta["redSoil"] = [round(float(v), 1) for v in (ax, az, bx, bz, s["radius"])]
    folder(R).mkdir(parents=True, exist_ok=True)
    (folder(R) / f"{R['id']}.json").write_text(json.dumps(meta, ensure_ascii=False, separators=(",", ":")))
    total = write_terrain(R, H2, F, out)
    g = np.diff(el) / STEP * 100
    return f"{R['id']:24s} {meta['length']/1000:5.1f} km ↑{up:4.0f} m  max {g.max():4.1f}% min {g.min():5.1f}%  Tunnel {sum(b-a for a,b in meta['tunnels']):4d} m  Häuser {len(B):4d} Orte {len(pois):3d} Klassen {np.bincount(out.ravel(), minlength=10).tolist()} {total/1e6:.1f} MB  Straße auf Wasser {(out[ry, rx]==2).mean():.0%}"

def churches(near, pr, line, R):
    """Kirchen und Kapellen am Weg aus den Grundrissen in OpenStreetMap. Turm und Haube fehlen dort: Zwiebel in Oberbayern und Tirol (`onion`), sonst Spitzhelm, Höhe nach Größe der Kirche [eigen]."""
    o = []
    for e in near:
        t = e.get("tags", {})
        if e["type"] != "way" or t.get("building") not in ("church", "chapel", "cathedral") and t.get("amenity") != "place_of_worship" or len(e.get("geometry", [])) < 4: continue
        a, b = pr.fwd([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]]); pg = Polygon(np.c_[a, b])
        if not pg.is_valid or pg.area < 25: continue
        rc = pg.minimum_rotated_rectangle; q = list(rc.exterior.coords); i = 0 if math.dist(q[0], q[1]) >= math.dist(q[1], q[2]) else 1; L, W = math.dist(q[i], q[i + 1]), math.dist(q[i + 1], q[i + 2])
        if rc.distance(line) < 6 or not 6 <= L <= 60 or W < 4: continue
        u = np.subtract(q[i + 1], q[i]) / L; u = -u if u[0] < 0 else u  # Chor im Osten
        lo, la = pr.inv(*rc.centroid.coords[0]); big = pg.area > 180
        o.append({"kind": "church", "name": t.get("name", "Kirche" if L >= 13 else "Kapelle"), "lon": round(float(lo), 6), "lat": round(float(la), 6), "turn": round(math.degrees(math.atan2(u[1], u[0])), 1), "size": [round(L, 1), round(W, 1)],
                  "tower": round(min(20 + L * .55, 48)) if big else 16 if L >= 13 else 0, "top": ("onion" if big and float(la) > 46.95 and R.get("onion", True) else "spire") if L >= 13 else "none"})
    return o

def tours():
    """Mehrtages-Touren aus tours.json: ein Verlauf vom Start bis zum Ziel, geschnitten in Pakete. Jedes beginnt dort, wo das vorige aufhört."""
    o = []
    for T in json.loads((ROOT / "Tools/tours.json").read_text()):
        ll = np.array(json.loads(fetch("https://routing.openstreetmap.de/routed-car/route/v1/driving/" + ";".join(f"{a},{b}" for a, b in T["via"]) + "?overview=full&geometries=geojson&continue_straight=true"))["routes"][0]["geometry"]["coordinates"])
        pr = Proj(*ll.mean(0)); x, z = pr.fwd(ll[:, 0], ll[:, 1]); line = LineString(np.c_[x, z]); at = 0.0; s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(z)))]
        for q in T["parts"]:
            if "end" in q:
                p = Point(*map(float, pr.fwd(*q["end"]))); to = line.project(p)
                if line.distance(p) > 30 or to <= at: raise RuntimeError(f"{q['id']}: Ende liegt nicht auf dem Weg")
            else: to = line.length
            i = (s > at + .5) & (s < to - .5); a, b = line.interpolate(at), line.interpolate(to); P = np.r_[[[a.x, a.y]], np.c_[x, z][i], [[b.x, b.y]]]
            o.append({"videos": [], "smooth": 110 if q["landscape"] == "tiles" else 80, "max_grade": 11, "landmarks": 1500, "land_near": True} | q | {"tour": T["id"], "line": np.c_[pr.inv(P[:, 0], P[:, 1])]}); at = to
    return o

def tour_index():
    """tours.json für die App: Texte, Tage und Pakete, dazu Länge und Höhenmeter aus den fertigen Paketen"""
    o = []
    for T in json.loads((ROOT / "Tools/tours.json").read_text()):
        m = [json.loads(f.read_text()) for q in T["parts"] if (f := TOURS / f"{q['id']}.json").exists()]
        if len(m) < len(T["parts"]): print(f"{T['id']}: {len(T['parts']) - len(m)} Pakete fehlen noch, tours.json bleibt wie es ist"); return
        o.append({k: T[k] for k in ("id", "name", "region", "text", "days")} | {"parts": [{"id": q["id"]} for q in T["parts"]], "length": sum(x["length"] for x in m), "ascent": sum(x["ascent"] for x in m)})
    (TOURS / "tours.json").write_text(json.dumps(o, ensure_ascii=False, indent=1) + "\n")

def tree_rows(pr, P, rad):
    """Kartierte Zypressen bis `rad` Meter neben der Strecke: Einzelbäume und Nadelbaumreihen (`natural=tree_row`), darin alle 4,5 m ein Baum"""
    w = around(pr, P, rad); found = overpass(w, 'way[natural=tree_row];node[natural=tree];'); route = LineString(P); o = []
    for e in found:
        t = e.get("tags", {}); kind = " ".join(t.get(k, "") for k in ("species", "genus", "taxon", "species:it"))
        cypress = "Cupress" in kind or "Cipress" in kind or e["type"] == "way" and t.get("leaf_type") == "needleleaved"
        if not cypress: continue
        g = e.get("geometry") if e["type"] == "way" else [e]
        x, z = pr.fwd([p["lon"] for p in g], [p["lat"] for p in g])
        if len(g) > 1:
            line = LineString(np.c_[x, z]); q = [line.interpolate(s) for s in np.arange(0, line.length + .1, 4.5)]
        else: q = [Point(float(x[0]), float(z[0]))]
        o += [[round(p.x, 1), round(p.y, 1)] for p in q if route.distance(p) < rad]
    kept = []
    for p in o:  # Einzelbaum und Reihe am selben Fleck: nur einmal
        if all(math.hypot(p[0] - a, p[1] - b) > 2.5 for a, b in kept): kept.append(p)
    return kept

def thinned(P, step):
    """Stützpunkte der Strecke im Abstand von `step` Metern, für Abfragen um die Straße"""
    return P[::max(int(step / STEP), 1)]

def near_route(pr, P, body, pad):
    ln = pr.inv(thinned(P, 100)[:, 0], thinned(P, 100)[:, 1]); poly = ",".join(f"{b:.5f},{a:.5f}" for a, b in zip(*ln))
    return overpass(around(pr, P, pad), body.replace("AROUND", f"around:{pad},{poly}"))

def crops(pr, P, kinds, reach=170):
    """Weinberge und Felder bis `reach` Meter neben der Straße (`crops`): `vine` aus `landuse=vineyard`; Äcker werden zu `rape` (Raps) oder
    `asparagus` (Spargeldämme unter Folie). Welcher Acker was trägt, steht nicht in den Kartendaten und ist [eigen]; `asparagus` nur im Ried westlich der Bergstraße."""
    found = near_route(pr, P, 'way(AROUND)[landuse~"^(vineyard|farmland)$"];relation(AROUND)[landuse=vineyard];', reach); route = LineString(P); zone = route.buffer(reach); o = []
    for e in found:
        t = e.get("tags", {})
        if t.get("landuse") == "vineyard": kind = "vine"
        else:
            pick = int(hashlib.sha1(str(e["id"]).encode()).hexdigest(), 16) % 100
            lon = e["geometry"][0]["lon"] if e.get("geometry") else 180.0
            kind = "asparagus" if "asparagus" in kinds and (t.get("crop") == "asparagus" or lon < 8.58 and pick < 22) else "rape" if t.get("crop") == "rapeseed" or pick >= 84 else None
        if kind not in kinds: continue
        for ring, holes in polys(e, pr):
            area = Polygon(ring, holes).buffer(0).intersection(zone)
            for g in getattr(area, "geoms", [area]):
                if not isinstance(g, Polygon) or g.area < 400: continue
                q = g.simplify(2.5).exterior.coords[:-1]
                if len(q) >= 3: o.append({"kind": kind, "ring": [round(float(v), 1) for p in q for v in p]})
    return o

def rails(pr, P, reach):
    """Gleise bis `reach` Meter neben der Straße als Linienzüge x, z (ohne Tunnel und Abstellgleise), für Schiene und Zug."""
    found = near_route(pr, P, 'way(AROUND)[railway~"^(rail|narrow_gauge)$"][!tunnel][!service];', reach); zone = LineString(P).buffer(reach + 250)
    lines = [LineString(np.c_[pr.fwd([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]])]) for e in found if len(e.get("geometry", [])) > 1]
    if not lines: return []
    merged = unary_union(lines)
    merged = shapely.line_merge(merged) if merged.geom_type != "LineString" else merged
    o = []
    for l in getattr(merged, "geoms", [merged]):
        for c in getattr(l.intersection(zone), "geoms", [l.intersection(zone)]):
            if isinstance(c, LineString) and c.length > 120: o.append([round(float(v), 1) for p in c.simplify(0.6).coords for v in p])
    return o

def turbines(pr, P, reach):
    """Windräder bis `reach` Meter neben der Straße: x, z je Anlage."""
    found = near_route(pr, P, 'node(AROUND)["generator:source"=wind];', reach); o = []
    for e in found:
        x, z = pr.fwd(e["lon"], e["lat"])
        if all(math.hypot(x - a, z - b) > 80 for a, b in zip(o[::2], o[1::2])): o += [round(float(x), 1), round(float(z), 1)]
    return o

def signs(meta):
    """Ortsschilder an der Straße (traffic_sign=city_limit) mit Name und Streckenmeter. Welches am Ortseingang steht, entscheidet die App (Renderer/Towns.swift)."""
    pr = Proj(*meta["origin"]); names = {p["name"] for p in meta["pois"]}; P = np.c_[meta["x"], meta["z"]]; ln = pr.inv(P[::10, 0], P[::10, 1]); poly = ",".join(f"{b:.5f},{a:.5f}" for a, b in zip(*ln)); o = []
    for e in overpass(around(pr, P, 200), f'node(around:30,{poly})[traffic_sign~"city_limit"][name];'):
        a, b = pr.fwd(e["lon"], e["lat"]); d = np.hypot(P[:, 0] - a, P[:, 1] - b); i = int(d.argmin())
        if d[i] < 12 and e["tags"]["name"] in names: o.append({"name": e["tags"]["name"], "m": int(i * STEP)})
    return sorted(o, key=lambda s: s["m"])

def bends(P, step, first, last):
    """Kehren: Stellen, an denen die Straße auf höchstens 90 m um mehr als 110° dreht, als Stützpunkte ihrer Scheitel."""
    d = np.diff(P, axis=0); a = np.unwrap(np.arctan2(d[:, 1], d[:, 0])); w = int(45 / step); t = np.zeros(len(a)); t[w:-w] = a[2 * w:] - a[:-2 * w]; o = []; t = np.abs(np.degrees(t)); i = int(first / step); end = min(int(last / step), len(t))
    while i < end:
        if t[i] < 110: i += 1; continue
        j = i
        while j + 1 < end and t[j + 1] >= 110: j += 1
        k = i + int(np.argmax(t[i:j + 1])); s = np.sign(a[min(k + w, len(a) - 1)] - a[max(k - w, 0)])
        if o and (k - o[-1][0]) * step < 60 and s == o[-1][1]: o[-1] = max(o[-1], (k, s), key=lambda q: t[q[0]])
        else: o.append((k, s))
        i = j + 1
    return [k for k, _ in o]

def extra_boards(R, meta):
    """Passschilder (`passes`: Aufschrift und Lage) und nummerierte Kehren (`bends`: Wort, Abschnitt, erste Nummer, Schritt, Anzahl in Wirklichkeit, `skip` Kehren ohne Nummer)"""
    P = np.c_[meta["x"], meta["z"]]; pr = Proj(*meta["origin"]); o = []
    for q in R.get("passes", []):
        a, b = pr.fwd(q["lon"], q["lat"]); d = np.hypot(P[:, 0] - a, P[:, 1] - b); i = int(d.argmin())
        if d[i] > 150: raise RuntimeError(f"Passschild {q['name']} liegt {d[i]:.0f} m neben der Straße")
        o.append({"name": q["name"], "m": int(i * STEP), "kind": "pass"})
    for q in R.get("bends", []):
        found = [k for k in bends(P, STEP, q["from"], q["to"]) if all(abs(k * STEP - m) > 60 for m in q.get("skip", []))]
        if len(found) != q["count"]: print(f"{R['id']}: {len(found)} Kehren gefunden statt {q['count']}: {[int(k * STEP) for k in found]}, keine Schilder", flush=True); continue
        o += [{"name": q["word"], "m": int(k * STEP), "kind": "bend", "n": q["first"] + q["step"] * n} for n, k in enumerate(found)]
    return ({"boards": sorted(o, key=lambda b: b["m"])} if o else {}) | ({"land": R["land"]} if "land" in R else {}) | ({"paved": paved(pr, P)} if R.get("setts") else {})

def paved(pr, P):
    """Gepflasterte Stücke der Fahrbahn (surface=sett) als Streckenmeter von und bis, höchstens zwei. Lücken unter 200 m zählen mit."""
    ln = pr.inv(P[::10, 0], P[::10, 1]); poly = ",".join(f"{b:.5f},{a:.5f}" for a, b in zip(*ln)); near = np.zeros(len(P), bool)
    for e in overpass(around(pr, P, 200), f'way(around:30,{poly})[highway][surface~"^(sett|cobblestone)$"];'):
        a, b = pr.fwd([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]])
        near |= shapely.distance(LineString(np.c_[a, b]), shapely.points(P)) < 6
    i = np.flatnonzero(np.diff(np.r_[0, near.astype(int), 0])).reshape(-1, 2) * STEP; o = []
    for a, b in i.tolist():
        if o and a - o[-1][1] < 200: o[-1][1] = b
        else: o.append([a, b])
    o = sorted(sorted((q for q in o if q[1] - q[0] >= 200), key=lambda q: q[0] - q[1])[:2])
    if not o: raise RuntimeError("Kein Pflaster gefunden, obwohl die Strecke es verlangt")
    return o

def label_towns(R):
    """Nur die Ortsschilder einer vorhandenen Strecke neu"""
    f = folder(R) / f"{R['id']}.json"; meta = json.loads(f.read_text()); [meta.pop(k, None) for k in ("signs", "boards", "land", "paved")]; s = signs(meta)
    f.write_text(json.dumps(meta | ({"signs": s} if s else {}) | extra_boards(R, meta), ensure_ascii=False, separators=(",", ":"))); return f"{R['id']:24s} " + (", ".join(f"{k['name']} {k['m']} m" for k in s) or "keine Ortsschilder")

def refresh(R):
    """Gelände, Gewässer und Bewuchs einer vorhandenen Strecke neu, siehe landscape.py"""
    f = folder(R) / f"{R['id']}.json"; meta = json.loads(f.read_text()); pr = Proj(*meta["origin"]); names = {p["name"] for p in meta["pois"]}; size, far = meta["nearSize"], meta["farSize"]; P = np.c_[meta["x"], meta["z"]]
    src = fine_source(R, pr, size); H = landscape.dem_usgs(fetch, pr, size, NEAR) if R["landscape"] == "usgs" else src.grid(size, NEAR) if src else height_grid(pr, -size / 2, -size / 2, size, NEAR, 13); F = height_grid(pr, -far / 2, -far / 2, far, FAR, 12 if far <= 80000 else 11)
    if "shore" in R: H = gentle_shore(H, size, R["shore"]); F = gentle_shore(F, far, R["shore"])
    L = landuse(land_of(R, pr, P, size), pr, size); corners = np.array([[-size / 2, -size / 2], [size / 2, size / 2]]); water = overpass(around(pr, corners, 0), landscape.WATER + ";")
    more, grids, info = landscape.landscape(R, meta, H, F, L, water, pr, polys, fetch, (src.sea(size, NEAR) if src else H <= .6) if R.get("sea") else None); total = write_terrain(R, *grids)
    f.write_text(json.dumps(meta | more, ensure_ascii=False, separators=(",", ":"))); kinds = [w["kind"] for w in more.get("waters", [])]
    return f"{R['id']:24s} {info}  Seen {kinds.count('lake')} Flussflächen {kinds.count('river')} Läufe {kinds.count('flow')}  Klassen {np.bincount((grids[2] & 255).ravel().astype(int), minlength=10).tolist()}  Gelände {total / 1e6:.2f} MB  JSON {f.stat().st_size / 1e3:.0f} KB"

if __name__ == "__main__":
    allr = json.loads((ROOT / "Tools/routes.json").read_text()) if "--touren" not in sys.argv else tours(); only = "--gelaende" in sys.argv; towns = "--schilder" in sys.argv; want = {a for a in sys.argv[1:] if not a.startswith("--")}
    sel = [r for r in allr if (not want or r["id"] in want) and (r.get("landscape") or not only)]
    def one(r): return label_towns(r) if towns else "\n".join(([] if only else [build(r)]) + ([refresh(r)] if r.get("landscape") else []))
    with cf.ThreadPoolExecutor(3) as ex:
        fs = {ex.submit(one, r): r["id"] for r in sel}
        for f in cf.as_completed(fs):
            try: print(f.result(), flush=True)
            except Exception as e: print("FEHLER", fs[f], repr(e)[:300], flush=True)
    if "--touren" in sys.argv: tour_index()
