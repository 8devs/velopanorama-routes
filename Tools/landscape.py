"""Gelände, Gewässer und Bewuchs zu einer fertigen Strecke. Die Straße bleibt unverändert, alte Fahrten und Bestzeiten bleiben gültig.

Wird von build_routes.py für Strecken mit dem Schlüssel `landscape` aufgerufen.
Quellen: OpenStreetMap (Gewässer, Landnutzung; ODbL), Terrain Tiles auf AWS Open Data,
in den USA auf Wunsch USGS 3DEP (Höhen) und NAIP (Luftbild mit nahem Infrarot), beide gemeinfrei.
"""
import concurrent.futures as cf, io, json, math, urllib.parse
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, map_coordinates, median_filter, minimum_filter1d, uniform_filter, label
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import linemerge, unary_union

Image.MAX_IMAGE_PIXELS = None
R0 = 6378137.0
IMAGERY = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage?"
ELEVATION = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?"

# MARK: Raster von den Diensten des USGS

def _box(pr, x0, z0, x1, z1):
    """Quadrat in Web-Mercator: Mit Gradangaben würde der Dienst den Ausschnitt auf das Seitenverhältnis der Bildpunkte aufweiten."""
    def merc(x, z):
        lon, lat = pr.lon + x / pr.k, pr.lat - z / 110574; return R0 * math.radians(lon), R0 * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
    a, b = merc(x0, z1); c, d = merc(x1, z0); m = (c - a + d - b) / 4; p, q = (a + c) / 2, (b + d) / 2; return f"{p - m},{q - m},{p + m},{q + m}"

def tile_url(pr, size, kind, tiles, j, i):
    s = size / tiles; b = dict(bbox=_box(pr, -size / 2 + i * s, -size / 2 + j * s, -size / 2 + (i + 1) * s, -size / 2 + (j + 1) * s), bboxSR=3857, imageSR=3857)
    if kind == "dem": return ELEVATION + urllib.parse.urlencode(b | dict(size="2048,2048", f="image", format="tiff", pixelType="F32", interpolation="RSP_BilinearInterpolation"))
    return IMAGERY + urllib.parse.urlencode(b | dict(size="1024,1024", f="image") | dict(format="jpgpng", bandIds="0,1,2" if kind == "rgb" else "3,0,1"))

def _heights(data):
    """Höhenkachel als Raster. Über dem offenen Meer bleiben Blöcke im TIFF leer; ungelesen stünde dort Speichermüll."""
    t = Image.open(io.BytesIO(data)); a = np.array(t, np.float32); counts = t.tag_v2.get(325, ())
    if 0 in counts:
        w, h = t.tag_v2[322], t.tag_v2[323]; across = (a.shape[1] + w - 1) // w
        for i, c in enumerate(counts):
            if c == 0: y, x = divmod(i, across); a[y * h:(y + 1) * h, x * w:(x + 1) * w] = 0
    return a

def _mosaic(fetch, pr, size, kind, tiles, px, workers=3):
    def one(t): b = fetch(tile_url(pr, size, kind, tiles, *t)); return t, _heights(b) if kind == "dem" else np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
    M = np.zeros((tiles * px, tiles * px) + (() if kind == "dem" else (3,)), np.float32 if kind == "dem" else np.uint8)
    with cf.ThreadPoolExecutor(workers) as ex:
        for (j, i), a in ex.map(one, [(j, i) for j in range(tiles) for i in range(tiles)]): M[j * px:(j + 1) * px, i * px:(i + 1) * px] = a
    return M

def dem_usgs(fetch, pr, size, n):
    """Mittel über die Zelle: Aus dem Laserscan (1 m) bleiben Kanten von Wänden und Blockhalden als Form erhalten, ohne Zacken einzelner Messpunkte."""
    M = _mosaic(fetch, pr, size, "dem", 2, 2048); M = np.where(M < -400, np.nan, M); k = M.shape[0] // n
    H = np.nanmean(M.reshape(n, k, n, k), axis=(1, 3)).astype(np.float32); h = n // 2
    for a in (H, H.T):  # an der Kachelgrenze liegen die Messwerte einen Bruchteil einer Zelle versetzt
        for i in range(4): a[h - 2 + i] = a[h - 3] + (a[h + 2] - a[h - 3]) * (i + 1) / 5
    return H

# MARK: Gewässer

WATER = 'way[waterway~"^(river|stream|canal)$"];way[natural=water];relation[natural=water];way[waterway=riverbank];relation[waterway=riverbank]'

def _falling(y, step, cap=None):
    """Pegel entlang eines Laufs: nie steigend und möglichst dicht am Gelände (Mittel aus der kleinsten Hülle von oben und von unten)."""
    y = minimum_filter1d(y, 3); y = y if cap is None else np.minimum(y, cap)
    down, up = np.minimum.accumulate(y), np.maximum.accumulate(y[::-1])[::-1]; m = down * .75 + np.minimum(up, down + 1.5) * .25
    m = np.minimum.accumulate(m); s = np.minimum.accumulate(gaussian_filter1d(m, 40 / step)); steep = np.clip((np.abs(np.gradient(m, step)) - .10) / .15, 0, 1); steep = gaussian_filter1d(np.maximum.reduce([np.roll(steep, k) for k in range(-3, 4)]), 2)
    s = s * (1 - steep) + m * steep; return np.minimum.accumulate(s if cap is None else np.minimum(s, cap))

def _thinned(L, side=.5, high=.12):
    """Nur die Punkte, ohne die der Lauf seitlich oder in der Höhe abwiche"""
    keep, a = [0], 0
    for b in range(2, len(L)):
        t = np.linspace(0, 1, b - a + 1)[1:-1, None]; e = np.abs(L[a] + (L[b] - L[a]) * t - L[a + 1:b])
        if np.hypot(e[:, 0], e[:, 1]).max() > side or e[:, 2].max() > high or b - a > 12: keep.append(b - 1); a = b - 1
    return L[keep + [len(L) - 1]]

def _flat(c): return [round(float(v), 1) for q in c for v in q]

def waters(elements, polys, pr, P, el, height, size, R):
    """Seen mit eigenem Pegel, Flussflächen und Läufe mit fallendem Pegel. `height(q)`: Gelände an Punkten."""
    road = LineString(P); frame = box(-size / 2 + 30, -size / 2 + 30, size / 2 - 30, size / 2 - 30); out, bank, lakes = [], [], []
    for e in elements:
        t = e.get("tags", {})
        if t.get("natural") != "water" and t.get("waterway") != "riverbank" or t.get("intermittent") == "yes" and not t.get("name"): continue
        kind = t.get("water", "river" if t.get("waterway") == "riverbank" else ""); flow = kind in ("river", "stream", "canal", "rapids")
        if kind in ("wastewater", "basin", "pool", "fountain", "moat") or R.get("dry") and not t.get("name"): continue
        for o, holes in polys(e, pr):
            p = Polygon(o, holes); p = (p if p.is_valid else p.buffer(0)).intersection(frame)
            for g in getattr(p, "geoms", [p]):
                if not isinstance(g, Polygon) or g.is_empty: continue
                d = g.distance(road); bank.append(g) if flow and d < 3500 else None
                if not flow and g.area > (300 if d < 250 else 3000 if d < 900 else 12000 if d < 3000 else 60000): lakes.append((g, t.get("name")))
    # Seen: Pegel ist der häufigste Wert im Höhenmodell auf der Fläche (Laserscans sind dort eben)
    for g, name in lakes:
        g = g.simplify(1.0 if g.distance(road) < 600 else 4); x0, z0, x1, z1 = g.bounds; k = max(4.0, math.sqrt(g.area / 900)); X, Z = np.meshgrid(np.arange(x0, x1, k), np.arange(z0, z1, k)); q = np.c_[X.ravel(), Z.ravel()]
        core = g.buffer(-min(12, math.sqrt(g.area) * .12)); core = g if core.is_empty else core; q = q[[core.contains(Point(a)) for a in q]] if len(q) < 60000 else q
        if len(q) < 3: q = np.array([g.representative_point().coords[0]])
        y = R.get("lakes", {}).get(name) or float(np.percentile(height(q), 30)); near = np.hypot(*(P - np.array(g.centroid.coords[0])).T).min() < 3000
        dist = np.array([g.distance(Point(p)) for p in P]) if near else np.array([1e9]); by = dist < 14
        if by.any(): y = min(y, float(el[by].min()) - .9)  # die Straße am Ufer liegt immer über dem Wasser
        out.append({"kind": "lake"} | ({"name": name} if name else {}) | {"level": round(y, 2), "ring": _flat(g.exterior.coords[:-1])} | ({"holes": [_flat(h.coords[:-1]) for h in g.interiors if Polygon(h).area > 40]} if g.interiors else {}))
    # Flussflächen: aneinandergrenzende Stücke verbinden, dann gibt es keine Nähte im Uferabstand
    area = unary_union([b.buffer(1.0) for b in bank]).buffer(-1.0) if bank else Polygon()
    if (top := R.get("flat_rivers")) and not area.is_empty:  # Fälle sind in OpenStreetMap oft Flussfläche: über dieser Höhe bleibt nur der Lauf
        x0, z0, x1, z1 = area.bounds; X, Z = np.meshgrid(np.arange(x0, x1 + 20, 20.0), np.arange(z0, z1 + 20, 20.0)); q = np.c_[X.ravel(), Z.ravel()]
        area = area.difference(unary_union([box(x - 10.5, z - 10.5, x + 10.5, z + 10.5) for x, z in q[height(q) > top]]))
    parts = [g for g in getattr(area, "geoms", [area]) if isinstance(g, Polygon) and not g.is_empty and g.area > 400]
    for g in parts:
        s = g.simplify(1.0); out.append({"kind": "river", "ring": _flat(s.exterior.coords[:-1])} | ({"holes": [_flat(h.coords[:-1]) for h in s.interiors if Polygon(h).area > 60]} if s.interiors else {}))
    river = MultiPolygon(parts) if parts else Polygon()
    # Läufe: Stücke gleichen Namens verbinden, sonst springt der Pegel an ihren Grenzen
    runs = {}
    for e in [] if R.get("dry") else elements:  # auf Teneriffa führen die Barrancos nur nach Unwettern Wasser
        t = e.get("tags", {}); w = t.get("waterway")
        if e["type"] != "way" or w not in ("river", "stream", "canal") or t.get("tunnel", "no") not in ("no", "culvert") or len(e.get("geometry", [])) < 2: continue
        x, z = pr.fwd([g["lon"] for g in e["geometry"]], [g["lat"] for g in e["geometry"]]); q = list(zip(x.tolist(), z.tolist())); l = LineString(q)
        if not l.intersects(frame): continue
        try: wide = float(t.get("width", 0))
        except ValueError: wide = 0
        runs.setdefault((t.get("name") or e["id"], w), []).append((l, wide))
    todo = []
    for (name, w), ls in runs.items():
        wide = max(x for _, x in ls); m = linemerge([l for l, _ in ls]) if len(ls) > 1 else ls[0][0]
        for l in getattr(m, "geoms", [m]):
            for c in getattr(l.intersection(frame), "geoms", [l.intersection(frame)]):
                if isinstance(c, LineString) and c.length > 20: todo.append((name if isinstance(name, str) else None, w, wide, c))
    # Mündet ein Lauf, endet er höchstens auf dem Pegel des größeren
    done = []; order = {"river": 0, "canal": 1, "stream": 2}; todo.sort(key=lambda t: (order[t[1]], -t[3].length)); step = 8.0
    for name, w, wide, c in todo:
        d = c.distance(road); inside = c.intersection(river).length if parts else 0
        if inside < 30 and d > (R.get("creeks", 900) if name else 260): continue
        n = max(2, int(c.length / step)); q = np.array([c.interpolate(k / n, normalized=True).coords[0] for k in range(n + 1)]); y = height(q)
        if y[-1] > y[0] + 3: q, y = q[::-1], y[::-1]  # Fließrichtung laut Höhenmodell
        dist, at = cKDTree(P).query(q); cap = np.where(dist < 11, el[at] - (2.6 if inside >= 30 or wide >= 8 else 1.2), 1e9)
        for dq, _, dy in done:
            k = cKDTree(dq).query(q); near = k[0] < 14; cap = np.where(near, np.minimum(cap, dy[k[1]]), cap)
        for l in [o for o in out if o["kind"] == "lake"]:
            g = Polygon(np.array(l["ring"]).reshape(-1, 2)); h = np.array([g.contains(Point(a)) for a in q]) if c.intersects(g) else None
            if h is not None and h.any(): cap = np.where(h, np.minimum(cap, l["level"]), cap)
        y = _falling(y, c.length / n, cap)
        width = 0 if parts and inside > c.length * .6 else wide or R.get("widths", {}).get(name) or (30 if name and name == R.get("river") else 8 if w == "river" else 4 if w == "canal" else 3.4 if name else 1.6)
        done.append((q, width, y))
        reach = np.array([road.distance(Point(a)) for a in q[::4]]); reach = np.repeat(reach, 4)[:len(q)]; far = 3400 if inside >= 30 else 1600 if name else 260
        use = np.flatnonzero(reach < far)
        if len(use) < 2: continue
        a, b = max(use[0] - 4, 0), min(use[-1] + 5, len(q)); line = _thinned(np.c_[q, y][a:b])
        out.append({"kind": "flow"} | ({"name": name} if name else {}) | {"width": round(width, 1), "line": [round(float(v), 1 if i % 3 < 2 else 2) for i, v in enumerate(line.ravel())]})
    return out

# MARK: Bewuchs

def cover_usgs(fetch, pr, size, n, H, osm):
    """Klassen, Kronenschluss und Laubanteil aus dem Luftbild (sichtbar und nahes Infrarot, 2 m je Bildpunkt).

    Hohes Byte: Kronenschluss (0…15) · 16 + Laubanteil (1…15); 0 heißt „nicht bekannt“.
    """
    rgb = _mosaic(fetch, pr, size, "rgb", 8, 1024); ir = _mosaic(fetch, pr, size, "nir", 8, 1024)[..., 0].astype(np.float32); k = rgb.shape[0] // n
    r = rgb[..., 0].astype(np.float32); light = rgb.mean(axis=2, dtype=np.float32); del rgb; ndvi = (ir - r) / np.maximum(ir + r, 12)
    # Hänge im Bergschatten: dort trennt nicht die Helligkeit, sondern nur das nahe Infrarot Fels und Bäume
    dim = (uniform_filter(ir, 31) < 56) & (uniform_filter(ndvi, 15) < .17); del ir, r
    cells = lambda a: a.astype(np.float32).reshape(n, k, n, k).mean(axis=(1, 3)); rough = np.sqrt(np.maximum(uniform_filter(light ** 2, 9) - uniform_filter(light, 9) ** 2, 0))
    gz, gx = np.gradient(gaussian_filter(H, 1), size / n); slope = np.hypot(gx, gz)
    crown = (ndvi > .09) & (light < 108) & (rough > 9) | (light < 70) & (ndvi > np.where(dim, .20, -.12)); stone = (ndvi < .07) & (light > 96) & (rough < 40) | dim & (ndvi < .20); shade = (ndvi <= -.12) & ~dim & (light < 62)
    c, st, v, l, dark = cells(crown), cells(stone), cells(ndvi), cells(light), cells(shade)
    leaf = cells(crown & (ndvi > .27) & (light > 58)) / np.maximum(c, .08); leaf = np.clip(gaussian_filter(np.where(c > .1, leaf, .2), 1.5), 0, 1)
    carpet = (v > .22) & (slope > .30) & (c < .5); c = np.where(carpet, np.maximum(c, .55), c); leaf = np.where(carpet, np.maximum(leaf, .75), leaf)  # geschlossener Eichenbusch am Wandfuß
    wall = slope > 1.5; c = np.where(wall | (dark > .5), np.minimum(c, .15), c)
    out = np.zeros((n, n), np.uint8); flat = slope < .16
    out[(v > .10) & ~flat] = 7; out[(v > .045) & flat] = 8; out[(c >= .22)] = 1; out[(st > .48) & (c < .45) & ((slope > .20) | (H > 2200))] = 5; out[wall | (dark > .5)] = 5
    # Helle Flächen im flachen Talboden sind Parkplätze, Dächer und Kiesbänke, kein anstehender Fels
    meadow = (osm == 8) & (c < .5); out[meadow] = 8
    out = np.argmax([uniform_filter((out == q).astype(np.float32), 3) + (out == q) * .05 for q in range(9)], axis=0).astype(np.uint8)  # einzelne Ausreißer gehen in der Umgebung auf
    keep = np.isin(osm, (3, 6)); out[keep] = osm[keep]; c = np.clip(gaussian_filter(c, .9) * 1.12, 0, 1)
    c = np.round(c * 5) * 3; leaf = 1 + np.round(gaussian_filter(leaf, 2) * 2) * 7; c, leaf = median_filter(c, 3), median_filter(leaf, 5)
    return out.astype(np.uint16) | ((c * 16 + leaf).astype(np.uint16) << 8)

# MARK: Zusammenbau

def quantized(H, away):
    """Höhen auf 10 cm; steile Hänge weit weg von der Straße gröber, damit das Paket klein bleibt."""
    gz, gx = np.gradient(H); steep = np.hypot(gx, gz) > 1.6; q = np.where(steep & (away > 1200), 1.5, np.where(steep & (away > 250), .5, np.where(away > 1200, .5, .1))); return np.round(H / q) * q

def _frame(pr, e):
    """Mitte und Längsachse eines Wahrzeichens in Metern der Strecke."""
    a = math.radians(e["turn"]); return (e["lon"] - pr.lon) * pr.k, -(e["lat"] - pr.lat) * 110574, np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])

def raise_ground(H, C, pr, size, sights):
    """Fels unter Burg und Kirche: Das grobe Höhenmodell kappt solche Kuppen. `ground`: Höhe der Kuppe, `apron`: ihre Halbachsen, `slope`: Gefälle ringsum."""
    n = H.shape[0]; cell = size / n; cc = (np.arange(n) + .5) * cell - size / 2
    for e in sights:
        if "ground" not in e: continue
        x, z, u, v = _frame(pr, e); r = max(e["apron"]) + 140; ix, iz = np.flatnonzero(abs(cc - x) < r), np.flatnonzero(abs(cc - z) < r); X, Z = np.meshgrid(cc[ix] - x, cc[iz] - z); sub = np.ix_(iz, ix)
        s, t = X * u[0] + Z * u[1], X * v[0] + Z * v[1]; q = np.hypot(s / e["apron"][0], t / e["apron"][1]); out = np.maximum(q - 1, 0) / np.maximum(q, 1e-6) * np.hypot(s, t); top = e["ground"] - e["slope"] * np.maximum(out - 3, 0) - .15 * np.minimum(out, 3); old = H[sub]
        H[sub] = np.maximum(old, top); steep = (top > old + 1) & (out > 2) & (e["slope"] > 1); C[sub] = np.where(steep, 5, np.where((q < 2.4) & (e["slope"] <= 1), 3, C[sub]))  # lichter Laubwald um die Kirche, damit man sie sieht

def gorge(H, raw, C, size, P, s, start, end):
    """Schlucht unter einer Brücke, die das Höhenmodell nicht auflöst: steile Felswände, der Grund fällt zum Meer. `start`, `end`: Streckenmeter der Brücke."""
    n = H.shape[0]; cell = size / n; cc = (np.arange(n) + .5) * cell - size / 2; i = int(np.searchsorted(s, (start + end) / 2)); mid = P[i]; t = P[i + 4] - P[i - 4]; t = t / np.hypot(*t); side = np.array([-t[1], t[0]]); half = (end - start) / 2
    def look(q): return map_coordinates(raw, [[(q[1] + size / 2) / cell - .5], [(q[0] + size / 2) / cell - .5]], order=1)[0]
    if look(mid + side * 40) > look(mid - side * 40): side = -side  # talwärts
    r = 260; ix, iz = np.flatnonzero(abs(cc - mid[0]) < r), np.flatnonzero(abs(cc - mid[1]) < r); X, Z = np.meshgrid(cc[ix] - mid[0], cc[iz] - mid[1]); sub = np.ix_(iz, ix)
    a, c = np.abs(X * t[0] + Z * t[1]), X * side[0] + Z * side[1]; floor = np.interp(c, [-90, -45, -15, 8, 30], [34, 16, 3, .6, -3]); rough = gaussian_filter(np.random.default_rng(3).standard_normal(X.shape), 3) * 9
    top = floor + np.maximum(a - (half - 9) - np.maximum(c, 0) * .25 + rough, 0) * 1.45; old = H[sub]; cut = (c > -90) & (c < 190) & (top < old); H[sub] = np.where(cut, top, old); C[sub] = np.where(cut & (old - top > 1.5), 5, C[sub])


def raise_towers(H, C, pr, size, towers):
    """Freistehende Felstürme: Das Höhenmodell rundet ihre senkrechten Wände zu Kuppen. Innerhalb der Ellipse (`apron`, Halbachsen) wird alles
    oberhalb von `foot` steil zum Gipfel `top` gezogen; zwischen den Türmen bleiben die Scharten."""
    n = H.shape[0]; cell = size / n; cc = (np.arange(n) + .5) * cell - size / 2; rng = np.random.default_rng(11)
    for e in towers:
        x, z, u, v = _frame(pr, e); r = max(e["apron"]) * 1.4; ix, iz = np.flatnonzero(abs(cc - x) < r), np.flatnonzero(abs(cc - z) < r); X, Z = np.meshgrid(cc[ix] - x, cc[iz] - z); sub = np.ix_(iz, ix)
        s, t = X * u[0] + Z * u[1], X * v[0] + Z * v[1]; q = np.hypot(s / e["apron"][0], t / e["apron"][1]); old = H[sub]
        # Rinnen und Pfeiler rings um die Wand, gezackte Gratlinie
        a = np.arctan2(t, s); rib = sum(np.sin(a * f + p) / f for f, p in zip((5, 11, 19), rng.uniform(0, 6.3, 3))) * 14
        rough = gaussian_filter(rng.standard_normal(X.shape), 9 / cell); rough /= rough.std()
        edge = np.clip((1.12 + rib / 300 - q) / .22, 0, 1); foot = e["foot"] + rib * 2.2; up = np.clip((old - foot) / 45, 0, 1)
        top = e["top"] - np.clip(q, 0, 1.2) ** 3 * e.get("shoulder", 110) + 22 * rough - np.abs(rib)
        H[sub] = old + np.maximum(top - old, 0) * edge * up * up * (3 - 2 * up)
        C[sub] = np.where(H[sub] > old + 4, 5, C[sub])

def vistas(C, pr, size, P, s, views):
    """Sichtschneisen: Von `from` bis `to` bleibt der Blick auf ein Ziel frei von hohen Bäumen, wie der Park seine Aussichten freihält. `open`: halber Winkel, `reach`: Länge in Metern.
    `houses`: auch bebaute Zellen kennzeichnen, in Landschaften ohne Höhenstufen bleiben Häuser dort einstöckig (World.vista)."""
    n = C.shape[0]; cell = size / n; cc = (np.arange(n) + .5) * cell - size / 2; rng = np.random.default_rng(8); ragged = gaussian_filter(rng.standard_normal((n, n)), 14 / cell); ragged /= ragged.std()
    for v in views:
        x, z = (v["lon"] - pr.lon) * pr.k, -(v["lat"] - pr.lat) * 110574; r, a = v.get("reach", 420), math.radians(v.get("open", 7))
        for m in range(v["from"], v["to"] + 1, 20):
            p = P[min(int(np.searchsorted(s, m)), len(P) - 1)]; ix, iz = np.flatnonzero(abs(cc - p[0]) < r), np.flatnonzero(abs(cc - p[1]) < r); X, Z = np.meshgrid(cc[ix] - p[0], cc[iz] - p[1]); sub = np.ix_(iz, ix)
            d = np.hypot(X, Z); off = np.abs((np.arctan2(Z, X) - math.atan2(z - p[1], x - p[0]) + math.pi) % (2 * math.pi) - math.pi); on = (d < r * (1 + .12 * ragged[sub])) & (off * d < 5 + d * math.tan(a) * (1 + .25 * ragged[sub])) & (np.cos(off) > 0)
            c = C[sub]; low = c & 255; C[sub] = np.where(on & (np.isin(low, (0, 1, 3, 7)) | v.get("houses", False)), np.where(low == 1, 0, low) | 17 << 8, c)  # Kronenschluss 1 von 15: Büsche, kaum ein Baum

def sights(R, pr):
    """Wahrzeichen aus routes.json mit Lage in Metern: Kirchen, Glockentürme, Burg, Boote."""
    o = []
    for e in R.get("sights", []): x, z, u, _ = _frame(pr, e); o.append({k: e[k] for k in ("kind", "name", "size", "tower", "top")} | {"x": round(x, 1), "z": round(z, 1), "turn": round(math.atan2(u[1], u[0]), 3)})
    return o

def landscape(R, meta, near, far, osm, water, pr, polys, fetch, sea=None):
    """Neues Gelände zu `meta`. `near`, `far`: Höhen, `osm`: Landnutzung ohne Gewässer, `water`: Antwort zu WATER, `polys`, `fetch`: aus build_routes.

    Liefert die Zusätze für die JSON-Datei und die drei Raster des Geländepakets.
    """
    size, n = meta["nearSize"], near.shape[0]; cell = size / n; loop = bool(meta.get("loop")); step = meta["step"]
    P = np.c_[meta["x"], meta["z"]]; el = np.array(meta["h"]); s = np.arange(len(P)) * step; tun = np.zeros(len(P), bool)
    for a, e in meta["tunnels"]: tun |= (s >= a) & (s <= e)
    for a, e, _ in meta.get("arches", []): tun |= (s >= a - 10) & (s <= e + 10)  # unter Betonbögen bleibt die Schlucht offen
    def at(G, q): return map_coordinates(G, [(q[:, 1] + size / 2) / cell - .5, (q[:, 0] + size / 2) / cell - .5], order=1, mode="nearest")
    cc = (np.arange(n) + .5) * cell - size / 2; band = 260.0; H = near.astype(np.float64)
    # Gelände an die Straße heranführen, damit sie am Hang liegt statt in einem Graben
    ox = np.flatnonzero((cc > P[:, 0].min() - band) & (cc < P[:, 0].max() + band)); oz = np.flatnonzero((cc > P[:, 1].min() - band) & (cc < P[:, 1].max() + band)); GX, GZ = np.meshgrid(cc[ox], cc[oz]); use = ~tun
    dq, iq = cKDTree(P[use]).query(np.c_[GX.ravel(), GZ.ravel()], k=16, distance_upper_bound=band)
    delta = np.r_[(gaussian_filter1d(el, 2, mode="nearest") - at(gaussian_filter(H, .8), P))[use], 0.0]; wq = np.where(np.isfinite(dq), 1 / (dq ** 2 + 60), 0)
    shift = (wq * delta[iq]).sum(1) / np.maximum(wq.sum(1), 1e-9); t = np.clip((band - dq[:, 0]) / (band - 30), 0, 1); t = np.where(np.isfinite(dq[:, 0]), t * t * (3 - 2 * t), 0); sub = np.ix_(oz, ox); H[sub] += (shift * t).reshape(GX.shape)
    if R.get("hug"):  # Steilküste: Die Rasterzellen reichen über die Felskante. Ein zweiter, enger Durchgang legt das Gelände an die Fahrbahn.
        tree = cKDTree(P[use])
        for _ in range(3):
            dn, jn = tree.query(np.c_[GX.ravel(), GZ.ravel()], k=4, distance_upper_bound=36); rest = np.r_[(el - at(H, P))[use], 0.0]; w2 = np.where(np.isfinite(dn), 1 / (dn ** 4 + 400), 0)
            near_by = np.clip((36 - dn[:, 0]) / 24, 0, 1); near_by = np.where(np.isfinite(dn[:, 0]), near_by * near_by * (3 - 2 * near_by), 0)
            H[sub] += ((w2 * rest[jn]).sum(1) / np.maximum(w2.sum(1), 1e-12) * near_by).reshape(GX.shape)
    info =f"Straße gegen Gelände {np.percentile(np.abs(delta[:-1]), 50):.1f}/{np.percentile(np.abs(delta[:-1]), 95):.1f} m"
    w = waters(water, polys, pr, P, el, lambda q: at(H, np.asarray(q, float).reshape(-1, 2)), size, R)
    raise_ground(H, osm, pr, size, R.get("sights", [])); raise_towers(H, osm, pr, size, R.get("towers", []))
    # Wasserflächen in das Klassenraster
    img = Image.new("L", (n, n), 0); dr = ImageDraw.Draw(img); px = lambda o: [((o[i] + size / 2) / cell, (o[i + 1] + size / 2) / cell) for i in range(0, len(o), 2)]
    for a in w:
        if a["kind"] == "flow": continue
        dr.polygon(px(a["ring"]), fill=1); [dr.polygon(px(h), fill=0) for h in a.get("holes", [])]
    for a, e in R.get("gorges", []): gorge(H, near, osm, size, P, s, a, e)
    wet = np.array(img) > 0; osm = np.where(osm == 2, 0, osm)
    if R.get("landscape") == "usgs": C = cover_usgs(fetch, pr, size, n, near, osm)
    else: C = osm.astype(np.uint16)
    vistas(C, pr, size, P, s, R.get("vistas", []))
    C[wet] = 2; off = np.full((n, n), 1e6); off[sub] = np.where(np.isfinite(dq[:, 0]), dq[:, 0], band).reshape(GX.shape); m = off >= 1e5; away = distance_transform_edt(m) * cell + np.where(m, band, off)
    more = {"waterLevel": 0.0, "waters": w}
    if R.get("gorges"): more["gorges"] = R["gorges"]
    if sea is not None:  # Küste: offenes Meer liegt eben auf 0, die Fahrbahn und ihr Rand bleiben trocken
        dry = np.zeros((n, n), bool); dry[sub] = np.where(np.isfinite(dq[:, 0]), dq[:, 0], band).reshape(GX.shape) < 9; sea = sea & ~dry
        H = np.where(sea, -4.0, np.where(wet, H, np.maximum(H, .8))); C[sea] = 2; far = np.where(far <= .6, -6.0, np.maximum(far, 1.5)); more["sea"] = True
    if S := sights(R, pr):
        # Wo ein Wahrzeichen steht, entfällt das einfache Haus aus OpenStreetMap
        def covered(b): return any(e["kind"] not in ("boat", "pylon") and abs((b[0] - e["x"]) * math.cos(e["turn"]) + (b[1] - e["z"]) * math.sin(e["turn"])) < e["size"][0] / 2 + 2 and abs((b[1] - e["z"]) * math.cos(e["turn"]) - (b[0] - e["x"]) * math.sin(e["turn"])) < e["size"][1] / 2 + 2 for e in S)
        def steep(b):
            """Am Steilhang stünde das Haus auf einem Turm aus Mauerwerk oder in einer Grube."""
            c, s = math.cos(b[4]), math.sin(b[4]); y = at(H, np.array([[b[0] + c * i * (b[2] / 2 + 3) - s * j * (b[3] / 2 + 3), b[1] + s * i * (b[2] / 2 + 3) + c * j * (b[3] / 2 + 3)] for i in (-1, 0, 1) for j in (-1, 0, 1)])); return np.ptp(y) > 9
        more |= {"sights": S, "buildings": [b for b in meta["buildings"] if not covered(b) and not steep(b)]}
    if R.get("ocean"):
        # Küstenstrecke: eine durchgehende Meeresfläche statt eigener Gewässer (nur dann zeichnet die App sie)
        low, _ = label(near <= 1.4); count = np.bincount(low.ravel()); count[0] = 0; sea = np.isin(low, np.flatnonzero(count * cell * cell > 5e6))  # 3DEP gleicht Meer auf 0 bis 1,2 m ab
        H = np.where(sea, -3.0, np.maximum(H, .5)); C[sea] = 2; far = np.where(far <= .6, np.minimum(far, -6.0), np.maximum(far, 1.5)); meta.pop("waters", None); del more["waters"]
    near, fq = quantized(H, away), 2.5
    if R.get("lean"): near, fq = np.where(away > 2500, np.round(near / 2) * 2, near), .3125 # `lean`: weit weg von der Straße 2 m und in der Ferne 3,2 m Höhenstufen, damit das Paket unter der Grenze bleibt
    return more, (near, np.round(far * fq) / fq, C), info
