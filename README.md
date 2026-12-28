# VeloPanorama: Streckendaten selbst erzeugen

Die Strecken der App [VeloPanorama](https://velopanorama.app) sind aus offenen Geodaten gebaut.
Hier liegen die fertigen Streckendaten, wie die App sie ausliefert, und das Verfahren samt Bezugsquellen,
mit dem sie entstehen (ODbL 1.0, Abschnitte 4.6 und 4.7 b). Die Daten stehen unter der ODbL, siehe [LICENSE](LICENSE).

*English: this repository contains the route database of the VeloPanorama app, derived from OpenStreetMap
and elevation data, together with the method and sources used to build it. The data is licensed under the ODbL 1.0.*

## Fertige Daten

Ohne Verschlüsselung oder andere Sperren:

- [App/Resources/Routes](App/Resources/Routes): Strecken
- [App/Resources/Tours](App/Resources/Tours): Etappen der Mehrtages-Touren

## Selbst erzeugen

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
venv/bin/python Tools/build_routes.py bled-see      # eine Strecke
venv/bin/python Tools/build_routes.py               # alle Strecken aus Tools/routes.json
venv/bin/python Tools/build_routes.py --touren      # Mehrtages-Touren aus Tools/tours.json
```

Die Ergebnisse liegen in `App/Resources/Routes/` und `App/Resources/Tours/`.
`OVERPASS_URL` wählt eine andere Overpass-Instanz. Bitte die Nutzungsregeln der Dienste beachten.

OpenStreetMap ändert sich laufend. Ein neuer Lauf kann deshalb leicht von den Daten in der App abweichen.

## Format

- `<id>.json`: Streckenverlauf (`x`, `z` in Metern um `origin`), Höhen `h`, Gebäude, Orte und weitere Angaben.
- `<id>.terrain`: Kennung `VPT1`, drei Längen (uint32, little-endian), dann drei Raster (nah, fern, Klassen),
  je zeilenweise Differenzen in 16 Bit, mit Deflate gepackt. Siehe `pack` und `write_terrain` in `Tools/build_routes.py`.

Die Dateien sind weder verschlüsselt noch anders gesperrt.

## Quellen

- Straßenverlauf, Landnutzung, Gewässer, Gebäude, Orte: [OpenStreetMap](https://www.openstreetmap.org/copyright),
  © OpenStreetMap-Mitwirkende, ODbL 1.0
- Routing: OSRM auf `routing.openstreetmap.de` (FOSSGIS e. V.)
- Abfragen: Overpass API
- Höhen: Terrain Tiles auf AWS Open Data,
  [Quellenangaben](https://github.com/tilezen/joerd/blob/master/docs/attribution.md)
- Feine Höhen einzelner Strecken: IGN RGE ALTI (Licence Ouverte 2.0), swisstopo swissALTI3D,
  INGV TINITALY 1.1 (CC BY 4.0), IGN Spanien MDT05 (CC BY 4.0, scne.es), USGS 3DEP und NAIP (gemeinfrei)

Fragen: über <https://velopanorama.app/support>.
