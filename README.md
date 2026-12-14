# Delta Studio

**Diseño 3D paramétrico para impresión FDM con una puerta de imprimibilidad que no deja exportar piezas que no se pueden imprimir.**

*English summary: a Flask + Three.js app that builds 3D parts as a composable pipeline (base shape → TPMS / lattice / Voronoi / organic textures with boolean modes), then runs an FDM printability gate (minimum wall by ray casting, overhang/bridge span, build volume) that auto-corrects thin features and blocks STL/G-code export on FAIL. 159 pytest tests + 11 Playwright E2E specs.*

```
Forma base ─► [TPMS · lattice · Voronoi 3D · orgánico · textura + modo booleano] ─► gate FDM ─► visor 3D ─► STL / G-code
```

## Por qué existe

Los generadores de patrones (gyroid, lattice, Voronoi) producen mallas preciosas que la impresora no puede materializar: paredes de 0,3 mm, puentes de 40 mm, piezas más grandes que la cama. Delta Studio pone la comprobación **dentro del flujo**: cada operación se valida contra la geometría real resultante, se intenta corregir sola (engordando pared o strut) y, si no se puede, **bloquea** la exportación en vez de entregar en silencio una pieza que va a fallar.

![Demo: preset Gyroid generado y girado en el visor 3D](docs/img/demo.gif)

## Galería

Renders generados con el propio motor (`tools/render_gallery.py`: `resolve_safe()` + PyVista, opcional). Cada imagen indica el veredicto del gate y la vena mínima medida.

| | |
|---|---|
| ![Lattice BCC](docs/img/bcc.png) | ![Perforación orgánica](docs/img/organico.png) |
| ![Gyroid](docs/img/gyroid.png) | |

> `WARN` no bloquea: avisa de puentes o voladizos largos. Solo `FAIL` impide exportar.

## Qué hace

- **Motor unificado**: 14 formas base, 5 patrones TPMS, lattice (BCC/octet), Voronoi 3D, perforación orgánica por Voronoi proyectado, 24 texturas de superficie y 4 modos booleanos (`manifold3d`).
- **Pipeline componible** `base + ops`, resuelto a una única malla (`/api/generate`), con reordenar y deshacer/rehacer.
- **Ensamblaje multi-pieza** con transformaciones y modos union/difference/intersection, y gizmos interactivos en el visor (mover, escalar, rotar).
- **Gate FDM genérico** (`engine/printability.py`): vena mínima por *ray casting*, voladizo/puente máximo, ajuste a la cama configurable. Veredicto `PASS / WARN / FAIL`; `FAIL` bloquea exportar, generar G-code y enviar a impresora (el usuario puede forzarlo asumiendo el riesgo).
- **Autocorrección**: `resolve_safe()` reintenta engordando paredes hasta un techo por patrón (≈40 % del tamaño de celda para no volver el patrón macizo).
- **Validación en tres capas**: límites dinámicos en la UI, validación en vivo por operación y rechazo temprano en backend de especificaciones inviables.
- **G-code no planar** (13 patrones) con vista previa del recorrido y envío opcional a Moonraker.
- **Generación asíncrona** (cola de trabajos + *polling*), subida de STL propio, proyectos persistentes (SQLite) y exportación con tres calidades.

## Arrancar

```bash
./run.sh        # crea .venv/, instala dependencias y sirve en http://localhost:7870
```

Probado con **Python 3.14**. Las versiones están fijadas en `requirements.txt`; con Python 3.15 algunas ruedas aún no compilan.

## Tests

```bash
.venv/bin/python -m pytest tests -q        # 159 tests: motor + API (gate, jobs, proyectos, ensamblaje)
npm install && npx playwright install chromium
npm run test:e2e                            # 11 specs E2E (levanta ./run.sh solo)
```

## Decisiones técnicas

- **`manifold3d` para los booleanos.** Los modos (`infill`, `shell_open`, `surface_texture`…) encadenan muchas uniones, diferencias e intersecciones sobre mallas densas (TPMS, lattice, Voronoi). `manifold3d` garantiza una salida *watertight* y es rápido; con eso la malla resultante se puede medir y exportar sin parches. La conversión (`engine/boolean_ops.py`) repara la malla de entrada y evita las simplificaciones que dejarían aristas no-manifold en geometría de varas finas (ver `engine/meshio.py`).
- **Ray casting para la vena mínima.** El grosor se mide sobre la malla final, no sobre los parámetros del generador: se lanzan rayos hacia el interior desde una muestra de puntos de la superficie y el grosor local es la distancia al siguiente impacto (`engine/printability.py`). Así el mismo criterio sirve para cualquier patrón y detecta paredes finas que los parámetros no revelan. Es una estimación por muestreo, no un análisis de slicer: por eso el voladizo/puente solo da `WARN` y el bloqueo (`FAIL`) se reserva a lo que se mide con más fiabilidad.
- **Autocorrección antes de bloquear.** `resolve_safe()` engorda paredes o struts hasta un techo por patrón (≈40 % del tamaño de celda) para no volver el patrón macizo; si no basta, se bloquea la exportación y el usuario puede forzarla asumiendo el riesgo.

## Arquitectura

| Ruta | Responsabilidad |
|---|---|
| `engine/pipeline.py` | Orquesta base + operaciones; `resolve_safe()` añade el gate con autocorrección |
| `engine/printability.py` | Gate FDM: vena, puente/voladizo, cama |
| `engine/{tpms,lattice,voronoi3d,voronoi_skin,organic_texture,textures,lamp,primitives}.py` | Generadores de geometría |
| `engine/boolean_ops.py`, `meshio.py` | Booleanos (manifold3d), validación, reparación y exportación |
| `engine/gcode.py` | G-code no planar |
| `services/` | Jobs asíncronos, caché de sesión con *lock*, persistencia de proyectos |
| `app.py` | Rutas Flask finas |
| `static/js/app.js` | Visor Three.js, UI, galería, gizmos |

Más detalle, decisiones y limitaciones conocidas en [`docs/ANALISIS.md`](docs/ANALISIS.md).

## Licencia

MIT.
