"""Gate FDM genérico de imprimibilidad para cualquier malla resuelta por el pipeline.

Generaliza los criterios que engine/organic_texture.py aplicaba solo a su propio
patrón vectorial (vena mínima, puente/voladizo máximo) para que funcionen sobre
CUALQUIER malla ya ensamblada (tpms/lattice/voronoi/organic/texture), midiendo
directamente sobre la geometría en vez de depender de la representación interna
de cada generador.

Método:
- vena mínima (mm): ray casting hacia el interior desde una muestra de puntos de
  la superficie; el grosor local es la distancia hasta el siguiente impacto.
- voladizo/puente máximo (mm): caras cuya normal apunta hacia abajo más allá de
  un ángulo crítico, agrupadas en regiones contiguas; se mide el mayor span
  horizontal de cada región. Es una aproximación (no un análisis de slicer real),
  por eso solo genera WARN, nunca bloquea por sí sola.
- cama de impresión: bounding box de la malla vs. volumen de impresión configurado.

FAIL bloquea export/gcode/envío a impresora (ver app.py); WARN no bloquea.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import trimesh


@dataclass(frozen=True)
class BuildVolume:
    """Volumen de impresión disponible. Por defecto, cama del Artillery X1."""
    x_mm: float = 220.0
    y_mm: float = 220.0
    z_mm: float = 250.0


@dataclass(frozen=True)
class GateConfig:
    vein_min_mm: float = 1.2
    bridge_max_mm: float = 20.0
    overhang_deg: float = 45.0
    sample_count: int = 800
    build_volume: BuildVolume = field(default_factory=BuildVolume)


_MAX_MEASURE_FACES = 8000


def _measurement_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Copia decimada para medir (nunca se exporta ni se guarda).

    El ray casting sin pyembree escala mal con mallas densas: un TPMS/lattice
    típico ya tiene cientos de miles de caras, y medir sobre la malla completa
    puede tardar minutos. Decimar a ~8k caras conserva el espesor/silueta
    aproximados (suficiente para un gate de imprimibilidad) mientras mantiene
    el tiempo de gate acotado independientemente de la densidad del patrón.
    """
    if len(mesh.faces) <= _MAX_MEASURE_FACES:
        return mesh
    try:
        return mesh.simplify_quadric_decimation(face_count=_MAX_MEASURE_FACES)
    except Exception:
        return mesh


def estimate_min_wall_thickness(mesh: trimesh.Trimesh, sample_count: int = 800) -> float | None:
    """Grosor mínimo estimado (mm) por ray casting hacia el interior de la malla.

    Devuelve None si no se pudo medir (malla vacía o sin impactos válidos) —
    el llamador debe tratar ese caso como incertidumbre (WARN), no como FAIL.
    """
    if len(mesh.faces) == 0:
        return None
    mesh = _measurement_mesh(mesh)
    samples, face_idx = trimesh.sample.sample_surface(mesh, sample_count)
    normals = mesh.face_normals[face_idx]
    origins = samples - normals * 1e-4  # offset hacia dentro, evita auto-impacto
    directions = -normals
    try:
        locations, index_ray, _ = mesh.ray.intersects_location(
            origins, directions, multiple_hits=False,
        )
    except Exception:
        return None
    if len(locations) == 0:
        return None
    dists = np.linalg.norm(locations - origins[index_ray], axis=1)
    # Umbral 0.1mm (no 1e-3): en láminas finas y curvas (TPMS/lattice/voronoi) el
    # rayo puede golpear un pliegue muy cercano de la MISMA lámina en vez de la
    # pared opuesta real, dando distancias de pocas micras — ruido geométrico,
    # no un defecto real. Confirmado con un gyroid r=22/cell=6/wall=1.2mm: sin
    # este filtro, estimate_min_wall_thickness devolvía ~0.001-0.005mm sobre la
    # malla COMPLETA sin decimar (no era artefacto de decimación), lo que hacía
    # FAIL el gate y disparaba el auto-engrosado de pared en resolve_safe hasta
    # que el patrón se volvía sólido macizo (perdía la textura por completo).
    # Si todas las muestras quedan por debajo de 0.1mm se devuelve None (WARN,
    # "no se pudo medir"), nunca un valor engañosamente bajo que bloquee o
    # dispare reintentos destructivos.
    dists = dists[dists > 0.1]
    return float(dists.min()) if len(dists) else None


def estimate_max_unsupported_span(mesh: trimesh.Trimesh, overhang_deg: float = 45.0) -> float:
    """Aproximación (mm) del mayor voladizo/puente sin apoyo inferior.

    Heurística por ángulo de cara, no un análisis de slicer real: agrupa caras
    en voladizo (normal apuntando hacia abajo más allá de overhang_deg) en
    regiones contiguas y mide el span horizontal de cada una.
    """
    if len(mesh.faces) == 0:
        return 0.0
    mesh = _measurement_mesh(mesh)
    normals = mesh.face_normals
    down = np.array([0.0, 0.0, -1.0])
    cos_ang = normals @ down
    critical = np.cos(np.radians(90.0 - overhang_deg))
    overhang_faces = np.where(cos_ang > critical)[0]
    if len(overhang_faces) == 0:
        return 0.0
    sub = mesh.submesh([overhang_faces], append=True)
    worst = 0.0
    for component in sub.split(only_watertight=False):
        b = component.bounds
        span = max(b[1][0] - b[0][0], b[1][1] - b[0][1])
        worst = max(worst, float(span))
    return worst


def check_build_volume(mesh: trimesh.Trimesh, volume: BuildVolume) -> dict:
    b = mesh.bounds
    size = b[1] - b[0]
    fits = bool(size[0] <= volume.x_mm and size[1] <= volume.y_mm and size[2] <= volume.z_mm)
    return {
        "fits": fits,
        "size_mm": [round(float(s), 1) for s in size],
        "build_volume_mm": [volume.x_mm, volume.y_mm, volume.z_mm],
    }


def gate(mesh: trimesh.Trimesh, config: GateConfig | None = None,
         known_vein_mm: float | None = None) -> dict:
    """Veredicto de imprimibilidad FDM sobre una malla ya resuelta.

    verdict: "FAIL" (vena insuficiente o no cabe en la cama — bloquea export),
    "WARN" (puente largo o no se pudo medir la vena — no bloquea, informa),
    "PASS" (todo dentro de umbrales).

    known_vein_mm: cuando el llamador ya conoce el grosor real de diseño
    (p. ej. el wall_thickness/strut_diameter usado para generar un TPMS/
    lattice/voronoi), se usa en vez de re-medir por ray casting. El ray
    casting hacia el interior es fundamentalmente poco fiable sobre láminas
    de alta curvatura tipo sheet (TPMS/lattice/voronoi): el rayo tiende a
    golpear un pliegue cercano de la MISMA lámina en vez de la pared opuesta
    real, dando distancias espurias en todo el rango de 0 a varios mm sin
    un corte limpio entre "ruido" y "señal" — confirmado empíricamente con
    un gyroid r=22/cell=6/wall=1.2mm, donde el mínimo medido tras filtrar
    ruido de sub-micras seguía cayendo justo por debajo del umbral de
    imprimibilidad en cada intento, disparando el auto-engrosado de
    resolve_safe() hasta fusionar el patrón en un bloque sólido.
    """
    cfg = config or GateConfig()
    vein = known_vein_mm if known_vein_mm is not None else estimate_min_wall_thickness(mesh, cfg.sample_count)
    bridge = estimate_max_unsupported_span(mesh, cfg.overhang_deg)
    bed = check_build_volume(mesh, cfg.build_volume)

    verdict = "PASS"
    reasons: list[str] = []

    if not bed["fits"]:
        verdict = "FAIL"
        reasons.append(f"no cabe en la cama de impresión ({bed['size_mm']} > {bed['build_volume_mm']} mm)")

    if vein is not None and vein < cfg.vein_min_mm:
        verdict = "FAIL"
        reasons.append(f"vena mínima {vein:.2f}mm < {cfg.vein_min_mm}mm")
    elif vein is None and verdict != "FAIL":
        verdict = "WARN"
        reasons.append("no se pudo medir la vena mínima (malla degenerada o sin caras)")

    if verdict == "PASS" and bridge > cfg.bridge_max_mm:
        verdict = "WARN"
        reasons.append(f"puente/voladizo aprox. {bridge:.1f}mm > {cfg.bridge_max_mm}mm")

    return {
        "verdict": verdict,
        "vein_mm": round(vein, 2) if vein is not None else None,
        "bridge_mm": round(bridge, 1),
        "bed_fit": bed,
        "reasons": reasons,
    }
