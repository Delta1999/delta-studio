"""Entrada/salida y saneamiento de mallas para Delta Studio.

Centraliza: construir Trimesh desde (verts, faces), validar/reparar, exportar STL
binario y aplicar los 3 niveles de calidad (rapidez <-> calidad) al exportar.
"""
from __future__ import annotations

import numpy as np
import trimesh

# Factor de decimación por nivel de calidad (fracción de caras que se conservan).
# "high" no decima; "fast" reduce mucho para slicing/preview rápidos.
QUALITY_LEVELS: dict[str, float] = {
    "fast": 0.30,
    "balanced": 0.60,
    "high": 1.00,
}


def to_trimesh(vertices, faces) -> trimesh.Trimesh:
    """Construye un Trimesh a partir de arrays de vértices y caras."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return trimesh.Trimesh(vertices=v, faces=f, process=False)


def validate_and_fix(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Repara la malla: normales hacia afuera, rellena huecos, elimina basura.

    merge_vertices() con tolerancia absoluta 1e-8 puede soldar vértices casi
    coincidentes (típico en resultados booleanos de manifold3d con geometría
    fina — ej. celdas Voronoi densas) y producir aristas no-manifold, ROMPIENDO
    una malla que ya era watertight (manifold3d garantiza salida watertight en
    sus booleanas). Por eso solo se invoca merge_vertices/fix_normals/fill_holes
    si la malla NO es ya watertight — es un paso de reparación, no de rutina.

    El filtro de triángulos "sliver" por área tiene el mismo riesgo: en mallas
    finas (TPMS de celda pequeña, Voronoi denso) hay triángulos legítimos —no
    duplicados ni degenerados según nondegenerate_faces()— con área por debajo
    del umbral absoluto, y son parte necesaria de la topología. Se comprueba
    igual que en apply_quality(): si quitarlos rompe una malla que YA era
    watertight, se descarta ese resultado y se conservan esos triángulos.
    """
    mesh.remove_unreferenced_vertices()
    mesh.update_faces(mesh.nondegenerate_faces())

    was_watertight = mesh.is_watertight

    # Remove sliver triangles on the FINAL output mesh only (not on intermediate
    # pattern meshes). Use a fixed absolute threshold (1e-4 mm²) that is safe even
    # for large meshes with big mean areas — avoids removing real geometry.
    _areas = mesh.area_faces
    if len(_areas) > 0 and float(_areas.min()) < 1e-4:
        candidate = mesh.copy()
        candidate.update_faces(_areas > 1e-4)
        if not was_watertight or candidate.is_watertight:
            mesh = candidate

    mesh.update_faces(mesh.unique_faces())
    if mesh.is_watertight:
        return mesh
    mesh.merge_vertices()
    try:
        trimesh.repair.fix_normals(mesh)
        trimesh.repair.fill_holes(mesh)
    except Exception:
        # Reparación best-effort: una malla imperfecta sigue siendo exportable.
        pass
    return mesh


def apply_quality(mesh: trimesh.Trimesh, quality: str) -> trimesh.Trimesh:
    """Decima la malla según el nivel de calidad ('fast' | 'balanced' | 'high').

    La decimación por colapso de aristas (simplify_quadric_decimation) no garantiza
    preservar manifoldness en geometría de varas finas (lattice/Voronoi/TPMS): puede
    fusionar aristas de forma que quedan compartidas por 3+ caras (no-manifold), algo
    que fill_holes/fix_normals no reparan y que el slicer interpreta como miles de
    contornos con geometría incorrecta. Si la decimación rompe una malla que antes
    era watertight, se descarta el resultado y se exporta sin decimar.
    """
    frac = QUALITY_LEVELS.get(quality, 1.0)
    if frac >= 1.0 or len(mesh.faces) < 200:
        return mesh
    target = max(50, int(len(mesh.faces) * frac))
    try:
        decimated = mesh.simplify_quadric_decimation(face_count=target)
    except TypeError:
        # API antigua de trimesh
        try:
            decimated = mesh.simplify_quadric_decimation(target)
        except Exception:
            return mesh
    except Exception:
        return mesh
    if mesh.is_watertight and not decimated.is_watertight:
        return mesh
    return decimated


def mesh_stats(mesh: trimesh.Trimesh | None) -> dict:
    """Estadísticas para la UI: conteos, bbox, volumen, estanqueidad."""
    if mesh is None or len(mesh.vertices) == 0:
        return {
            "vertices": 0,
            "faces": 0,
            "watertight": False,
            "volume_cm3": None,
            "bbox": {
                "xmin": 0.0, "ymin": 0.0, "zmin": 0.0,
                "xmax": 0.0, "ymax": 0.0, "zmax": 0.0,
            },
        }
    bounds = mesh.bounds
    if bounds is None:
        bounds = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    return {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "volume_cm3": float(mesh.volume) / 1000.0 if mesh.is_watertight else None,
        "bbox": {
            "xmin": float(bounds[0][0]), "ymin": float(bounds[0][1]), "zmin": float(bounds[0][2]),
            "xmax": float(bounds[1][0]), "ymax": float(bounds[1][1]), "zmax": float(bounds[1][2]),
        },
    }


def export_stl_bytes(mesh: trimesh.Trimesh, quality: str = "high") -> bytes:
    """Exporta a STL binario aplicando el nivel de calidad indicado."""
    out = apply_quality(mesh, quality)
    return out.export(file_type="stl")
