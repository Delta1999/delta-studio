"""Motor de pipeline de Delta Studio.

Un diseño es: una forma base + una lista de operaciones (patrón + modo de combinación).
Se resuelve a un único trimesh.Trimesh, validado y listo para visor/export.

Spec de ejemplo:
{
  "base": {"type": "sphere", "params": {"radius": 20}},
  "ops": [
    {"type": "tpms", "mode": "infill",
     "params": {"pattern": "gyroid", "cell_size": 6, "wall_thickness": 1.2}}
  ]
}
"""
from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import trimesh

from engine import (boolean_ops, lamp, lattice, organic_texture, primitives, printability,
                    textures, tpms, voronoi3d, voronoi_skin)
from engine.meshio import to_trimesh, validate_and_fix

# ── Formas base ───────────────────────────────────────────────────────────────

def _build_base(spec: dict):
    t = spec.get("type", "box").lower()
    p = spec.get("params", {})
    hollow = bool(p.get("hollow", False))
    wall = float(p.get("wall_thickness", 2.0))
    auto_support = bool(spec.get("auto_support", False))

    # ── Básicas (manifold3d nativo) ───────────────────────────────────────────
    cr = float(p.get("corner_radius", 0.0))
    edge_style = str(p.get("edge_style", "round"))
    # Ahusado de pared: si no se especifica wall_thickness_top, es None →
    # las primitivas lo tratan como pared uniforme (comportamiento original).
    wall_top = p.get("wall_thickness_top")
    wall_top = float(wall_top) if wall_top is not None else None

    if t == "box":
        return primitives.box(p.get("width", 40), p.get("depth", 40),
                              p.get("height", 40), wall, hollow,
                              corner_radius=cr, edge_style=edge_style)
    if t == "sphere":
        return primitives.sphere(p.get("radius", 20), wall, hollow, auto_support)
    if t == "cylinder":
        return primitives.cylinder(p.get("radius", 18), p.get("height", 40), wall, hollow,
                                   corner_radius=cr, edge_style=edge_style, wall_thickness_top=wall_top)
    if t == "cone":
        return primitives.cone(p.get("radius_base", 20), p.get("radius_top", 0),
                               p.get("height", 40), wall, hollow,
                               corner_radius=cr, edge_style=edge_style, wall_thickness_top=wall_top)
    if t == "prism":
        return primitives.prism(p.get("radius", 20), p.get("n_sides", 6),
                                p.get("height", 40), wall, hollow,
                                corner_radius=cr, edge_style=edge_style, wall_thickness_top=wall_top)
    if t == "pyramid":
        return primitives.pyramid(p.get("radius_base", 20), p.get("radius_top", 0),
                                  p.get("n_sides", 4), p.get("height", 40), wall, hollow,
                                  corner_radius=cr, edge_style=edge_style, wall_thickness_top=wall_top)
    if t == "capsule":
        return primitives.capsule(p.get("radius", 15), p.get("height", 30), wall, hollow,
                                  wall_thickness_top=wall_top)

    # ── Torneadas (lathe) ─────────────────────────────────────────────────────
    if t == "vase":
        return primitives.vase(p.get("radius_base", 25), p.get("neck_radius", 12),
                               p.get("rim_radius", 20), p.get("height", 60), wall, hollow, auto_support,
                               corner_radius=cr, wall_thickness_top=wall_top)
    if t == "barrel":
        return primitives.barrel(p.get("radius_base", 18), p.get("radius_mid", 28),
                                 p.get("height", 50), wall, hollow, auto_support,
                                 wall_thickness_top=wall_top)
    if t == "chalice":
        return primitives.chalice(p.get("radius", 25), p.get("stem_radius", 5),
                                  p.get("height", 65), wall, hollow, auto_support,
                                  wall_thickness_top=wall_top)
    if t == "hemisphere":
        return primitives.hemisphere(p.get("radius", 25), wall, hollow, auto_support)
    if t == "egg":
        return primitives.egg(p.get("radius_max", 22), p.get("height", 50), wall, hollow, auto_support,
                              wall_thickness_top=wall_top)
    if t == "flower":
        return primitives.flower(p.get("radius", 20), p.get("petals", 6),
                                 p.get("petal_depth", 8), p.get("height", 40), wall, hollow, auto_support,
                                 wall_thickness_top=wall_top)
    if t == "star_prism":
        return primitives.star_prism(p.get("outer_radius", 22), p.get("inner_radius", 10),
                                     p.get("n_points", 6), p.get("height", 40), wall, hollow,
                                     wall_thickness_top=wall_top)
    if t == "twisted_prism":
        return primitives.twisted_prism(p.get("radius", 22), p.get("n_sides", 6),
                                        p.get("height", 40), p.get("twist_angle", 90),
                                        wall, hollow, wall_thickness_top=wall_top)
    if t == "twisted_cone":
        return primitives.twisted_cone(p.get("radius_base", 22), p.get("radius_top", 0),
                                       p.get("n_sides", 4), p.get("height", 40),
                                       p.get("twist_angle", 90), wall, hollow,
                                       wall_thickness_top=wall_top)

    # ── Formas especiales (mesh directo) ─────────────────────────────────────
    if t == "torus":
        return primitives.torus(p.get("major_radius", 30), p.get("minor_radius", 8))
    if t == "ellipsoid":
        return primitives.ellipsoid(p.get("radius_x", 30), p.get("radius_y", 20),
                                    p.get("radius_z", 15))
    if t == "icosahedron":
        return primitives.icosahedron(p.get("radius", 20), wall, hollow)


    # ── Ensamblaje: varias piezas base con transform + modo de combinación ───
    if t == "assembly":
        return _build_assembly(p)

    raise ValueError(f"Forma base desconocida: {t}")


def _apply_transform(verts: np.ndarray, transform: dict | None) -> np.ndarray:
    """Escala (por eje o uniforme) + rotación (grados, orden X→Y→Z) + traslación."""
    t = transform or {}
    scale = float(t.get("scale", 1.0))
    sx = float(t.get("scale_x", scale))
    sy = float(t.get("scale_y", scale))
    sz = float(t.get("scale_z", scale))
    rx, ry, rz = (np.radians(float(t.get(k, 0.0))) for k in ("rx", "ry", "rz"))
    tx, ty, tz = (float(t.get(k, 0.0)) for k in ("x", "y", "z"))

    v = verts * np.array([sx, sy, sz])
    cx, sx_ = np.cos(rx), np.sin(rx)
    cy, sy_ = np.cos(ry), np.sin(ry)
    cz, sz_ = np.cos(rz), np.sin(rz)
    r_x = np.array([[1, 0, 0], [0, cx, -sx_], [0, sx_, cx]])
    r_y = np.array([[cy, 0, sy_], [0, 1, 0], [-sy_, 0, cy]])
    r_z = np.array([[cz, -sz_, 0], [sz_, cz, 0], [0, 0, 1]])
    rot = r_z @ r_y @ r_x
    v = v @ rot.T
    return v + np.array([tx, ty, tz])


def _build_assembly(params: dict):
    """Resuelve base.type == 'assembly': lista de piezas (cada una con su propio
    type/params, transform opcional y modo de combinación) a una única malla.

    La primera pieza es la semilla; el resto se combina en orden con manifold3d
    (union/difference/intersection) vía boolean_ops.combine_parts. El resultado
    entra al pipeline de ops (patrones) exactamente igual que una base simple.
    """
    parts = params.get("parts", [])
    if not parts:
        raise ValueError("Ensamblaje sin piezas: añade al menos una.")

    acc_v, acc_f = None, None
    for i, part in enumerate(parts):
        pv, pf = _build_base(part)
        pv = _apply_transform(np.asarray(pv), part.get("transform"))
        if acc_v is None:
            acc_v, acc_f = pv, pf
            continue
        mode = part.get("mode", "union")
        acc_v, acc_f = boolean_ops.combine_parts(acc_v, acc_f, pv, pf, mode)
    return acc_v, acc_f

def _build_inner_assembly(params: dict, shell_thickness: float):
    """Resuelve el interior de un ensamblaje restando el espesor de pared
    para poder hacer operaciones booleanas limpias de hollowing."""
    parts = params.get("parts", [])
    if not parts:
        raise ValueError("Ensamblaje sin piezas.")
    acc_v, acc_f = None, None
    for i, part in enumerate(parts):
        inner_res = _build_inner_base(part, shell_thickness)
        if inner_res is None:
            pv, pf = _build_base(part)
        else:
            pv, pf = inner_res
        pv = _apply_transform(np.asarray(pv), part.get("transform"))
        if acc_v is None:
            acc_v, acc_f = pv, pf
            continue
        mode = part.get("mode", "union")
        acc_v, acc_f = boolean_ops.combine_parts(acc_v, acc_f, pv, pf, mode)
    return acc_v, acc_f


def _build_inner_base(spec: dict, shell_thickness: float):
    """Genera una versión reducida/interna matemáticamente limpia de la forma base,
    evitando auto-intersecciones de vértices por desplazamiento de normales."""
    t = spec.get("type", "box").lower()
    p = spec.get("params", {})
    wt = float(shell_thickness)
    auto_support = bool(spec.get("auto_support", False))

    cr = float(p.get("corner_radius", 0.0))

    if t == "box":
        return primitives.box(
            max(0.1, float(p.get("width", 40)) - 2.0 * wt),
            max(0.1, float(p.get("depth", 40)) - 2.0 * wt),
            max(0.1, float(p.get("height", 40)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, corner_radius=max(0.0, cr - wt)
        )
    if t == "sphere":
        return primitives.sphere(
            max(0.1, float(p.get("radius", 20)) - wt),
            wall_thickness=0.0, hollow=False, auto_support=auto_support
        )
    if t == "cylinder":
        return primitives.cylinder(
            max(0.1, float(p.get("radius", 18)) - wt),
            max(0.1, float(p.get("height", 40)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, corner_radius=max(0.0, cr - wt)
        )
    if t == "cone":
        rb = float(p.get("radius_base", 20))
        rt = float(p.get("radius_top", 0.0))
        h = float(p.get("height", 40))
        return primitives.cone(
            max(0.1, rb - wt),
            max(0.0, rt - wt) if rt > wt else 0.0,
            max(0.1, h - 2.0 * wt),
            wall_thickness=0.0, hollow=False, corner_radius=max(0.0, cr - wt)
        )
    if t == "prism":
        return primitives.prism(
            max(0.1, float(p.get("radius", 20)) - wt),
            p.get("n_sides", 6),
            max(0.1, float(p.get("height", 40)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, corner_radius=max(0.0, cr - wt)
        )
    if t == "pyramid":
        rb = float(p.get("radius_base", 20))
        rt = float(p.get("radius_top", 0.0))
        h = float(p.get("height", 40))
        return primitives.pyramid(
            max(0.1, rb - wt),
            max(0.0, rt - wt) if rt > wt else 0.0,
            p.get("n_sides", 4),
            max(0.1, h - 2.0 * wt),
            wall_thickness=0.0, hollow=False, corner_radius=max(0.0, cr - wt)
        )
    if t == "capsule":
        return primitives.capsule(
            max(0.1, float(p.get("radius", 15)) - wt),
            max(0.1, float(p.get("height", 30)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False
        )
    if t == "vase":
        return primitives.vase(
            max(0.1, float(p.get("radius_base", 25)) - wt),
            max(0.1, float(p.get("neck_radius", 12)) - wt),
            max(0.1, float(p.get("rim_radius", 20)) - wt),
            max(0.1, float(p.get("height", 60)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, auto_support=auto_support,
            corner_radius=max(0.0, cr - wt)
        )
    if t == "barrel":
        return primitives.barrel(
            max(0.1, float(p.get("radius_base", 18)) - wt),
            max(0.1, float(p.get("radius_mid", 28)) - wt),
            max(0.1, float(p.get("height", 50)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, auto_support=auto_support
        )
    if t == "chalice":
        return primitives.chalice(
            max(0.1, float(p.get("radius", 25)) - wt),
            max(0.1, float(p.get("stem_radius", 5)) - wt),
            max(0.1, float(p.get("height", 65)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, auto_support=auto_support
        )
    if t == "hemisphere":
        return primitives.hemisphere(
            max(0.1, float(p.get("radius", 25)) - wt),
            wall_thickness=0.0, hollow=False, auto_support=auto_support
        )
    if t == "egg":
        return primitives.egg(
            max(0.1, float(p.get("radius_max", 22)) - wt),
            max(0.1, float(p.get("height", 50)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, auto_support=auto_support
        )
    if t == "flower":
        return primitives.flower(
            max(0.1, float(p.get("radius", 20)) - wt),
            p.get("petals", 6),
            p.get("petal_depth", 8),
            max(0.1, float(p.get("height", 40)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False, auto_support=auto_support
        )
    if t == "star_prism":
        return primitives.star_prism(
            max(0.1, float(p.get("outer_radius", 22)) - wt),
            max(0.1, float(p.get("inner_radius", 10)) - wt),
            p.get("n_points", 6),
            max(0.1, float(p.get("height", 40)) - 2.0 * wt),
            wall_thickness=0.0, hollow=False
        )
    if t == "twisted_prism":
        return primitives.twisted_prism(
            max(0.1, float(p.get("radius", 22)) - wt),
            p.get("n_sides", 6),
            max(0.1, float(p.get("height", 40)) - 2.0 * wt),
            p.get("twist_angle", 90),
            wall_thickness=0.0, hollow=False
        )
    if t == "twisted_cone":
        rb = float(p.get("radius_base", 22))
        rt = float(p.get("radius_top", 0.0))
        h = float(p.get("height", 40))
        return primitives.twisted_cone(
            max(0.1, rb - wt),
            max(0.0, rt - wt) if rt > wt else 0.0,
            p.get("n_sides", 4),
            max(0.1, h - 2.0 * wt),
            p.get("twist_angle", 90),
            wall_thickness=0.0, hollow=False
        )
    if t == "torus":
        return primitives.torus(
            float(p.get("major_radius", 30)),
            max(0.1, float(p.get("minor_radius", 8)) - wt)
        )
    if t == "ellipsoid":
        return primitives.ellipsoid(
            max(0.1, float(p.get("radius_x", 30)) - wt),
            max(0.1, float(p.get("radius_y", 20)) - wt),
            max(0.1, float(p.get("radius_z", 15)) - wt)
        )
    if t == "icosahedron":
        return primitives.icosahedron(
            max(0.1, float(p.get("radius", 20)) - wt),
            wall_thickness=0.0, hollow=False
        )

    if t == "assembly":
        return _build_inner_assembly(p, shell_thickness)
    return None


def preview_part(part_spec: dict) -> trimesh.Trimesh:
    """Malla de una única pieza SIN transform ni combinar con otras — para
    previsualización interactiva en el visor (mover/rotar/escalar en el
    cliente) antes de resolver el ensamblaje completo. El transform vive en
    Three.js (Object3D), no en la geometría: por eso se ignora aquí incluso
    si part_spec lo trae."""
    verts, faces = _build_base(part_spec)
    return to_trimesh(verts, faces)


# ── Vista previa rápida de ops (sin gate, sin reintentos) ─────────────────────

# Techos de resolución/densidad para la vista previa: bastante más bajos que
# los valores por defecto de la UI (tpms resolution=90, texture resolution=128,
# voronoi n_cells=40, organic density=160) para que el patrón se vea en menos
# de 1-2s en vez de los varios segundos (a veces >20s con TPMS de alta
# resolución sobre ensamblajes grandes) que tarda una generación completa.
# lattice no tiene un parámetro de "resolución" propio — su coste ya depende
# solo de cell_size/bbox, así que se agranda cell_size como proxy equivalente.
_PREVIEW_TPMS_RESOLUTION = 32
_PREVIEW_TEXTURE_RESOLUTION = 48
_PREVIEW_VORONOI_N_CELLS = 16
_PREVIEW_ORGANIC_DENSITY = 60
_PREVIEW_LATTICE_MIN_CELL = 10.0


def _fast_preview_spec(spec: dict) -> dict:
    """Copia el spec con los parámetros de resolución/densidad de cada op
    recortados a los techos de arriba. No apta para exportar/imprimir —
    la geometría es deliberadamente más basta que la de una generación real."""
    fast = copy.deepcopy(spec)
    for op in fast.get("ops", []):
        t = op.get("type", "").lower()
        p = op.setdefault("params", {})
        if t == "tpms":
            p["resolution"] = min(int(p.get("resolution", 90)), _PREVIEW_TPMS_RESOLUTION)
        elif t == "lattice":
            p["cell_size"] = max(float(p.get("cell_size", 8.0)), _PREVIEW_LATTICE_MIN_CELL)
        elif t == "voronoi":
            p["n_cells"] = min(int(p.get("n_cells", 40)), _PREVIEW_VORONOI_N_CELLS)
        elif t == "organic":
            p["density"] = min(int(p.get("density", 160)), _PREVIEW_ORGANIC_DENSITY)
            p["max_tries"] = 1
        elif t == "texture":
            p["resolution"] = min(int(p.get("resolution", 128)), _PREVIEW_TEXTURE_RESOLUTION)
    return fast


def preview_ops(spec: dict, base_override=None) -> trimesh.Trimesh:
    """Vista previa rápida del spec completo (base + ops) con resolución
    recortada, SIN gate FDM ni reintentos de auto-corrección — para que el
    usuario vea el patrón encima de la base e itere parámetros sin esperar
    una generación completa en cada cambio. El resultado nunca se guarda en
    sesión ni se ofrece para exportar: solo 'Generar' produce una malla
    validada para export/impresión.
    """
    return resolve(_fast_preview_spec(spec), base_override=base_override)


def _bbox_of(mesh: trimesh.Trimesh) -> dict:
    if mesh is None or len(mesh.vertices) == 0:
        return {"xmin": -10.0, "ymin": -10.0, "zmin": 0.0, "xmax": 10.0, "ymax": 10.0, "zmax": 20.0}
    b = mesh.bounds
    if b is None:
        return {"xmin": -10.0, "ymin": -10.0, "zmin": 0.0, "xmax": 10.0, "ymax": 10.0, "zmax": 20.0}
    return {
        "xmin": float(b[0][0]), "ymin": float(b[0][1]), "zmin": float(b[0][2]),
        "xmax": float(b[1][0]), "ymax": float(b[1][1]), "zmax": float(b[1][2]),
    }


_LAST_ORGANIC_GATE: dict = {}

# Avisos de ajustes silenciosos de cell_size/resolución/n_cells que los
# generadores de tpms/lattice/voronoi aplican cuando el bbox (p. ej. tras
# redimensionar el objeto) excede los topes de rendimiento — ver
# engine/grid_utils.py, engine/lattice.py::_capped_cell_size y
# engine/voronoi3d.py. Antes morían en un print() de servidor, invisibles
# para quien generó la pieza; ahora se acumulan aquí por resolve() para que
# api_generate() los adjunte a la respuesta.
_LAST_PATTERN_WARNINGS: list[str] = []


def get_last_pattern_warnings() -> list[str]:
    """Copia de los avisos de la última resolve(). Ver _LAST_PATTERN_WARNINGS."""
    return list(_LAST_PATTERN_WARNINGS)


# ── Generadores de patrón ─────────────────────────────────────────────────────

def _gen_pattern(op_type: str, bbox: dict, params: dict, mesh: trimesh.Trimesh | None = None):
    params = dict(params)
    infill_percent = float(params.get("infill_percent", 0.0))
    if infill_percent > 0.0:
        import math
        p_frac = infill_percent / 100.0
        if op_type == "tpms":
            cell_size = float(params.get("cell_size", 6.0))
            wall = cell_size * p_frac / 3.0
            params["wall_thickness"] = max(0.4, min(wall, cell_size * 0.4))
        elif op_type == "lattice":
            kind = params.get("kind", "bcc").lower()
            cell_size = float(params.get("cell_size", 8.0))
            if kind == "honeycomb":
                wall = cell_size * 0.866 * p_frac
                params["wall_thickness"] = max(0.4, min(wall, cell_size * 0.4))
            else:
                if kind == "octet":
                    factor = 0.325
                elif kind == "diamond":
                    factor = 0.60
                else:  # bcc
                    factor = 0.43
                strut = cell_size * factor * math.sqrt(p_frac)
                params["strut_diameter"] = max(0.6, min(strut, cell_size * 0.4))
        elif op_type == "voronoi":
            n_cells = int(params.get("n_cells", 40))
            Lx = bbox['xmax'] - bbox['xmin']
            Ly = bbox['ymax'] - bbox['ymin']
            Lz = bbox['zmax'] - bbox['zmin']
            V_bbox = Lx * Ly * Lz
            L = (V_bbox / max(1, n_cells)) ** (1.0 / 3.0)
            strut = L * 0.46 * math.sqrt(p_frac)
            params["strut_diameter"] = max(0.6, min(strut, L * 0.4))

    if op_type == "organic":
        verts, faces, gate = organic_texture.generate_organic_perforation(mesh, bbox, params)
        _LAST_ORGANIC_GATE["gate"] = gate  # expuesto para progreso/logging
        return verts, faces
    if op_type == "tpms":
        verts, faces, warning = tpms.generate_tpms(
            params.get("pattern", "gyroid"), bbox,
            float(params.get("cell_size", 6.0)),
            float(params.get("wall_thickness", 1.2)),
            int(params.get("resolution", 60)),
            density_gradient=float(params.get("density_gradient", 0.0)),
            params=params,
        )
        if warning:
            _LAST_PATTERN_WARNINGS.append(f"tpms: {warning}")
        return verts, faces
    if op_type == "lattice":
        kind = params.get("kind", "bcc").lower()
        cell = float(params.get("cell_size", 8.0))
        resolution = min(45, int(params.get("resolution", 45)))
        density_gradient = float(params.get("density_gradient", 0.0))
        if kind == "octet":
            verts, faces, warning = lattice.generate_octet_lattice(
                bbox, cell, float(params.get("strut_diameter", 1.5)), density_gradient=density_gradient)
        elif kind == "diamond":
            verts, faces, warning = lattice.generate_diamond_lattice(
                bbox, cell, float(params.get("strut_diameter", 1.5)), resolution, density_gradient=density_gradient)
        elif kind == "honeycomb":
            verts, faces, warning = lattice.generate_honeycomb_lattice(
                bbox, cell, float(params.get("wall_thickness", 1.2)), resolution, density_gradient=density_gradient)
        elif kind == "kelvin":
            verts, faces, warning = lattice.generate_kelvin_lattice(
                bbox, cell, float(params.get("strut_diameter", 1.5)), resolution, density_gradient=density_gradient)
        elif kind == "kagome":
            verts, faces, warning = lattice.generate_kagome_lattice(
                bbox, cell, float(params.get("strut_diameter", 1.5)), resolution, density_gradient=density_gradient)
        elif kind == "girih":
            verts, faces, warning = lattice.generate_girih_lattice(
                bbox, cell, float(params.get("wall_thickness", 1.2)), resolution, density_gradient=density_gradient)
        else:
            verts, faces, warning = lattice.generate_bcc_lattice(
                bbox, cell, float(params.get("strut_diameter", 1.5)), density_gradient=density_gradient)
        if warning:
            _LAST_PATTERN_WARNINGS.append(f"lattice ({kind}): {warning}")
        return verts, faces
    if op_type == "voronoi":
        mode = params.get("mode", "standard").lower()
        kind = params.get("kind", "standard").lower()
        if mode == "spiral" or kind == "spiral":
            verts, faces, warning = voronoi3d.generate_spiral_voronoi_lattice(
                bbox, int(params.get("n_cells", 40)),
                float(params.get("strut_diameter", 1.5)),
                int(params.get("seed", 42)),
                density_gradient=float(params.get("density_gradient", 0.0)),
                twist_turns=float(params.get("twist_turns", 1.5)),
            )
        else:
            verts, faces, warning = voronoi3d.generate_voronoi_lattice(
                bbox, int(params.get("n_cells", 40)),
                float(params.get("strut_diameter", 1.5)),
                int(params.get("seed", 42)),
                density_gradient=float(params.get("density_gradient", 0.0)),
            )
        if warning:
            _LAST_PATTERN_WARNINGS.append(f"voronoi: {warning}")
        return verts, faces
    raise ValueError(f"Tipo de operación desconocido: {op_type}")


def _create_pin(cx, cy, z, r_neck, theta):
    import trimesh
    import numpy as np
    p = trimesh.creation.cylinder(radius=1.2, height=3.0, sections=12)
    p.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [0, 1, 0]))
    p.apply_transform(trimesh.transformations.rotation_matrix(theta, [0, 0, 1]))
    p.apply_translation([cx + r_neck * np.cos(theta), cy + r_neck * np.sin(theta), z])
    return p


def _cylinder_between(p1, p2, radius, sections=12):
    import trimesh
    import numpy as np
    d = p2 - p1
    height = np.linalg.norm(d)
    if height < 1e-4:
        return None
    cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    
    mid = p1 + d / 2.0
    z_axis = np.array([0.0, 0.0, 1.0])
    dir_vec = d / height
    
    v = np.cross(z_axis, dir_vec)
    c = np.dot(z_axis, dir_vec)
    
    if np.linalg.norm(v) < 1e-5:
        if c < 0:
            cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    else:
        s = np.linalg.norm(v)
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        r_matrix = np.eye(4)
        r_matrix[:3, :3] = np.eye(3) + vx + (vx @ vx) * ((1 - c) / (s ** 2))
        cyl.apply_transform(r_matrix)
        
    cyl.apply_translation(mid)
    return cyl


def _build_edge_cage(mesh: trimesh.Trimesh, radius: float = 1.8) -> manifold3d.Manifold | None:
    import trimesh
    import numpy as np
    from engine import boolean_ops
    if len(mesh.faces) == 0:
        return None
        
    edges = []
    try:
        outline_edges = mesh.outline().edges
        if len(outline_edges) > 0:
            edges.extend(outline_edges)
    except Exception:
        pass
        
    try:
        adj = mesh.face_adjacency
        normals = mesh.face_normals
        dots = np.sum(normals[adj[:, 0]] * normals[adj[:, 1]], axis=1)
        sharp_mask = dots < 0.9
        if np.any(sharp_mask):
            sharp_edges = mesh.face_adjacency_edges[sharp_mask]
            edges.extend(sharp_edges)
    except Exception:
        pass
        
    if not edges:
        return None
        
    unique_edges = []
    seen = set()
    for u, v in edges:
        edge_key = (min(u, v), max(u, v))
        if edge_key not in seen:
            seen.add(edge_key)
            unique_edges.append((u, v))
            
    manifolds = []
    # Límite de 120 aristas para mantener buena velocidad
    for u, v in unique_edges[:120]:
        p1 = mesh.vertices[u]
        p2 = mesh.vertices[v]
        cyl = _cylinder_between(p1, p2, radius)
        if cyl is not None:
            manifolds.append(boolean_ops.to_manifold(cyl.vertices, cyl.faces, repair=True))
            
    if not manifolds:
        return None
        
    import manifold3d
    cage = manifold3d.Manifold.batch_boolean(manifolds, manifold3d.OpType.Add)
    return cage


def _generate_phyllotaxis_points(n_points: int, c: float) -> list[tuple[float, float]]:
    import numpy as np
    points = []
    golden_angle = 137.5 * np.pi / 180.0
    for i in range(1, n_points + 1):
        r = c * np.sqrt(i)
        theta = i * golden_angle
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        points.append((x, y))
    return points


def _apply_phyllotaxis(mesh: trimesh.Trimesh, params: dict, return_positive: bool = False) -> trimesh.Trimesh:
    import numpy as np
    import trimesh
    from engine import boolean_ops
    
    n_points = min(300, max(10, int(params.get("n_points", 120))))
    c = float(params.get("spacing", 4.0))
    r_tool = float(params.get("radius", 2.0))
    mode = params.get("mode", "perforation") # "perforation", "relief_out", "relief_in"
    face = params.get("face", "front") # "front", "back", "left", "right", "top", "bottom", "sides", "all"
    wall = float(params.get("wall_thickness", 2.5))
    
    bbox = _bbox_of(mesh)
    cx = (bbox["xmin"] + bbox["xmax"]) / 2.0
    cy = (bbox["ymin"] + bbox["ymax"]) / 2.0
    cz = (bbox["zmin"] + bbox["zmax"]) / 2.0
    
    directions = []
    if face == "front" or face == "all" or face == "sides":
        directions.append(("front", [0, 1, 0], (cx, bbox["ymax"], cz)))
    if face == "back" or face == "all" or face == "sides":
        directions.append(("back", [0, -1, 0], (cx, bbox["ymin"], cz)))
    if face == "right" or face == "all" or face == "sides":
        directions.append(("right", [1, 0, 0], (bbox["xmax"], cy, cz)))
    if face == "left" or face == "all" or face == "sides":
        directions.append(("left", [-1, 0, 0], (bbox["xmin"], cy, cz)))
    if face == "top" or face == "all":
        directions.append(("top", [0, 0, 1], (cx, cy, bbox["zmax"])))
    if face == "bottom" or face == "all":
        directions.append(("bottom", [0, 0, -1], (cx, cy, bbox["zmin"])))
        
    pts_2d = _generate_phyllotaxis_points(n_points, c)
    tool_manifolds = []
    
    for f_name, normal, center in directions:
        for dx, dy in pts_2d:
            px = center[0] + dx
            py = center[1]
            pz = center[2] + dy
            
            if f_name in ("left", "right"):
                px = center[0]
                py = center[1] + dx
                pz = center[2] + dy
            elif f_name in ("top", "bottom"):
                px = center[0] + dx
                py = center[1] + dy
                pz = center[2]
                
            if mode == "perforation":
                h_cyl = wall + 4.0
                cyl = trimesh.creation.cylinder(radius=r_tool, height=h_cyl, sections=12)
                if f_name in ("front", "back"):
                    cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [1, 0, 0]))
                    offset = -normal[1] * (h_cyl / 2.0 - 2.0)
                    py += offset
                elif f_name in ("left", "right"):
                    cyl.apply_transform(trimesh.transformations.rotation_matrix(np.pi/2, [0, 1, 0]))
                    offset = -normal[0] * (h_cyl / 2.0 - 2.0)
                    px += offset
                else:
                    offset = -normal[2] * (h_cyl / 2.0 - 2.0)
                    pz += offset
                    
                cyl.apply_translation([px, py, pz])
                tool_manifolds.append(boolean_ops.to_manifold(cyl.vertices, cyl.faces, repair=True))
                
            else:
                sph = trimesh.creation.icosphere(subdivisions=2, radius=r_tool)
                sign = 1.0 if mode == "relief_out" else -1.0
                px += normal[0] * r_tool * sign * 0.3
                py += normal[1] * r_tool * sign * 0.3
                pz += normal[2] * r_tool * sign * 0.3
                
                sph.apply_translation([px, py, pz])
                tool_manifolds.append(boolean_ops.to_manifold(sph.vertices, sph.faces, repair=True))
                
    if not tool_manifolds:
        return mesh
        
    import manifold3d
    tools = manifold3d.Manifold.batch_boolean(tool_manifolds, manifold3d.OpType.Add)
        
    try:
        m_mesh = boolean_ops.to_manifold(mesh.vertices, mesh.faces, repair=True)
        if return_positive and mode in ("perforation", "relief_in"):
            m_res = m_mesh ^ tools
        elif mode in ("perforation", "relief_in"):
            m_res = m_mesh - tools
        else:
            m_res = m_mesh + tools
        return to_trimesh(*boolean_ops.from_manifold(m_res))
    except Exception as e:
        print(f"Error applying phyllotaxis: {e}")
        return mesh


# ── Resolución del pipeline ───────────────────────────────────────────────────

def _get_analytical_sdf(base_spec: dict):
    """Devuelve una función vectorized de SDF analítico para la forma base,
    acelerando la generación de Voronoi Piel y evitando raycasting lento."""
    t = base_spec.get("type", "").lower()
    p = base_spec.get("params", {}) or {}
    
    if t == "box":
        width = float(p.get("width", 40))
        depth = float(p.get("depth", 40))
        height = float(p.get("height", 40))
        def sdf(pts):
            d = np.abs(pts) - np.array([width/2.0, depth/2.0, height/2.0])
            outside = np.linalg.norm(np.maximum(d, 0.0), axis=1)
            inside = np.minimum(np.max(d, axis=1), 0.0)
            return outside + inside
        return sdf
        
    if t == "sphere":
        radius = float(p.get("radius", 20))
        def sdf(pts):
            return np.linalg.norm(pts, axis=1) - radius
        return sdf
        
    if t == "cylinder":
        r = float(p.get("radius", 18))
        h = float(p.get("height", 40))
        def sdf(pts):
            d_xy = np.linalg.norm(pts[:, :2], axis=1) - r
            d_z = np.abs(pts[:, 2]) - h/2.0
            dx = np.maximum(d_xy, 0.0)
            dy = np.maximum(d_z, 0.0)
            outside = np.sqrt(dx**2 + dy**2)
            inside = np.minimum(np.maximum(d_xy, d_z), 0.0)
            return outside + inside
        return sdf
        
    if t == "cone":
        rb = float(p.get("radius_base", 20))
        rt = float(p.get("radius_top", 0.0))
        h = float(p.get("height", 40))
        def sdf(pts):
            z = pts[:, 2]
            z_norm = (z - (-h/2.0)) / h
            z_norm_clamped = np.clip(z_norm, 0.0, 1.0)
            r_z = rb + (rt - rb) * z_norm_clamped
            d_radial = np.linalg.norm(pts[:, :2], axis=1) - r_z
            d_axial = np.abs(z) - h/2.0
            dx = np.maximum(d_radial, 0.0)
            dy = np.maximum(d_axial, 0.0)
            outside = np.sqrt(dx**2 + dy**2)
            inside = np.minimum(np.maximum(d_radial, d_axial), 0.0)
            return outside + inside
        return sdf
        
    if t == "torus":
        R = float(p.get("major_radius", 30))
        r = float(p.get("minor_radius", 8))
        def sdf(pts):
            q_x = np.linalg.norm(pts[:, :2], axis=1) - R
            q_y = pts[:, 2]
            return np.sqrt(q_x**2 + q_y**2) - r
        return sdf
        
    if t == "ellipsoid":
        rx = float(p.get("radius_x", 30))
        ry = float(p.get("radius_y", 20))
        rz = float(p.get("radius_z", 15))
        def sdf(pts):
            k0 = np.linalg.norm(pts / np.array([rx, ry, rz]), axis=1)
            k1 = np.linalg.norm(pts / np.array([rx**2, ry**2, rz**2]), axis=1)
            return k0 * (k0 - 1.0) / k1
        return sdf
        
    if t == "hemisphere":
        R = float(p.get("radius", 25))
        def sdf(pts):
            d_sphere = np.linalg.norm(pts, axis=1) - R
            d_plane = -pts[:, 2] - R/2.0
            return np.maximum(d_sphere, d_plane)
        return sdf
        
    return None


def resolve(spec: dict, base_override=None,
            progress: Callable[[float, str], None] | None = None) -> trimesh.Trimesh:
    """Resuelve un spec completo a un trimesh.Trimesh validado.

    base_override: (verts, faces) para usar un STL subido como base.
    progress: callback opcional (fraccion 0-1, mensaje) para WS.
    """
    def report(frac: float, msg: str) -> None:
        if progress:
            progress(frac, msg)

    _LAST_PATTERN_WARNINGS.clear()
    report(0.05, "Construyendo forma base…")
    if base_override is not None:
        verts, faces = base_override
    else:
        verts, faces = _build_base(spec.get("base", {"type": "box"}))
    mesh = to_trimesh(verts, faces)
    base_mesh = mesh.copy()
    
    # Obtener SDF analítico si no hay override (STL subido)
    base_spec = spec.get("base", {"type": "box"})
    analytical_sdf = _get_analytical_sdf(base_spec) if base_override is None else None

    lamp_spec = spec.get("lamp") or {}
    _export_part_early = lamp_spec.get("export_part", "all")
    _return_positive = (_export_part_early == "positive")

    ops = spec.get("ops", [])
    for i, op in enumerate(ops):
        frac = 0.1 + 0.8 * (i / max(1, len(ops)))
        op_type = op.get("type", "").lower()
        if op_type == "organic":
            default_mode = "shell_open"
        elif op_type == "voronoi_skin":
            default_mode = "frame"
        else:
            default_mode = "infill"
        mode = op.get("mode", default_mode)
        report(frac, f"Operación {i + 1}/{len(ops)}: {op_type} ({mode})…")

        if op_type == "texture":
            # Desplazamiento de vértices — no usa boolean ops
            mesh = textures.apply_texture_op(mesh, op.get("params", {}))
            continue

        if op_type == "voronoi_skin":
            # Genera directamente la malla final (SDF + marching cubes) —
            # como 'texture', no un patrón para combinar con boolean_ops.
            # mode: "frame" (cáscara perforada) | "carve" (grabado parcial).
            verts, faces = voronoi_skin.generate_voronoi_skin(
                mesh, _bbox_of(mesh), op.get("params", {}), mode=mode,
                analytical_sdf=analytical_sdf, return_positive=_return_positive)
            mesh = to_trimesh(verts, faces)
            continue

        if op_type == "phyllotaxis":
            base_params = spec.get("base", {}).get("params", {})
            wall = float(base_params.get("wall_thickness", 2.5))
            op_params = op.get("params", {})
            op_params["wall_thickness"] = wall
            mesh = _apply_phyllotaxis(mesh, op_params, return_positive=_return_positive)
            continue

        warnings_before = len(_LAST_PATTERN_WARNINGS)
        pv, pf = _gen_pattern(op_type, _bbox_of(mesh), op.get("params", {}), mesh=mesh)
        if op_type == "organic" and _LAST_ORGANIC_GATE.get("gate"):
            g = _LAST_ORGANIC_GATE["gate"]
            report(frac, f"organic: gate FDM {g['verdict']} "
                         f"(vena={g['vein_mm']:.2f}mm, puente={g['bridge_mm']:.1f}mm, "
                         f"{g['n']} perforaciones)")
        for w in _LAST_PATTERN_WARNINGS[warnings_before:]:
            report(frac, f"Op {i + 1}/{len(ops)}: {w}")
        op_params = op.get("params", {})
        if mode == "shell_negative":
            # shell_negative uses its own shell_wall param, decoupled from pattern params
            shell_thickness = float(op_params.get("shell_wall", op_params.get("shell_thickness",
                                    op_params.get("wall", op_params.get("wall_thickness", 2.0)))))
        else:
            shell_thickness = float(op_params.get("shell_thickness",
                                    op_params.get("wall", op_params.get("wall_thickness", 2.0))))
        pattern_thickness = float(op_params.get("pattern_thickness", 0.0))
        
        # Calcular mallas internas óptimas si es paramétrico
        if base_override is None:
            inner_res = _build_inner_base(base_spec, shell_thickness)
            inner_mesh_pass = inner_res if inner_res is not None else None
            
            if pattern_thickness > 0:
                core_res = _build_inner_base(base_spec, shell_thickness + pattern_thickness)
                core_mesh_pass = core_res if core_res is not None else None
            else:
                core_mesh_pass = None
                
            tex_thickness = min(1.5, float(shell_thickness))
            tex_res = _build_inner_base(base_spec, tex_thickness)
            tex_mesh_pass = tex_res if tex_res is not None else None
        else:
            inner_mesh_pass = None
            core_mesh_pass = None
            tex_mesh_pass = None
            
        boundaries = bool(op_params.get("boundaries", False)) or (op_params.get("voronoi_type") == "boundaries")

        rv, rf = boolean_ops.apply_mode(
            (mesh.vertices, mesh.faces), (pv, pf), mode,
            shell_thickness=shell_thickness,
            pattern_thickness=pattern_thickness,
            inner_mesh=inner_mesh_pass,
            core_mesh=core_mesh_pass,
            tex_mesh=tex_mesh_pass,
            boundaries=boundaries,
            return_positive=_return_positive,
        )
        mesh = to_trimesh(rv, rf)

    # ── Refuerzo de aristas y Limpieza de islas ──────────────────────────────
    base_spec = spec.get("base") or {}
    reinforce_edges = bool(base_spec.get("reinforce_edges", False))
    clean_islands = bool(base_spec.get("clean_islands", False))
    edge_r = float(base_spec.get("edge_radius", 1.8))

    if reinforce_edges:
        report(0.83, "Reforzando aristas vivas para estabilidad estructural…")
        cage_manifold = _build_edge_cage(base_mesh, radius=edge_r)
        if cage_manifold is not None:
            try:
                m_mesh = boolean_ops.to_manifold(mesh.vertices, mesh.faces, repair=True)
                m_combined = m_mesh + cage_manifold
                mesh = to_trimesh(*boolean_ops.from_manifold(m_combined))
            except Exception as e:
                print(f"Warning: falló la unión de la jaula de aristas: {e}")

    if clean_islands and not _return_positive:
        report(0.85, "Eliminando piezas sueltas (islas flotantes)…")
        try:
            split_meshes = mesh.split(only_watertight=False)
            if len(split_meshes) > 1:
                mesh = max(split_meshes, key=lambda m: len(m.vertices))
        except Exception as e:
            print(f"Warning: falló la limpieza de islas: {e}")

    # ── Fase Lámpara: Luz, Conexiones y Particionado de Base ─────────────────
    if not _return_positive:
        report(0.88, "Procesando estructura interna y uniones de lámpara…")
        bbox = _bbox_of(mesh)
        mesh = lamp.apply_lamp_features(mesh, spec, bbox)

    report(0.92, "Validando y reparando malla…")
    mesh = validate_and_fix(mesh)
    report(1.0, "Listo.")
    return mesh


# ── Gate FDM con auto-corrección ──────────────────────────────────────────────

# Ops cuyo espesor (vena) se controla con un parámetro directo y ajustable.
# 'organic' se autocorrige internamente (ver organic_texture.py); 'texture' no
# controla espesor de pared, solo desplaza vértices.
_THICKNESS_PARAM_BY_OP = {"tpms": "wall_thickness", "lattice": "strut_diameter",
                          "voronoi": "strut_diameter", "voronoi_skin": "wall_thickness"}


def _thickness_key_for_op(op: dict) -> str | None:
    """Como _THICKNESS_PARAM_BY_OP, pero 'lattice' no es uniforme: honeycomb
    se define con wall_thickness (celdas hexagonales, como TPMS), no
    strut_diameter (bcc/octet/diamond, struts cilíndricos)."""
    op_type = op.get("type", "").lower()
    if op_type == "lattice" and op.get("params", {}).get("kind", "").lower() == "honeycomb":
        return "wall_thickness"
    return _THICKNESS_PARAM_BY_OP.get(op_type)


def _thickness_ceiling_mm(op: dict) -> float | None:
    """Techo absoluto (mm) de espesor de pared/strut para un patrón periódico.

    Pasado ~40% del tamaño de celda, un TPMS/lattice/voronoi_skin deja de
    tener huecos: el "patrón" se vuelve un bloque sólido indistinguible de la
    base, y la textura desaparece por completo en vez de corregirse. Sin este
    techo, el bucle de auto-corrección de resolve_safe() puede llegar a ese
    punto (visto con gyroid y voronoi: la medición de vena mínima da falsos
    FAIL sobre geometría de pared fina muy curvada, y el engorde progresivo
    termina fusionando el patrón entero en una esfera lisa).
    """
    if op.get("type", "").lower() not in ("tpms", "lattice", "voronoi_skin"):
        return None
    cell = float(op.get("params", {}).get("cell_size", 6.0))
    return cell * 0.4


def _bump_thickness(work_spec: dict, deficit: float, original_thickness: dict[int, float]) -> bool:
    """Aumenta el parámetro de espesor de la última op ajustable.

    Para tpms/lattice, nunca supera el techo de _thickness_ceiling_mm()
    (evita que la auto-corrección destruya el patrón al perseguir un FAIL
    que no se puede resolver engordando pared). Para ops sin tamaño de celda
    conocido (voronoi), se permite crecer hasta 4x el valor original —
    suficiente margen para struts realmente finos sin riesgo de fusionar
    todas las celdas en un bloque sólido.
    True si pudo aumentar, False si ya está en el tope o no hay op ajustable.
    """
    for op in reversed(work_spec.get("ops", [])):
        key = _thickness_key_for_op(op)
        if key is None:
            continue
        op.setdefault("params", {})
        base = original_thickness.setdefault(id(op), float(op["params"].get(key, 1.2)))
        current = float(op["params"].get(key, base))
        ceiling = _thickness_ceiling_mm(op)
        cap = ceiling if ceiling is not None else base * 4.0
        if current >= cap:
            return False
        op["params"][key] = min(current + deficit, cap)
        return True
    return False


# Formas base con parámetros wall_thickness/hollow reales (ver primitives.py);
# torus/ellipsoid son siempre macizos (sin vaciado posible); assembly/upload no
# tienen un concepto de pared fiable a este nivel (piezas arbitrarias / STL
# ajeno), así que se excluyen de _texture_known_bound() y siguen midiéndose
# por ray casting como antes (sin regresión respecto al comportamiento previo).
_HOLLOW_CAPABLE_BASES = {"box", "sphere", "cylinder", "cone", "prism", "pyramid", "capsule", "vase",
                         "barrel", "chalice", "hemisphere", "egg", "flower",
                         "star_prism", "twisted_prism", "twisted_cone", "icosahedron"}
_ALWAYS_SOLID_BASES = {"torus", "ellipsoid"}


def _texture_known_bound(base_spec: dict, amplitude: float) -> float | None:
    """Cota de espesor (mm) conocida tras una op 'texture', sin re-medir con
    ray casting: 'texture' no perfora, solo desplaza vértices ±amplitude a lo
    largo de la normal, así que no hay una vena nueva que "descubrir" — el
    ray casting solo encuentra ruido (el rayo golpea un bulto cercano de la
    MISMA textura en vez de la pared opuesta real, igual que con TPMS/lattice/
    voronoi/organic, ver printability.gate). Devuelve:
    - una cota muy alta si la base es maciza (o no admite vaciado, p. ej.
      torus/ellipsoid): no hay pared fina que arriesgar.
    - wall_thickness - 2*amplitude si la base es hueca: caso real y
      legítimamente medible en el que dos bultos opuestos podrían casi tocarse.
    - None si la base es assembly/upload (sin concepto de pared fiable aquí).
    """
    base_type = base_spec.get("type", "").lower()
    params = base_spec.get("params", {}) or {}
    if base_type in _ALWAYS_SOLID_BASES:
        return 1e6
    if base_type in _HOLLOW_CAPABLE_BASES:
        if not params.get("hollow", False):
            return 1e6
        wall = float(params.get("wall_thickness", 2.0))
        return max(0.0, wall - 2.0 * amplitude)
    return None


def _known_min_thickness(work_spec: dict) -> float | None:
    """Grosor de pared/strut/vena (mm) conocido por diseño, si el spec tiene
    alguna op periódica (tpms/lattice/voronoi), orgánica (organic) o de
    superficie (texture).

    Para tpms/lattice/voronoi el grosor real ya es el parámetro directo usado
    para generar la geometría. Para 'organic', reutiliza la vena que su propio
    gate interno ya calculó sobre el patrón vectorial 2D (ver
    organic_texture.fdm_gate) — igual de fiable que un parámetro directo, y
    más preciso que remedir en 3D. Para 'texture', ver _texture_known_bound().
    En todos los casos evita re-medir con ray casting, que es poco fiable
    sobre láminas de alta curvatura o superficies con relieve fino (ver
    printability.gate). None si el spec no tiene ninguna op de este tipo (deja
    que gate() mida por ray casting, único método disponible para formas base
    sueltas sin ops, o assembly/upload con 'texture').
    """
    known = None
    for op in work_spec.get("ops", []):
        op_type = op.get("type", "").lower()
        if op_type == "organic":
            og = _LAST_ORGANIC_GATE.get("gate")
            if og and og.get("vein_mm") is not None:
                t = float(og["vein_mm"])
                known = t if known is None else min(known, t)
            continue
        if op_type == "texture":
            amp = float(op.get("params", {}).get("amplitude", 1.5))
            t = _texture_known_bound(work_spec.get("base", {}), amp)
            if t is not None:
                known = t if known is None else min(known, t)
            continue
        key = _thickness_key_for_op(op)
        if key is None:
            continue
        t = float(op.get("params", {}).get(key, 1.2))
        known = t if known is None else min(known, t)
    return known


def _texture_infeasibility_reason(spec: dict, vein_min_mm: float) -> str | None:
    """Motivo (str) si el spec tiene una op 'texture' cuya cota conocida
    (_texture_known_bound) ya predice una vena por debajo del mínimo
    imprimible, o None si es viable.

    A diferencia de tpms/lattice/voronoi (se pueden engordar) u organic (se
    autocorrige internamente probando más inset), 'texture' no tiene ningún
    parámetro que resolve_safe() pueda ajustar — _bump_thickness() no la
    reconoce (no está en _THICKNESS_PARAM_BY_OP). Generar la malla completa
    (subdivisión + desplazamiento + gate) solo para descubrir el mismo FAIL
    después es trabajo desperdiciado sobre una configuración que ya se puede
    saber inviable antes de tocar el pipeline: se calcula aquí, sin generar
    nada, y el llamador rechaza la petición de inmediato.
    """
    base_spec = spec.get("base", {})
    for op in spec.get("ops", []):
        if op.get("type", "").lower() != "texture":
            continue
        amp = float(op.get("params", {}).get("amplitude", 1.5))
        bound = _texture_known_bound(base_spec, amp)
        if bound is not None and bound < vein_min_mm:
            wall = float(base_spec.get("params", {}).get("wall_thickness", 2.0))
            return (
                f"Configuración no imprimible: 'texture' con amplitude={amp:g}mm sobre una "
                f"base hueca de wall_thickness={wall:g}mm dejaría una vena de {bound:.2f}mm "
                f"(mínimo {vein_min_mm:g}mm). Baja la amplitude o sube el wall_thickness de la base."
            )
    return None


def resolve_safe(spec: dict, base_override=None,
                  progress: Callable[[float, str], None] | None = None,
                  gate_config: printability.GateConfig | None = None,
                  max_tries: int = 6) -> tuple[trimesh.Trimesh, dict]:
    """Como resolve(), pero verifica imprimibilidad FDM tras generar y reintenta
    con paredes/struts más gruesos si el gate falla, en vez de entregar en
    silencio una malla no imprimible.

    Nunca lanza por causa del gate DESPUÉS de generar: devuelve siempre
    (mesh, gate_result) para que el llamador decida (mostrar en el visor con
    aviso, bloquear export/impresión). Si el fallo es por no caber en la cama,
    no se reintenta (no es autocorregible sin cambiar el diseño del usuario).

    Excepción: si la configuración ya es inviable ANTES de generar (ver
    _texture_infeasibility_reason) y no hay forma de autocorregirla, lanza
    ValueError de inmediato en vez de gastar tiempo generando una malla que
    solo confirmaría el mismo FAIL — el llamador debe tratarlo como una
    petición inválida, no como un veredicto de gate.
    """
    cfg = gate_config or printability.GateConfig()
    infeasible = _texture_infeasibility_reason(spec, cfg.vein_min_mm)
    if infeasible:
        raise ValueError(infeasible)
    work_spec = copy.deepcopy(spec)
    mesh = None
    gate_result: dict = {}
    original_thickness: dict[int, float] = {}
    for _ in range(max_tries):
        mesh = resolve(work_spec, base_override=base_override, progress=progress)
        known_vein = _known_min_thickness(work_spec)
        gate_result = printability.gate(mesh, cfg, known_vein_mm=known_vein)
        if gate_result["verdict"] != "FAIL":
            break
        if not gate_result["bed_fit"]["fits"]:
            break
        vein = gate_result["vein_mm"] or 0.0
        deficit = max(0.1, (cfg.vein_min_mm - vein) / 2 + 0.05)
        if not _bump_thickness(work_spec, deficit, original_thickness):
            break
    return mesh, gate_result
