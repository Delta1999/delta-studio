"""Op 'organic' — perforaciones orgánicas (Voronoi/flow) proyectadas radialmente
sobre la superficie de la pieza, con gate FDM de auto-corrección.

Portado del skill de usuario ~/.claude/skills/organic-texture-to-cad/ (gen_pattern.py +
fdm_gate.py + svg_to_scad.py), nativo en manifold3d en vez de ir vía OpenSCAD subprocess:
más rápido y se integra directo en el pipeline de operaciones de Delta Studio.

Método (igual que el skill): superficie desenrollada (u = arco perimetral, v = altura),
Voronoi periódico en u con relajación de Lloyd, erosión por celda (inset -> vena),
gate FDM (vena mínima vía cKDTree + luz de puente por borde plano), proyección radial
por polígono usando el RADIO REAL de la malla base a cada altura (no solo bbox lineal
cilindro/cono) -> soporta también vase/barrel/chalice.

Uso desde pipeline.py: op_type == "organic", combinar con mode "shell_open" para
perforaciones pasantes, o "surface_texture" para relieve superficial.
"""
from __future__ import annotations

import math

import numpy as np
import manifold3d
from scipy.spatial import Voronoi, cKDTree
import trimesh


# ── Geometría de polígonos convexos (Sutherland-Hodgman) ──────────────────────

def _order_ccw(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


def _clip_halfplane(poly: list[np.ndarray], a: float, b: float, c: float) -> list[np.ndarray]:
    if not poly:
        return poly
    out = []
    n = len(poly)
    for i in range(n):
        cur, nxt = poly[i], poly[(i + 1) % n]
        dc = a * cur[0] + b * cur[1] + c
        dn = a * nxt[0] + b * nxt[1] + c
        if dc <= 0:
            out.append(cur)
        if (dc <= 0) != (dn <= 0):
            t = dc / (dc - dn)
            out.append(cur + t * (nxt - cur))
    return out


def _inset_convex(poly: np.ndarray, d: float) -> np.ndarray | None:
    if d <= 0:
        return poly
    pts = [p.astype(float) for p in poly]
    n = len(poly)
    for i in range(n):
        p0, p1 = poly[i], poly[(i + 1) % n]
        edge = p1 - p0
        L = math.hypot(edge[0], edge[1])
        if L < 1e-9:
            continue
        nx, ny = -edge[1] / L, edge[0] / L  # normal interior (anillo CCW)
        c = (nx * p0[0] + ny * p0[1]) + d
        pts = _clip_halfplane(pts, -nx, -ny, c)
        if not pts:
            return None
    return np.array(pts) if len(pts) >= 3 else None


def _clip_band(poly: np.ndarray, vmin: float, vmax: float) -> np.ndarray | None:
    pts = [p.astype(float) for p in poly]
    pts = _clip_halfplane(pts, 0, -1, vmin)
    if not pts:
        return None
    pts = _clip_halfplane(pts, 0, 1, -vmax)
    return np.array(pts) if len(pts) >= 3 else None


# ── Patrón Voronoi orgánico, periódico en u, relajación de Lloyd ──────────────

def _voronoi_cells(width, height, n_points, seed, relax, inset, rim, density_gradient=0.0):
    rng = np.random.default_rng(seed)
    if density_gradient == 0.0:
        pts = np.column_stack([rng.random(n_points) * width,
                               rim + rng.random(n_points) * (height - 2 * rim)])
    else:
        v = rng.random(n_points)
        p = 2.0 ** density_gradient
        v = v ** p
        pts = np.column_stack([rng.random(n_points) * width,
                               rim + v * (height - 2 * rim)])

    def tiled(P):
        shifts = np.array([[-width, 0], [0, 0], [width, 0]])
        big = np.vstack([P + s for s in shifts])
        return Voronoi(big), len(P)

    for _ in range(relax):
        vor, npc = tiled(pts)
        newp = pts.copy()
        for i in range(npc):
            reg = vor.regions[vor.point_region[npc + i]]
            if not reg or -1 in reg:
                continue
            newp[i] = vor.vertices[reg].mean(axis=0)
        newp[:, 0] = np.mod(newp[:, 0], width)
        newp[:, 1] = np.clip(newp[:, 1], rim, height - rim)
        pts = newp

    vor, npc = tiled(pts)
    cells = []
    for i in range(npc):
        reg = vor.regions[vor.point_region[npc + i]]
        if not reg or -1 in reg:
            continue
        poly = _order_ccw(vor.vertices[reg])
        poly = _clip_band(poly, rim, height - rim)
        if poly is None:
            continue
        poly = _inset_convex(poly, inset)
        if poly is not None:
            cells.append(poly)
    return cells


# ── Gate FDM: vena (cKDTree) + puente (borde plano) ────────────────────────────

def _sample_edges(poly: np.ndarray, spacing: float) -> np.ndarray:
    pts = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        L = float(np.hypot(*(b - a)))
        k = max(1, int(L / spacing))
        for t in np.linspace(0, 1, k, endpoint=False):
            pts.append(a + t * (b - a))
    return np.array(pts) if pts else np.empty((0, 2))


def _min_vein(polys, spacing=0.4):
    all_pts, labels = [], []
    for pid, poly in enumerate(polys):
        s = _sample_edges(poly, spacing)
        all_pts.append(s)
        labels.append(np.full(len(s), pid))
    if not all_pts:
        return None
    P = np.vstack(all_pts)
    lab = np.concatenate(labels)
    tree = cKDTree(P)
    d, idx = tree.query(P, k=min(12, len(P)))
    gmin = np.inf
    for i in range(len(P)):
        for j in range(1, d.shape[1]):
            if lab[idx[i, j]] != lab[i]:
                gmin = min(gmin, float(d[i, j]))
                break
    return gmin if np.isfinite(gmin) else None


def _max_bridge(polys, flat_deg=25.0):
    worst = 0.0
    for poly in polys:
        vc = poly[:, 1].mean()
        n = len(poly)
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
            if dx < 1e-9:
                continue
            ang = math.degrees(math.atan2(dy, dx))
            mid_v = (a[1] + b[1]) / 2
            if ang <= flat_deg and mid_v >= vc:
                worst = max(worst, dx)
    return worst


def fdm_gate(polys, vein_min=1.2, bridge_max=20.0):
    """Veredicto PASS/WARN/FAIL sobre el patrón vectorial, antes de generar malla."""
    vein = _min_vein(polys)
    bridge = _max_bridge(polys)
    verdict = "PASS"
    if vein is None or vein < vein_min:
        verdict = "FAIL"
    elif bridge > bridge_max:
        verdict = "WARN"
    return {"verdict": verdict, "vein_mm": vein, "bridge_mm": bridge, "n": len(polys)}


# ── Radio real de la malla base a cada altura (soporta vase/barrel/chalice) ───

def _radius_profile(mesh, n_bands: int = 64):
    """Devuelve (z_samples, r_outer, cx, cy) muestreando la malla en bandas de Z."""
    v = mesh.vertices
    zmin, zmax = float(v[:, 2].min()), float(v[:, 2].max())
    cx, cy = float(v[:, 0].mean()), float(v[:, 1].mean())
    zs = np.linspace(zmin, zmax, n_bands)
    r = np.zeros(n_bands)
    band_h = max(1e-6, (zmax - zmin) / n_bands)
    for i, z in enumerate(zs):
        mask = np.abs(v[:, 2] - z) <= band_h
        if not mask.any():
            mask = np.abs(v[:, 2] - z) <= band_h * 3
        if mask.any():
            d = np.hypot(v[mask, 0] - cx, v[mask, 1] - cy)
            r[i] = float(d.max())
        else:
            r[i] = r[i - 1] if i > 0 else 0.0
    return zs, r, cx, cy, zmin, zmax


def _radius_at(zs, r, z):
    return float(np.interp(z, zs, r))


# ── Proyección radial por polígono -> Manifold (hull_points nativo) ───────────

def _project_cutter(poly_uv, width, zs, r, cx, cy, zmin, wall, margin):
    pts = []
    for (u, v) in poly_uv:
        theta = u / width * 2 * math.pi
        z = zmin + v
        ro = _radius_at(zs, r, z)
        ri = ro - wall
        ct, st = math.cos(theta), math.sin(theta)
        pts.append([cx + (ri - margin) * ct, cy + (ri - margin) * st, z])
        pts.append([cx + (ro + margin) * ct, cy + (ro + margin) * st, z])
    return manifold3d.Manifold.hull_points(np.array(pts, dtype=np.float64))


def generate_organic_perforation(mesh, bbox, params: dict):
    """Genera el patrón de perforaciones orgánicas proyectado sobre 'mesh'.

    Params: pattern ("voronoi"), seed, density (n_points), inset (mm, vena~=2*inset),
    rim (mm, banda sólida arriba/abajo), wall (grosor de pared, mm),
    vein_min (mm, defecto 1.2), bridge_max (mm, defecto 20), margin (mm, defecto 1.0),
    max_tries (auto-corrección del inset, defecto 4).

    Devuelve (verts, faces) del cortador unido, listo para boolean_ops (mode
    'shell_open' = perforación pasante). Lanza ValueError si el gate FDM no se
    supera tras los reintentos (evita generar geometría no imprimible).
    """
    seed = int(params.get("seed", 4242))
    inset = float(params.get("inset", 0.9))
    rim_val = float(params.get("rim", 6.0))
    relax = int(params.get("relax", 6))
    wall = float(params.get("wall", params.get("wall_thickness", 2.0)))
    vein_min = float(params.get("vein_min", 1.2))
    bridge_max = float(params.get("bridge_max", 20.0))
    margin = float(params.get("margin", 1.0))
    max_tries = int(params.get("max_tries", 4))
    density_gradient = float(params.get("density_gradient", 0.0))

    zs, r, cx, cy, zmin, zmax = _radius_profile(mesh)
    height = zmax - zmin
    width = 2 * math.pi * float(np.mean(r))  # perímetro medio desenrollado

    density = min(max(5, int(params.get("density", 160))), 600)
    rim = min(rim_val, max(0.0, height * 0.4))

    cur_inset = inset
    gate = None
    cells = []
    for _ in range(max_tries):
        cells = _voronoi_cells(width, height, density, seed, relax, cur_inset, rim, density_gradient=density_gradient)
        gate = fdm_gate(cells, vein_min, bridge_max)
        if gate["verdict"] != "FAIL":
            break
        vein = gate["vein_mm"] or 0.0
        cur_inset += max(0.1, (vein_min - vein) / 2 + 0.05)

    if gate is None or gate["verdict"] == "FAIL":
        raise ValueError(
            f"Gate FDM no superado tras {max_tries} intentos "
            f"(vena={gate and gate['vein_mm']}mm < {vein_min}mm). "
            "Baja 'density' o revisa 'wall'."
        )

    # Batch raycast to project the 2D cell vertices exactly onto the mesh outer surface
    queries = []
    for poly in cells:
        for (u, v) in poly:
            theta = (u / width) * 2 * math.pi
            z = zmin + v
            queries.append((theta, z))
            
    angles = np.array([q[0] for q in queries], dtype=np.float64)
    heights = np.array([q[1] for q in queries], dtype=np.float64)
    
    origins = np.column_stack([np.full(len(angles), cx), np.full(len(angles), cy), heights])
    directions = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))])
    
    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    points, index_ray, index_tri = intersector.intersects_location(origins, directions, multiple_hits=False)
    
    hit_radii = {}
    for idx, ray_idx in enumerate(index_ray):
        hp = points[idx]
        dist = np.hypot(hp[0] - cx, hp[1] - cy)
        hit_radii[ray_idx] = dist

    cutters = []
    k = 0
    for poly in cells:
        pts = []
        for (u, v) in poly:
            theta = (u / width) * 2 * math.pi
            z = zmin + v
            if k in hit_radii:
                ro = hit_radii[k]
            else:
                ro = _radius_at(zs, r, z)
            ri = ro - wall
            ct, st = math.cos(theta), math.sin(theta)
            pts.append([cx + (ri - margin) * ct, cy + (ri - margin) * st, z])
            pts.append([cx + (ro + margin) * ct, cy + (ro + margin) * st, z])
            k += 1
        cutters.append(manifold3d.Manifold.hull_points(np.array(pts, dtype=np.float64)))

    union = manifold3d.Manifold.batch_boolean(cutters, manifold3d.OpType.Add)

    mesh_out = union.to_mesh()
    verts = np.array(mesh_out.vert_properties[:, :3], dtype=np.float32)
    faces = np.array(mesh_out.tri_verts, dtype=np.int32)
    return verts, faces, gate
