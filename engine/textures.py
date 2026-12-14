"""Texturas procedurales y desplazamiento de vértices para Delta Studio.

Portado de textureforge/textures.py + mesh_processor.py.
La op 'texture' desplaza los vértices a lo largo de las normales;
no genera geometría nueva, trabaja directamente sobre la malla existente.
"""
from __future__ import annotations

import numpy as np
import trimesh

try:
    import noise as _noise
    _HAS_NOISE = True
except ImportError:
    _HAS_NOISE = False

TEXTURE_NAMES = [
    "checkerboard", "stripes_vertical", "stripes_horizontal",
    "hex_grid", "triangles", "dots", "chevron",
    "perlin_noise", "voronoi_cells", "wood_grain", "marble",
    "scales", "dunes", "weave_pattern", "knitted",
    "canvas", "herringbone", "brick", "diamond_plate",
    "corrugated", "cobblestone", "swirls", "starry", "waves",
]

PROJECTION_MODES = ["cylindrical", "triplanar", "spherical"]


# ── Generadores de heightmap ──────────────────────────────────────────────────

def generate_heightmap(texture_name: str, size: int = 256, **params) -> np.ndarray:
    """Devuelve array float32 HxW en [0,1]."""
    w = h = size
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    X, Y = np.meshgrid(x, y)
    t = texture_name.lower().strip()

    if t == "checkerboard":
        freq = float(params.get("frequency", 8))
        return (((X * freq).astype(int) + (Y * freq).astype(int)) % 2).astype(np.float32)

    if t == "stripes_vertical":
        freq = float(params.get("frequency", 10))
        return (0.5 + 0.5 * np.sin(2 * np.pi * X * freq)).astype(np.float32)

    if t == "stripes_horizontal":
        freq = float(params.get("frequency", 10))
        return (0.5 + 0.5 * np.sin(2 * np.pi * Y * freq)).astype(np.float32)

    if t == "hex_grid":
        freq = float(params.get("frequency", 10))
        px, py = X * freq, Y * freq * np.sqrt(3.0)
        gx, gy = np.floor(px), np.floor(py)
        dist = np.ones_like(px) * 1e9
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                cx, cy = gx + dx, gy + dy
                cell_x = cx + 0.5 * (cy % 2)
                d = (px - cell_x) ** 2 + (py - cy) ** 2
                dist = np.minimum(dist, d)
        val = np.clip(np.sqrt(dist) / 0.5, 0, 1)
        return (1.0 - val).astype(np.float32)

    if t == "triangles":
        freq = float(params.get("frequency", 10))
        px, py = X * freq, Y * freq * np.sqrt(3.0) / 2.0
        t1 = (px + py / np.sqrt(3.0)) % 1.0
        t2 = (px - py / np.sqrt(3.0)) % 1.0
        t3 = (py * 2.0 / np.sqrt(3.0)) % 1.0
        g = np.minimum(np.minimum(np.abs(t1 - 0.5), np.abs(t2 - 0.5)), np.abs(t3 - 0.5))
        return (1.0 - np.clip(g / 0.12, 0, 1)).astype(np.float32)

    if t == "dots":
        freq = float(params.get("frequency", 10))
        rad = float(params.get("radius", 0.25))
        px = (X * freq) % 1.0 - 0.5
        py = (Y * freq) % 1.0 - 0.5
        d = np.sqrt(px ** 2 + py ** 2)
        return np.where(d < rad, 1.0 - d / rad, 0.0).astype(np.float32)

    if t == "chevron":
        freq = float(params.get("frequency", 8))
        val = 0.5 + 0.5 * np.sin(
            2 * np.pi * (Y * freq + np.abs(X * freq - np.floor(X * freq) - 0.5)))
        return val.astype(np.float32)

    if t == "perlin_noise":
        if not _HAS_NOISE:
            return _fallback_noise(X, Y, params)
        freq = float(params.get("frequency", 4))
        octaves = int(params.get("octaves", 4))
        arr = np.zeros((h, w), dtype=np.float32)
        for r in range(h):
            for c in range(w):
                arr[r, c] = _noise.pnoise2(c / w * freq, r / h * freq, octaves=octaves)
        lo, hi = arr.min(), arr.max()
        return ((arr - lo) / (hi - lo + 1e-6)).astype(np.float32)

    if t == "voronoi_cells":
        freq = float(params.get("frequency", 15))
        px, py = X * freq, Y * freq
        gx, gy = np.floor(px), np.floor(py)
        dist1 = np.ones_like(px) * 1e9
        np.random.seed(42)
        n = int(freq) + 2
        offsets = np.random.rand(n, n, 2) * 0.8 + 0.1
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                cx = (gx + dx).astype(int) % n
                cy = (gy + dy).astype(int) % n
                cell_x = np.floor(px) + dx + offsets[cx, cy, 0]
                cell_y = np.floor(py) + dy + offsets[cx, cy, 1]
                d = (px - cell_x) ** 2 + (py - cell_y) ** 2
                dist1 = np.minimum(dist1, d)
        return np.clip(np.sqrt(dist1), 0, 1).astype(np.float32)

    if t == "wood_grain":
        freq = float(params.get("frequency", 15))
        noise_arr = generate_heightmap("perlin_noise", size, frequency=3, octaves=2)
        r = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2)
        return (0.5 + 0.5 * np.sin(2 * np.pi * (r * freq + 0.1 * noise_arr))).astype(np.float32)

    if t == "marble":
        freq = float(params.get("frequency", 8))
        noise_arr = generate_heightmap("perlin_noise", size, frequency=4, octaves=3)
        return (0.5 + 0.5 * np.sin(X * freq + 1.5 * noise_arr)).astype(np.float32)

    if t == "scales":
        freq = float(params.get("frequency", 12))
        px, py = X * freq, Y * freq
        row = np.floor(py)
        dx = (px + (row % 2) * 0.5) % 1.0 - 0.5
        dy = py % 1.0 - 0.5
        r2 = dx ** 2 + (dy + 0.3) ** 2
        return np.clip(1.0 - r2 * 2.0, 0, 1).astype(np.float32)

    if t == "dunes":
        freq = float(params.get("frequency", 8))
        noise_arr = generate_heightmap("perlin_noise", size, frequency=3, octaves=2)
        val = (Y * freq + noise_arr * 0.3) % 1.0
        return (np.abs(val - 0.5) * 2.0).astype(np.float32)

    if t == "weave_pattern":
        freq = float(params.get("frequency", 12))
        v = (np.abs(np.sin(X * freq * np.pi)) * (1.0 - 0.5 * np.abs(np.sin(Y * freq * np.pi))) +
             0.5 * np.abs(np.sin(Y * freq * np.pi)) * (1.0 - 0.5 * np.abs(np.sin(X * freq * np.pi))))
        return (v * 0.5).astype(np.float32)

    if t == "knitted":
        freq = float(params.get("frequency", 12))
        px, py = X * freq, Y * freq
        return np.clip(
            0.5 + 0.5 * np.sin(2 * np.pi * px) * np.sin(2 * np.pi * py + np.sin(2 * np.pi * px) * 0.5),
            0, 1).astype(np.float32)

    if t == "brick":
        freq = float(params.get("frequency", 8))
        jw = float(params.get("joint_width", 0.05))
        px = X * freq * 2.0
        py = Y * freq
        row = np.floor(py)
        dx = (px + (row % 2) * 0.5) % 1.0
        dy = py % 1.0
        mask = (dx > jw) & (dx < 1.0 - jw) & (dy > jw) & (dy < 1.0 - jw)
        return mask.astype(np.float32)

    if t == "diamond_plate":
        freq = float(params.get("frequency", 8))
        px, py = X * freq, Y * freq
        cx, cy = np.floor(px), np.floor(py)
        dx, dy = px % 1.0 - 0.5, py % 1.0 - 0.5
        rotate = (cx + cy) % 2 == 0
        rx = np.where(rotate, dx + dy, dx - dy) / np.sqrt(2)
        ry = np.where(rotate, dx - dy, -dx - dy) / np.sqrt(2)
        diam = (np.abs(rx) < 0.35) & (np.abs(ry) < 0.1)
        return np.where(diam, 1.0 - np.abs(rx) / 0.35, 0.0).astype(np.float32)

    if t == "cobblestone":
        freq = float(params.get("frequency", 10))
        px, py = X * freq, Y * freq
        gx, gy = np.floor(px), np.floor(py)
        d1 = np.ones_like(px) * 1e9
        d2 = np.ones_like(px) * 1e9
        np.random.seed(42)
        n = int(freq) + 2
        off = np.random.rand(n, n, 2) * 0.8 + 0.1
        for dx in [-1, 0, 1]:
            for dy_v in [-1, 0, 1]:
                cx = (gx + dx).astype(int) % n
                cy = (gy + dy_v).astype(int) % n
                cx2 = np.floor(px) + dx + off[cx, cy, 0]
                cy2 = np.floor(py) + dy_v + off[cx, cy, 1]
                d = (px - cx2) ** 2 + (py - cy2) ** 2
                m = d < d1
                d2 = np.where(m, d1, np.where(d < d2, d, d2))
                d1 = np.where(m, d, d1)
        joint = np.sqrt(d2) - np.sqrt(d1)
        cell_h = np.clip(1.0 - d1 * 2.0, 0, 1)
        return (cell_h * np.clip(joint / 0.15, 0, 1)).astype(np.float32)

    if t == "swirls":
        freq = float(params.get("frequency", 6))
        r = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2)
        theta = np.arctan2(Y - 0.5, X - 0.5)
        return (0.5 + 0.5 * np.sin(2 * np.pi * r * freq - 3.0 * theta)).astype(np.float32)

    if t == "starry":
        freq = float(params.get("frequency", 8))
        px = X * freq
        py = Y * freq
        dx = px % 1.0 - 0.5
        dy = py % 1.0 - 0.5
        return np.clip(1.0 - (np.abs(dx) + np.abs(dy)) * 2.5, 0, 1).astype(np.float32)

    if t == "waves":
        freq = float(params.get("frequency", 10))
        return (0.5 + 0.5 * np.sin(X * freq * np.pi + np.sin(Y * freq * np.pi))).astype(np.float32)

    if t == "corrugated":
        freq = float(params.get("frequency", 10))
        return (0.5 + 0.5 * np.sin(2 * np.pi * X * freq)).astype(np.float32)

    if t == "canvas":
        freq = float(params.get("frequency", 20))
        grid = (np.abs(np.sin(X * freq * np.pi)) > 0.8) | (np.abs(np.sin(Y * freq * np.pi)) > 0.8)
        np.random.seed(42)
        noise_arr = np.random.rand(h, w) * 0.15
        return np.clip(0.8 * grid.astype(np.float32) + noise_arr, 0, 1).astype(np.float32)

    if t == "herringbone":
        freq = float(params.get("frequency", 10))
        col = np.floor(X * freq)
        direction = np.where(col % 2 == 0, 1.0, -1.0)
        val = (Y * freq + direction * (X * freq - col)) % 1.0
        return (np.abs(val - 0.5) * 2.0).astype(np.float32)

    # fallback: plano
    return np.ones((h, w), dtype=np.float32)


def _fallback_noise(X: np.ndarray, Y: np.ndarray, params: dict) -> np.ndarray:
    freq = float(params.get("frequency", 4))
    np.random.seed(42)
    return (0.5 + 0.5 * np.sin(X * freq * 7.3 + Y * freq * 5.1)).astype(np.float32)


# ── Muestreo de heightmap ─────────────────────────────────────────────────────

def _sample_bilinear(hmap: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = hmap.shape
    px = u * (w - 1)
    py = v * (h - 1)
    x0 = np.floor(px).astype(int)
    x1 = np.minimum(x0 + 1, w - 1)
    y0 = np.floor(py).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    fx, fy = px - x0, py - y0
    return ((1 - fx) * (1 - fy) * hmap[y0, x0] +
            fx * (1 - fy) * hmap[y0, x1] +
            (1 - fx) * fy * hmap[y1, x0] +
            fx * fy * hmap[y1, x1])


def _sample_triplanar(verts: np.ndarray, normals: np.ndarray,
                      hmap: np.ndarray, scale: float) -> np.ndarray:
    ux = (verts[:, 1] / scale) % 1.0
    vx = (verts[:, 2] / scale) % 1.0
    uy = (verts[:, 0] / scale) % 1.0
    vy = (verts[:, 2] / scale) % 1.0
    uz = (verts[:, 0] / scale) % 1.0
    vz = (verts[:, 1] / scale) % 1.0
    val_x = _sample_bilinear(hmap, ux, vx)
    val_y = _sample_bilinear(hmap, uy, vy)
    val_z = _sample_bilinear(hmap, uz, vz)
    wx = np.abs(normals[:, 0])
    wy = np.abs(normals[:, 1])
    wz = np.abs(normals[:, 2])
    ws = wx + wy + wz + 1e-6
    return (val_x * wx + val_y * wy + val_z * wz) / ws


# ── Op de textura (desplazamiento de vértices) ────────────────────────────────

# Techo de caras para la subdivisión previa al desplazamiento.
_SUBDIVIDE_FACE_BUDGET = 250_000


def _subdivide_bounded(vertices, faces, target_edge: float):
    """Subdivide hasta que la arista más larga baje de target_edge (o se agote
    el presupuesto de caras / iteraciones).

    BUG HISTÓRICO (arreglado): se usaba trimesh.remesh.subdivide_to_size, que
    subdivide ADAPTATIVAMENTE solo las caras que aún superan target_edge. En
    formas con caras muy desiguales (cilindro/cono/caja/prisma: un puñado de
    quads de pared muy largos + un abanico de triángulos pequeños en cada tapa),
    eso deja vecinos subdivididos a distinto nivel en la misma arista compartida
    — una "T-junction" clásica: un lado de la arista queda partido en dos
    vértices y el otro lado no, dejando una grieta no-manifold justo en el
    anillo tapa/pared. Confirmado con test aislado: la malla ya salía rota
    ANTES de aplicar ningún desplazamiento, solo con la subdivisión.

    Fix: subdivisión UNIFORME (trimesh.remesh.subdivide, todas las caras a la
    vez, sin adaptar) — todas las caras vecinas quedan siempre al mismo nivel,
    así que nunca hay T-junctions. Es menos eficiente (subdivide también
    aristas ya cortas de las tapas), por eso el techo de caras sigue existiendo
    para no agotar la RAM (8GB, ver memoria system-fedora-ram) ni colgar el
    pipeline — la textura queda algo menos nítida si el techo se alcanza antes
    de llegar a target_edge, pero la malla se mantiene watertight siempre.
    """
    v, f = np.asarray(vertices), np.asarray(faces)
    for _ in range(8):
        if len(f) * 4 > _SUBDIVIDE_FACE_BUDGET:
            break
        edge_vecs = v[f[:, [1, 2, 0]]] - v[f[:, [0, 1, 2]]]
        max_edge = float(np.linalg.norm(edge_vecs, axis=2).max())
        if max_edge <= target_edge:
            break
        v, f = trimesh.remesh.subdivide(v, f)
    return v, f


def apply_texture_op(mesh: trimesh.Trimesh, params: dict) -> trimesh.Trimesh:
    """Desplaza los vértices de la malla con un heightmap procedural.

    Params reconocidos:
      pattern     — nombre de la textura (default: "checkerboard")
      amplitude   — desplazamiento máximo en mm (default: 1.5)
      projection  — "cylindrical" | "triplanar" | "spherical" (default: "cylindrical")
      frequency   — frecuencia del patrón (default: 8)
      resolution  — resolución del heightmap: 64–512 (default: 128)
    Parámetros extra se pasan al generador de heightmap.
    """
    pattern = str(params.get("pattern", "checkerboard"))
    amplitude = float(params.get("amplitude", 1.5))
    projection = str(params.get("projection", "cylindrical"))
    frequency = float(params.get("frequency", 8))
    res = max(64, min(512, int(params.get("resolution", 128))))

    # Parámetros adicionales para el heightmap
    tex_params = {k: v for k, v in params.items()
                  if k not in ("pattern", "amplitude", "projection", "resolution")}
    tex_params["frequency"] = frequency

    # 1. Subdividir hasta target_edge para que el desplazamiento tenga resolución
    target_edge = max(0.4, amplitude / 3.0)
    if len(mesh.faces) < 300_000:
        v, f = _subdivide_bounded(mesh.vertices, mesh.faces, target_edge)
        mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
        mesh.merge_vertices()

    mesh.fix_normals()
    verts = mesh.vertices.copy()
    normals = mesh.vertex_normals

    # 2. Generar heightmap
    hmap = generate_heightmap(pattern, res, **tex_params)

    # 3. Proyectar
    z_min, z_max = verts[:, 2].min(), verts[:, 2].max()
    z_h = max(1e-3, z_max - z_min)

    if projection == "triplanar":
        scale = max(verts.max(), 1.0) * 0.6
        disp_vals = _sample_triplanar(verts, normals, hmap, scale)
    elif projection == "spherical":
        r = np.sqrt(verts[:, 0] ** 2 + verts[:, 1] ** 2 + verts[:, 2] ** 2 + 1e-6)
        u = (np.arctan2(verts[:, 1], verts[:, 0]) + np.pi) / (2 * np.pi)
        v_coord = np.arccos(np.clip(verts[:, 2] / r, -1.0, 1.0)) / np.pi
        disp_vals = _sample_bilinear(hmap, u, v_coord)
    else:  # cylindrical
        u = (np.arctan2(verts[:, 1], verts[:, 0]) + np.pi) / (2 * np.pi)
        v_coord = 1.0 - (verts[:, 2] - z_min) / z_h
        disp_vals = _sample_bilinear(hmap, u, v_coord)

    # 4. Desplazar a lo largo de la normal
    verts += normals * (disp_vals * amplitude)[:, np.newaxis]
    mesh.vertices = verts

    # 5. Reparar
    mesh.fix_normals()
    mesh.fill_holes()
    return mesh
