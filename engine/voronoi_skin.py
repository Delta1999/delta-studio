"""Op 'voronoi_skin' — celdas Voronoi 3D reales talladas en la superficie de
CUALQUIER forma base, vía SDF + marching cubes.

Portado y generalizado de lattice_studio/generators/skin_generators.py
(WORMHOLE/lattice_studio, app hermana anterior a la unificación en Delta
Studio): el original solo tenía SDF analítico para box/sphere con fallback a
bbox; aquí se usa el SDF real de la malla base (trimesh.proximity.signed_
distance) — funciona en cualquier forma (ensamblajes, STL subido, formas no
radiales como una caja), a diferencia de engine/organic_texture.py, que
proyecta el patrón radialmente y por eso da malos resultados en superficies
planas (confirmado en el barrido de forma×op: 'organic' sobre 'box' apenas
genera unos cientos de caras).

Diferencia con el op 'voronoi' (engine/voronoi3d.py): ese genera struts
cilíndricos entre semillas Voronoi 3D distribuidas en TODO el volumen
(lattice de relleno/frame); este talla celdas Voronoi solo en una capa
delgada pegada a la SUPERFICIE (cáscara decorativa, tipo "piedra tallada"
o pantalla de lámpara).
"""
from __future__ import annotations

import numpy as np
import trimesh
import trimesh.smoothing
from scipy.spatial import cKDTree
from skimage import measure

# Mismo techo y mismo motivo que engine/tpms.py: sin límite, un resolution
# alto sobre un bbox grande pide un grid de cientos de millones de vóxels
# (varios GB) — catastrófico en esta máquina de 8GB.
_MAX_GRID_VOXELS = 6_000_000


def _make_grid(bbox: dict, resolution: int):
    x0, y0, z0 = float(bbox["xmin"]), float(bbox["ymin"]), float(bbox["zmin"])
    x1, y1, z1 = float(bbox["xmax"]), float(bbox["ymax"]), float(bbox["zmax"])
    # Margen: sin él, la cáscara queda abierta justo en el límite del bbox
    # (el marching cubes no puede cerrar una superficie que toca el borde
    # del grid muestreado).
    margin = max(x1 - x0, y1 - y0, z1 - z0) * 0.03 + 1e-6

    res = max(5, int(resolution))
    if res ** 3 > _MAX_GRID_VOXELS:
        res = max(5, int(round(_MAX_GRID_VOXELS ** (1.0 / 3.0))))

    xs = np.linspace(x0 - margin, x1 + margin, res)
    ys = np.linspace(y0 - margin, y1 + margin, res)
    zs = np.linspace(z0 - margin, z1 + margin, res)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return X, Y, Z, xs, ys, zs


def _mesh_sdf(mesh: trimesh.Trimesh, X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """SDF de la malla base en la grilla: negativo dentro (sólido), positivo
    fuera — convención usada por el resto de este módulo (igual que TPMS)."""
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    if mesh.is_watertight:
        # trimesh.proximity.signed_distance: positivo DENTRO, se invierte.
        sd = trimesh.proximity.signed_distance(mesh, pts)
        return (-sd).reshape(X.shape)
    # Sin watertight no hay "dentro/fuera" fiable — solo distancia absoluta a
    # la superficie, suficiente para _make_shell() (usa abs() de todos modos).
    _, dist, _ = mesh.nearest.on_surface(pts)
    return dist.reshape(X.shape)


def _make_shell(base_sdf: np.ndarray, shell_thickness: float) -> np.ndarray:
    return np.abs(base_sdf) - shell_thickness / 2.0


def _voronoi_ridge_dist(X, Y, Z, bbox: dict, cell_size: float, jitter: float, seed: int, density_gradient: float = 0.0) -> np.ndarray:
    """Distancia a la arista Voronoi 3D más cercana: 0 en el borde, positivo
    hacia el interior de cada celda (mayor cuanto más lejos de cualquier
    borde)."""
    rng = np.random.default_rng(seed)
    bmin = np.array([bbox["xmin"], bbox["ymin"], bbox["zmin"]])
    bmax = np.array([bbox["xmax"], bbox["ymax"], bbox["zmax"]])
    extents = bmax - bmin
    cell_size = max(1.5, float(cell_size))
    n_cells = np.ceil(extents / cell_size).astype(int) + 2

    seeds = []
    for ix in range(-1, n_cells[0] + 1):
        for iy in range(-1, n_cells[1] + 1):
            for iz in range(-1, n_cells[2] + 1):
                base = bmin + np.array([ix, iy, iz]) * cell_size
                jit = rng.uniform(-jitter, jitter, 3) * cell_size * 0.5
                seeds.append(base + jit)
    seeds = np.array(seeds)

    # Deformar Z no linealmente si hay gradiente de densidad
    if density_gradient != 0.0:
        p = 2.0 ** density_gradient
        # Deformar Z de las semillas
        sz = (seeds[:, 2] - bmin[2]) / (extents[2] + 1e-9)
        sz_clipped = np.clip(sz, 0.0, 1.0)
        seeds[:, 2] = bmin[2] + (sz_clipped ** p) * extents[2]
        
        # Deformar Z de la grilla de consulta
        gz = (Z - bmin[2]) / (extents[2] + 1e-9)
        gz_clipped = np.clip(gz, 0.0, 1.0)
        Z_warped = bmin[2] + (gz_clipped ** p) * extents[2]
    else:
        Z_warped = Z

    pts = np.stack([X.ravel(), Y.ravel(), Z_warped.ravel()], axis=1)
    tree = cKDTree(seeds)
    dists, _ = tree.query(pts, k=2)
    d1 = dists[:, 0].reshape(X.shape)
    d2 = dists[:, 1].reshape(X.shape)
    return (d2 - d1) / 2.0


def generate_voronoi_skin(mesh: trimesh.Trimesh, bbox: dict, params: dict, mode: str = "frame",
                          analytical_sdf=None, return_positive=False):
    """Genera la variante Voronoi tallada en la superficie de 'mesh'.
    Devuelve (verts, faces) de la malla FINAL ya resuelta (a diferencia de
    tpms/lattice/voronoi, no es un "patrón" para combinar con booleanas
    externas — se aplica directo en pipeline.resolve(), igual que 'texture').

    Dos modos (mismo motor SDF + marching cubes, distinta combinación):
    - "frame": cáscara delgada perforada — red de aristas Voronoi conectadas,
      hueca en el centro de cada celda (tipo pantalla de lámpara/panal).
    - "carve": grabado superficial parcial sobre la pieza SÓLIDA — las
      grietas entre celdas se hunden solo 'shell_thickness' mm desde la cara
      externa, sin atravesar la pieza (tipo "piedra tallada").

    Params: cell_size (mm, defecto 6), wall_thickness (mm, defecto 1.2 —
    ancho de la arista/grieta), shell_thickness (mm, defecto
    wall_thickness*1.8 — espesor de la cáscara en modo 'frame', profundidad
    del grabado en modo 'carve'), jitter (0-1, defecto 0.5 — con jitter alto
    (~0.75) las semillas se desplazan tanto que el patrón puede fragmentarse
    en piezas sueltas cerca de las aristas/vértices de formas angulosas, ver
    nota en wall_sdf más abajo), seed, resolution (defecto 50 — cada vóxel
    adicional cuesta caro: sin pyembree instalado, el SDF real de la malla se
    computa con ray casting puro de trimesh).
    """
    cell_size = float(params.get("cell_size", 6.0))
    wall_thickness = float(params.get("wall_thickness", 1.2))
    shell_thickness = float(params.get("shell_thickness", wall_thickness * 1.8))
    jitter = float(params.get("jitter", 0.5))
    seed = int(params.get("seed", 42))
    resolution = int(params.get("resolution", 50))
    density_gradient = float(params.get("density_gradient", 0.0))

    X, Y, Z, xs, ys, zs = _make_grid(bbox, resolution)
    if analytical_sdf is not None:
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
        base_sdf = analytical_sdf(pts).reshape(X.shape)
    else:
        base_sdf = _mesh_sdf(mesh, X, Y, Z)
        
    ridge = _voronoi_ridge_dist(X, Y, Z, bbox, cell_size, jitter, seed, density_gradient=density_gradient)
    # Sólido (negativo) CERCA del borde Voronoi (ridge pequeño), no en el
    # centro de cada celda. El código original portado (lattice_studio/
    # generators/skin_generators.py) tenía esto invertido (wall_thickness/2
    # - ridge, negativo cuando ridge es GRANDE, es decir en el centro de
    # cada celda): producía "burbujas" sólidas aisladas centradas en cada
    # semilla en vez de una red de paredes compartidas entre celdas vecinas
    # — confirmado empíricamente (58 semillas -> 58 componentes desconectados,
    # uno por semilla). Con el signo correcto, la malla es un único
    # componente conectado.
    crack_sdf = ridge - wall_thickness / 2.0

    if mode == "carve":
        # Región a vaciar: cerca del borde (crack_sdf<0) Y dentro de una
        # banda pegada a la superficie EXTERNA de grosor shell_thickness
        # (band_sdf<0) — así el grabado no atraviesa toda la pieza. Sólido
        # final = pieza original MENOS esa región (max(base_sdf, -carve_sdf)).
        band_sdf = np.maximum(base_sdf, -base_sdf - shell_thickness)
        carve_sdf = np.maximum(crack_sdf, band_sdf)
        if return_positive:
            combined = np.maximum(base_sdf, carve_sdf)
        else:
            combined = np.maximum(base_sdf, -carve_sdf)
    else:
        # "frame": cáscara delgada (shell_sdf) intersecada con la red de
        # aristas (crack_sdf) — sólido solo donde ambas coinciden.
        shell_sdf = _make_shell(base_sdf, shell_thickness)
        combined = np.maximum(shell_sdf, crack_sdf)

    spacing = (
        (xs[-1] - xs[0]) / (len(xs) - 1),
        (ys[-1] - ys[0]) / (len(ys) - 1),
        (zs[-1] - zs[0]) / (len(zs) - 1),
    )
    verts, faces, _, _ = measure.marching_cubes(combined, level=0.0, spacing=spacing)
    verts[:, 0] += xs[0]
    verts[:, 1] += ys[0]
    verts[:, 2] += zs[0]
    return _drop_loose_fragments(verts.astype(np.float32), faces.astype(np.int32))


def _drop_loose_fragments(verts: np.ndarray, faces: np.ndarray):
    """Se queda solo con el componente conectado más grande y aplica suavizado Taubin
    para eliminar las sierras/pixelado causadas por el algoritmo de Marching Cubes."""
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    # Merge close vertices and drop exactly-degenerate faces before splitting/smoothing.
    # Area-based sliver removal is intentionally NOT done here — it breaks the
    # watertightness needed for Taubin smoothing. meshio.validate_and_fix handles
    # residual slivers on the final output with a safe absolute threshold.
    mesh.merge_vertices(merge_tex=False)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    components = mesh.split(only_watertight=False)
    if len(components) <= 1:
        mesh_to_smooth = mesh
    else:
        mesh_to_smooth = max(components, key=lambda c: len(c.faces))
        
    try:
        trimesh.smoothing.filter_taubin(mesh_to_smooth, lamb=0.5, nu=-0.53, iterations=10)
    except Exception as e:
        print(f"Warning: falló el suavizado de la piel voronoi: {e}")
        
    return mesh_to_smooth.vertices.astype(np.float32), mesh_to_smooth.faces.astype(np.int32)
