import numpy as np
from scipy.spatial import Voronoi
import manifold3d
from engine.lattice import create_cylinder_between_points

# Techo de semillas. Cada semilla se espeja 6 veces (una por cara del bbox,
# para periodicidad) antes de calcular el diagrama de Voronoi, y cada arista
# finita resultante genera un cilindro que entra al union booleano final —
# sin techo, un n_cells alto dispara tanto el coste de scipy.Voronoi sobre
# 7x n_cells puntos como un union de manifold3d con miles de cilindros
# (tiempo/RAM, ver memoria system-fedora-ram, máquina de 8GB).
_MAX_VORONOI_CELLS = 300


def _effective_cell_size(bbox: dict, n_cells: int) -> float:
    """Longitud de arista media de una celda Voronoi (proxy de 'cell_size'
    para alimentar la resolución adaptativa de _make_field_grid, ya que
    aquí no hay un cell_size explícito — solo n_cells)."""
    Lx = float(bbox['xmax']) - float(bbox['xmin'])
    Ly = float(bbox['ymax']) - float(bbox['ymin'])
    Lz = float(bbox['zmax']) - float(bbox['zmin'])
    V_bbox = max(Lx * Ly * Lz, 1e-9)
    return (V_bbox / max(1, n_cells)) ** (1.0 / 3.0)


def generate_voronoi_lattice(bbox, n_cells, strut_diameter, seed=42, density_gradient=0.0, resolution=60):
    from engine.lattice import _make_field_grid, _field_to_mesh
    from scipy.spatial import cKDTree

    xmin, xmax = float(bbox['xmin']), float(bbox['xmax'])
    ymin, ymax = float(bbox['ymin']), float(bbox['ymax'])
    zmin, zmax = float(bbox['zmin']), float(bbox['zmax'])

    requested_cells = int(n_cells)
    n_cells = min(max(5, requested_cells), _MAX_VORONOI_CELLS)
    cap_warning = None
    if requested_cells > _MAX_VORONOI_CELLS:
        cap_warning = (f"n_cells recortado de {requested_cells} a {_MAX_VORONOI_CELLS} "
                       f"(límite de rendimiento). El relleno queda menos denso de lo pedido.")
    np.random.seed(seed)

    seeds = np.random.uniform(
        low=[xmin, ymin, zmin],
        high=[xmax, ymax, zmax],
        size=(int(n_cells), 3)
    )

    if density_gradient != 0.0:
        p = 2.0 ** density_gradient
        sz = (seeds[:, 2] - zmin) / (zmax - zmin + 1e-9)
        seeds[:, 2] = zmin + (np.clip(sz, 0.0, 1.0) ** p) * (zmax - zmin)

    cell_size = _effective_cell_size(bbox, n_cells)
    X, Y, Z, xs, ys, zs, grid_warning = _make_field_grid(bbox, resolution, cell_size)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    tree = cKDTree(seeds)
    dists, _ = tree.query(pts, k=2)
    d1 = dists[:, 0].reshape(X.shape)
    d2 = dists[:, 1].reshape(X.shape)

    field = ((d2 - d1) / 2.0) - float(strut_diameter) / 2.0
    verts, faces = _field_to_mesh(field, xs, ys, zs)
    warning = cap_warning or grid_warning
    return verts, faces, warning


def generate_spiral_voronoi_lattice(bbox, n_cells, strut_diameter, seed=42, density_gradient=0.0, twist_turns=1.5, resolution=60):
    from engine.lattice import _make_field_grid, _field_to_mesh
    from scipy.spatial import cKDTree

    xmin, xmax = float(bbox['xmin']), float(bbox['xmax'])
    ymin, ymax = float(bbox['ymin']), float(bbox['ymax'])
    zmin, zmax = float(bbox['zmin']), float(bbox['zmax'])
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    Lz = zmax - zmin

    requested_cells = int(n_cells)
    n_cells = min(max(5, requested_cells), _MAX_VORONOI_CELLS)
    cap_warning = None
    if requested_cells > _MAX_VORONOI_CELLS:
        cap_warning = (f"n_cells recortado de {requested_cells} a {_MAX_VORONOI_CELLS} "
                       f"(límite de rendimiento). El relleno queda menos denso de lo pedido.")
    np.random.seed(seed)

    seeds = np.random.uniform(
        low=[xmin, ymin, zmin],
        high=[xmax, ymax, zmax],
        size=(int(n_cells), 3)
    )

    # Aplicar retorcimiento helicoidal (Spiral twist) a las semillas
    z_norm = (seeds[:, 2] - zmin) / (Lz + 1e-9)
    angle = twist_turns * 2.0 * np.pi * z_norm
    dx = seeds[:, 0] - cx
    dy = seeds[:, 1] - cy
    r = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx) + angle
    seeds[:, 0] = cx + r * np.cos(theta)
    seeds[:, 1] = cy + r * np.sin(theta)

    if density_gradient != 0.0:
        p = 2.0 ** density_gradient
        sz_clipped = np.clip(z_norm, 0.0, 1.0)
        seeds[:, 2] = zmin + (sz_clipped ** p) * Lz

    cell_size = _effective_cell_size(bbox, n_cells)
    X, Y, Z, xs, ys, zs, grid_warning = _make_field_grid(bbox, resolution, cell_size)
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    tree = cKDTree(seeds)
    dists, _ = tree.query(pts, k=2)
    d1 = dists[:, 0].reshape(X.shape)
    d2 = dists[:, 1].reshape(X.shape)

    field = ((d2 - d1) / 2.0) - float(strut_diameter) / 2.0
    verts, faces = _field_to_mesh(field, xs, ys, zs)
    warning = cap_warning or grid_warning
    return verts, faces, warning


