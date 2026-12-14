import numpy as np
import manifold3d
from scipy.spatial import cKDTree
from skimage import measure

from engine import grid_utils

# Techo de celdas unitarias (nx*ny*nz) de un lattice BCC/octet. Cada celda
# genera varios struts (cilindros) que se unen con un boolean batch de
# manifold3d: sin techo, un cell_size pequeño sobre un bbox grande (p. ej. un
# ensamblaje grande, o simplemente bajar el slider) dispara un union de
# decenas de miles de cilindros — el coste no escala lineal con el número de
# celdas (medido empíricamente solo generate_bcc_lattice: 200 celdas ~2s,
# 400 ~5s, 800 ~12s), así que incluso presupuestos que suenan "generosos"
# (se probó 150.000) cuelgan varios minutos. Con 1.000 celdas el peor caso
# medido end-to-end (pipeline completo, incluida la intersección booleana
# final con la base) queda en ~35s — alto pero finito, corre en background
# (services/jobs.py) y es del mismo orden que un TPMS pesado ya aceptado en
# sesiones anteriores. Si el pedido excede el presupuesto, se agranda
# cell_size lo justo para encajar, preservando la proporción Lx:Ly:Lz en vez
# de recortar un solo eje.
_MAX_LATTICE_CELLS = 1_000


def _capped_cell_size(Lx: float, Ly: float, Lz: float, cell_size: float):
    nx = max(1, int(np.ceil(Lx / cell_size)))
    ny = max(1, int(np.ceil(Ly / cell_size)))
    nz = max(1, int(np.ceil(Lz / cell_size)))
    total = nx * ny * nz
    if total <= _MAX_LATTICE_CELLS:
        return cell_size, None
    scale = (total / _MAX_LATTICE_CELLS) ** (1.0 / 3.0)
    new_cell_size = cell_size * scale
    warning = (f"cell_size aumentado de {cell_size:.2f}mm a {new_cell_size:.2f}mm "
               f"({total} celdas pedidas > límite de {_MAX_LATTICE_CELLS}). "
               f"El relleno queda menos denso de lo pedido; reduce el tamaño del "
               f"objeto o sube cell_size para evitar este ajuste automático.")
    return new_cell_size, warning


def _warp_z(z, zmin, Lz, density_gradient):
    if density_gradient == 0.0:
        return z
    z_norm = (z - zmin) / (Lz + 1e-9)
    p = 2.0 ** density_gradient
    z_warped = zmin + (np.clip(z_norm, 0.0, 1.0) ** p) * Lz
    return z_warped


def rotation_matrix_from_z_to_v(v):
    vx, vy, vz = v
    c = vz
    if c < -0.999999:
        return np.array([
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0]
        ])
    elif c > 0.999999:
        return np.identity(3)
    else:
        h = 1.0 / (1.0 + c)
        return np.array([
            [1.0 - vx*vx*h, -vx*vy*h, vx],
            [-vx*vy*h, 1.0 - vy*vy*h, vy],
            [-vx, -vy, vz]
        ])

def create_cylinder_between_points(p1, p2, diameter):
    p1 = np.array(p1, dtype=np.float64)
    p2 = np.array(p2, dtype=np.float64)
    diff = p2 - p1
    length = np.linalg.norm(diff)
    if length < 1e-6:
        return None
    
    radius = diameter / 2.0
    # Create cylinder centered at origin, height along Z axis
    cyl = manifold3d.Manifold.cylinder(height=length, radius_low=radius, radius_high=radius, circular_segments=12, center=True)
    
    # Calculate transform
    p_mid = (p1 + p2) / 2.0
    dir_vec = diff / length
    
    R = rotation_matrix_from_z_to_v(dir_vec)
    T = np.hstack([R, p_mid.reshape(3, 1)])
    
    return cyl.transform(T)

def generate_bcc_lattice(bbox, cell_size, strut_diameter, density_gradient=0.0):
    xmin, xmax = float(bbox['xmin']), float(bbox['xmax'])
    ymin, ymax = float(bbox['ymin']), float(bbox['ymax'])
    zmin, zmax = float(bbox['zmin']), float(bbox['zmax'])
    
    Lx = xmax - xmin
    Ly = ymax - ymin
    Lz = zmax - zmin

    cell_size, warning = _capped_cell_size(Lx, Ly, Lz, float(cell_size))
    nx = int(np.ceil(Lx / cell_size))
    ny = int(np.ceil(Ly / cell_size))
    nz = int(np.ceil(Lz / cell_size))

    struts = set()

    # To avoid duplicates, we represent points as integer coordinates on a 0.5 grid
    # scaling = 0.5 * cell_size
    h_cell = 0.5 * cell_size
    
    def get_int_coord(p):
        ix = int(np.round((p[0] - xmin) / h_cell))
        iy = int(np.round((p[1] - ymin) / h_cell))
        iz = int(np.round((p[2] - zmin) / h_cell))
        return (ix, iy, iz)
        
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x0 = xmin + i * cell_size
                y0 = ymin + j * cell_size
                z0 = zmin + k * cell_size
                origin = np.array([x0, y0, z0])
                
                # Center point
                p_center = origin + np.array([0.5, 0.5, 0.5]) * cell_size
                icenter = get_int_coord(p_center)
                
                # Corners
                for dx in [0.0, 1.0]:
                    for dy in [0.0, 1.0]:
                        for dz in [0.0, 1.0]:
                            p_corner = origin + np.array([dx, dy, dz]) * cell_size
                            icorner = get_int_coord(p_corner)
                            
                            # Add unique strut segment
                            segment = frozenset([icenter, icorner])
                            struts.add((segment, tuple(p_center), tuple(p_corner)))
                            
    # Build manifold cylinders
    cylinders = []
    for _, p1, p2 in struts:
        wp1 = (p1[0], p1[1], _warp_z(p1[2], zmin, Lz, density_gradient))
        wp2 = (p2[0], p2[1], _warp_z(p2[2], zmin, Lz, density_gradient))
        cyl = create_cylinder_between_points(wp1, wp2, strut_diameter)
        if cyl is not None:
            cylinders.append(cyl)
            
    if not cylinders:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), warning
        
    # Batch union
    lattice = manifold3d.Manifold.batch_boolean(cylinders, manifold3d.OpType.Add)
    
    # Clip to bounding box
    bbox_manifold = manifold3d.Manifold.cube(size=(Lx, Ly, Lz), center=False).translate((xmin, ymin, zmin))
    lattice = lattice ^ bbox_manifold
    
    mesh = lattice.to_mesh()
    verts = np.array(mesh.vert_properties[:, :3], dtype=np.float32)
    faces = np.array(mesh.tri_verts, dtype=np.int32)
    return verts, faces, warning


# ── Diamond y honeycomb: campo de distancia vectorizado + marching cubes ─────
# Portados de lattice_studio/generators/lattice_generators.py (WORMHOLE/
# lattice_studio, app hermana previa a la unificación en Delta Studio). A
# diferencia de bcc/octet (cilindros manifold3d + boolean batch, con el techo
# de 1.000 celdas de arriba porque no escala), estos generan un campo de
# distancia con numpy vectorizado sobre TODO el grid a la vez (sin loop por
# celda) y extraen la malla con marching cubes — mucho más rápido y sin el
# mismo techo de celdas (solo el de vóxels, igual que engine/tpms.py).
_MAX_GRID_VOXELS = 6_000_000


def _make_field_grid(bbox: dict, resolution: int, cell_size: float):
    """Grid de muestreo para diamond/honeycomb/kelvin/kagome/girih/voronoi,
    con resolución adaptada a cell_size (igual que engine/tpms.py) en vez de
    una resolución isotrópica fija: si el bbox crece sin que resolution la
    acompañe, los struts quedan sub-resueltos y el marching cubes puede
    romperlos (huecos/desconexiones) — la causa del relleno "desvirtuado" en
    piezas grandes."""
    x0, y0, z0 = float(bbox["xmin"]), float(bbox["ymin"]), float(bbox["zmin"])
    x1, y1, z1 = float(bbox["xmax"]), float(bbox["ymax"]), float(bbox["zmax"])
    Lx, Ly, Lz = x1 - x0, y1 - y0, z1 - z0
    cell_size, cap_warning = _capped_cell_size(Lx, Ly, Lz, float(cell_size))
    res_x, res_y, res_z, grid_warning = grid_utils.adaptive_grid_resolution(
        bbox, cell_size, resolution, _MAX_GRID_VOXELS, min_voxels_per_cell=3.2)
    warnings = [w for w in (cap_warning, grid_warning) if w]
    warning = " ".join(warnings) if warnings else None
    xs = np.linspace(x0, x1, res_x)
    ys = np.linspace(y0, y1, res_y)
    zs = np.linspace(z0, z1, res_z)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    return X, Y, Z, xs, ys, zs, warning


def _field_to_mesh(field: np.ndarray, xs, ys, zs):
    spacing = (
        (xs[-1] - xs[0]) / (len(xs) - 1),
        (ys[-1] - ys[0]) / (len(ys) - 1),
        (zs[-1] - zs[0]) / (len(zs) - 1),
    )
    # Igual que tpms.py: padding con valores positivos (hueco) para que la
    # malla quede cerrada en los bordes del grid muestreado.
    padded = np.pad(field, 1, mode="constant", constant_values=1.0)
    verts, faces, _, _ = measure.marching_cubes(padded, level=0.0, spacing=spacing)
    verts[:, 0] += xs[0] - spacing[0]
    verts[:, 1] += ys[0] - spacing[1]
    verts[:, 2] += zs[0] - spacing[2]
    return verts.astype(np.float32), faces.astype(np.int32)


def _strut_field_diamond(X, Y, Z, cell_size: float, strut_diameter: float, density_gradient: float = 0.0) -> np.ndarray:
    """Campo de distancia (mm, con signo: negativo=sólido) a la red de
    struts de la celda cúbica de diamante: dos subredes FCC A/B unidas por
    los 4 enlaces más próximos de cada átomo (estructura tipo carbono
    diamante — muy usada en lattices de ingeniería por su isotropía)."""
    A_atoms = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]], dtype=float)
    B_atoms = np.array([[.25, .25, .25], [.25, .75, .75], [.75, .25, .75], [.75, .75, .25]], dtype=float)
    nn_dist = 0.25 * np.sqrt(3)

    struts = []
    for a in A_atoms:
        for b in B_atoms:
            d = b - a
            d -= np.round(d)  # imagen periódica más cercana
            if abs(np.linalg.norm(d) - nn_dist) < 1e-6:
                struts.append((a.copy(), d.copy()))

    if density_gradient != 0.0:
        zmin_val, zmax_val = Z.min(), Z.max()
        z_norm = (Z - zmin_val) / (zmax_val - zmin_val + 1e-9)
        local_cell = cell_size * np.clip(1.0 + density_gradient * z_norm, 0.15, 6.0)
    else:
        local_cell = cell_size

    P = np.stack([X, Y, Z], axis=0) / local_cell  # coords normalizadas a celda unitaria
    r_norm = strut_diameter / (2.0 * local_cell)
    field = np.full_like(X, 1e6)

    for a_base, d_vec in struts:
        a = a_base[:, None, None, None]
        d = d_vec[:, None, None, None]
        d_sq = float(np.dot(d_vec, d_vec))
        a_near = a + np.round(P - a)  # imagen periódica del nodo A más cercana
        AP = P - a_near
        t_param = np.clip(np.sum(AP * d, axis=0) / d_sq, 0.0, 1.0)
        closest = a_near + d * t_param[None]
        dist = np.sqrt(np.sum((P - closest) ** 2, axis=0))
        field = np.minimum(field, dist)

    return (field - r_norm) * local_cell


def generate_diamond_lattice(bbox: dict, cell_size: float, strut_diameter: float, resolution: int = 60, density_gradient: float = 0.0):
    """Lattice de celda cúbica de diamante (ver _strut_field_diamond)."""
    cell_size = float(cell_size)
    X, Y, Z, xs, ys, zs, warning = _make_field_grid(bbox, resolution, cell_size)
    field = _strut_field_diamond(X, Y, Z, cell_size, float(strut_diameter), density_gradient=density_gradient)
    verts, faces = _field_to_mesh(field, xs, ys, zs)
    return verts, faces, warning


def generate_honeycomb_lattice(bbox: dict, cell_size: float, wall_thickness: float, resolution: int = 60, density_gradient: float = 0.0):
    """Panal hexagonal volumétrico: red triangular 2D en XY (cuyo dual es un
    mosaico de hexágonos perfectos) extruida en Z — patrón de aeronáutica,
    muy resistente y ligero. Sólido (negativo) cerca del borde de cada
    hexágono, igual convención que engine/voronoi_skin.py (confirmado
    correcto: este archivo de origen ya usaba el signo bien)."""
    a = float(cell_size)
    b1 = np.array([a, 0.0])
    b2 = np.array([a / 2.0, a * np.sqrt(3.0) / 2.0])

    bmin2 = np.array([float(bbox["xmin"]), float(bbox["ymin"])])
    bmax2 = np.array([float(bbox["xmax"]), float(bbox["ymax"])])
    n = int(np.ceil((bmax2 - bmin2).max() / a)) + 2

    seeds_2d = []
    for i in range(-n, n + 1):
        for j in range(-n, n + 1):
            seeds_2d.append(bmin2 + i * b1 + j * b2)
    seeds_2d = np.array(seeds_2d)

    X, Y, Z, xs, ys, zs, warning = _make_field_grid(bbox, resolution, a)

    if density_gradient != 0.0:
        zmin_val, zmax_val = float(bbox["zmin"]), float(bbox["zmax"])
        z_norm = (Z - zmin_val) / (zmax_val - zmin_val + 1e-9)
        local_cell = cell_size * np.clip(1.0 + density_gradient * z_norm, 0.15, 6.0)

        X_scaled = X * (cell_size / local_cell)
        Y_scaled = Y * (cell_size / local_cell)
        pts_2d = np.stack([X_scaled.ravel(), Y_scaled.ravel()], axis=1)
    else:
        local_cell = None
        pts_2d = np.stack([X.ravel(), Y.ravel()], axis=1)

    tree = cKDTree(seeds_2d)
    dists, _ = tree.query(pts_2d, k=2)
    d1 = dists[:, 0].reshape(X.shape)
    d2 = dists[:, 1].reshape(X.shape)
    ridge_dist = (d2 - d1) / 2.0
    
    if local_cell is not None:
        ridge_dist = ridge_dist * (local_cell / cell_size)

    field = ridge_dist - float(wall_thickness) / 2.0
    verts, faces = _field_to_mesh(field, xs, ys, zs)
    return verts, faces, warning


def generate_octet_lattice(bbox, cell_size, strut_diameter, density_gradient=0.0):
    xmin, xmax = float(bbox['xmin']), float(bbox['xmax'])
    ymin, ymax = float(bbox['ymin']), float(bbox['ymax'])
    zmin, zmax = float(bbox['zmin']), float(bbox['zmax'])
    
    Lx = xmax - xmin
    Ly = ymax - ymin
    Lz = zmax - zmin

    cell_size, warning = _capped_cell_size(Lx, Ly, Lz, float(cell_size))
    nx = int(np.ceil(Lx / cell_size))
    ny = int(np.ceil(Ly / cell_size))
    nz = int(np.ceil(Lz / cell_size))

    struts = set()
    h_cell = 0.5 * cell_size

    def get_int_coord(p):
        ix = int(np.round((p[0] - xmin) / h_cell))
        iy = int(np.round((p[1] - ymin) / h_cell))
        iz = int(np.round((p[2] - zmin) / h_cell))
        return (ix, iy, iz)
        
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                x0 = xmin + i * cell_size
                y0 = ymin + j * cell_size
                z0 = zmin + k * cell_size
                origin = np.array([x0, y0, z0])
                
                # Corners
                corners = {}
                for dx in [0.0, 1.0]:
                    for dy in [0.0, 1.0]:
                        for dz in [0.0, 1.0]:
                            p = origin + np.array([dx, dy, dz]) * cell_size
                            corners[(dx, dy, dz)] = (get_int_coord(p), p)
                            
                # Face centers
                faces = {
                    'z0': origin + np.array([0.5, 0.5, 0.0]) * cell_size,
                    'z1': origin + np.array([0.5, 0.5, 1.0]) * cell_size,
                    'y0': origin + np.array([0.5, 0.0, 0.5]) * cell_size,
                    'y1': origin + np.array([0.5, 1.0, 0.5]) * cell_size,
                    'x0': origin + np.array([0.0, 0.5, 0.5]) * cell_size,
                    'x1': origin + np.array([1.0, 0.5, 0.5]) * cell_size
                }
                
                face_coords = {k: (get_int_coord(v), v) for k, v in faces.items()}
                
                # Helper to add strut
                def add_strut(node1, node2):
                    id1, p1 = node1
                    id2, p2 = node2
                    segment = frozenset([id1, id2])
                    struts.add((segment, tuple(p1), tuple(p2)))
                    
                # 1. Connect face centers to each other (12 connections)
                # z0 connected to x0, x1, y0, y1
                add_strut(face_coords['z0'], face_coords['x0'])
                add_strut(face_coords['z0'], face_coords['x1'])
                add_strut(face_coords['z0'], face_coords['y0'])
                add_strut(face_coords['z0'], face_coords['y1'])
                
                # z1 connected to x0, x1, y0, y1
                add_strut(face_coords['z1'], face_coords['x0'])
                add_strut(face_coords['z1'], face_coords['x1'])
                add_strut(face_coords['z1'], face_coords['y0'])
                add_strut(face_coords['z1'], face_coords['y1'])
                
                # x0 connected to y0, y1
                add_strut(face_coords['x0'], face_coords['y0'])
                add_strut(face_coords['x0'], face_coords['y1'])
                
                # x1 connected to y0, y1
                add_strut(face_coords['x1'], face_coords['y0'])
                add_strut(face_coords['x1'], face_coords['y1'])
                
                # 2. Connect face centers to corners (4 connections per face)
                # z0 connects to (0,0,0), (1,0,0), (0,1,0), (1,1,0)
                add_strut(face_coords['z0'], corners[(0.0, 0.0, 0.0)])
                add_strut(face_coords['z0'], corners[(1.0, 0.0, 0.0)])
                add_strut(face_coords['z0'], corners[(0.0, 1.0, 0.0)])
                add_strut(face_coords['z0'], corners[(1.0, 1.0, 0.0)])
                
                # z1 connects to (0,0,1), (1,0,1), (0,1,1), (1,1,1)
                add_strut(face_coords['z1'], corners[(0.0, 0.0, 1.0)])
                add_strut(face_coords['z1'], corners[(1.0, 0.0, 1.0)])
                add_strut(face_coords['z1'], corners[(0.0, 1.0, 1.0)])
                add_strut(face_coords['z1'], corners[(1.0, 1.0, 1.0)])
                
                # y0 connects to (0,0,0), (1,0,0), (0,0,1), (1,0,1)
                add_strut(face_coords['y0'], corners[(0.0, 0.0, 0.0)])
                add_strut(face_coords['y0'], corners[(1.0, 0.0, 0.0)])
                add_strut(face_coords['y0'], corners[(0.0, 0.0, 1.0)])
                add_strut(face_coords['y0'], corners[(1.0, 0.0, 1.0)])
                
                # y1 connects to (0,1,0), (1,1,0), (0,1,1), (1,1,1)
                add_strut(face_coords['y1'], corners[(0.0, 1.0, 0.0)])
                add_strut(face_coords['y1'], corners[(1.0, 1.0, 0.0)])
                add_strut(face_coords['y1'], corners[(0.0, 1.0, 1.0)])
                add_strut(face_coords['y1'], corners[(1.0, 1.0, 1.0)])
                
                # x0 connects to (0,0,0), (0,1,0), (0,0,1), (0,1,1)
                add_strut(face_coords['x0'], corners[(0.0, 0.0, 0.0)])
                add_strut(face_coords['x0'], corners[(0.0, 1.0, 0.0)])
                add_strut(face_coords['x0'], corners[(0.0, 0.0, 1.0)])
                add_strut(face_coords['x0'], corners[(0.0, 1.0, 1.0)])
                
                # x1 connects to (1,0,0), (1,1,0), (1,0,1), (1,1,1)
                add_strut(face_coords['x1'], corners[(1.0, 0.0, 0.0)])
                add_strut(face_coords['x1'], corners[(1.0, 1.0, 0.0)])
                add_strut(face_coords['x1'], corners[(1.0, 0.0, 1.0)])
                add_strut(face_coords['x1'], corners[(1.0, 1.0, 1.0)])
                
    # Build manifold cylinders
    cylinders = []
    for _, p1, p2 in struts:
        wp1 = (p1[0], p1[1], _warp_z(p1[2], zmin, Lz, density_gradient))
        wp2 = (p2[0], p2[1], _warp_z(p2[2], zmin, Lz, density_gradient))
        cyl = create_cylinder_between_points(wp1, wp2, strut_diameter)
        if cyl is not None:
            cylinders.append(cyl)
            
    if not cylinders:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), warning
        
    # Batch union
    lattice = manifold3d.Manifold.batch_boolean(cylinders, manifold3d.OpType.Add)
    
    # Clip to bounding box
    bbox_manifold = manifold3d.Manifold.cube(size=(Lx, Ly, Lz), center=False).translate((xmin, ymin, zmin))
    lattice = lattice ^ bbox_manifold
    
    mesh = lattice.to_mesh()
    verts = np.array(mesh.vert_properties[:, :3], dtype=np.float32)
    faces = np.array(mesh.tri_verts, dtype=np.int32)
    return verts, faces, warning


def _strut_field_kelvin(X, Y, Z, cell_size: float, strut_diameter: float, density_gradient: float = 0.0) -> np.ndarray:
    """Espuma de Kelvin (octaedros truncados / celdas de jabón): red poliedral
    isotrópica extremadamente ligera que proyecta sombras reticulares orgánicas."""
    # Nodos de la celda Kelvin
    nodes = np.array([
        [0.25, 0.0, 0.5], [0.75, 0.0, 0.5], [0.0, 0.25, 0.5], [1.0, 0.25, 0.5],
        [0.5, 0.25, 0.0], [0.5, 0.25, 1.0], [0.25, 0.5, 0.0], [0.75, 0.5, 0.0],
        [0.25, 0.5, 1.0], [0.75, 0.5, 1.0], [0.0, 0.75, 0.5], [1.0, 0.75, 0.5],
        [0.5, 0.75, 0.0], [0.5, 0.75, 1.0], [0.25, 1.0, 0.5], [0.75, 1.0, 0.5]
    ], dtype=float)

    if density_gradient != 0.0:
        zmin_val, zmax_val = Z.min(), Z.max()
        z_norm = (Z - zmin_val) / (zmax_val - zmin_val + 1e-9)
        local_cell = cell_size * np.clip(1.0 + density_gradient * z_norm, 0.15, 6.0)
    else:
        local_cell = cell_size

    P = np.stack([X, Y, Z], axis=0) / local_cell
    r_norm = strut_diameter / (2.0 * local_cell)
    
    # Evaluar distancia a los nodos de Kelvin más cercanos
    P_mod = np.mod(P, 1.0)
    tree = cKDTree(nodes)
    pts_flat = P_mod.reshape(3, -1).T
    dists, _ = tree.query(pts_flat, k=2)
    
    d1 = dists[:, 0].reshape(X.shape)
    d2 = dists[:, 1].reshape(X.shape)
    edge_dist = (d2 - d1) / 2.0
    
    return (edge_dist - r_norm) * local_cell


def generate_kelvin_lattice(bbox: dict, cell_size: float, strut_diameter: float, resolution: int = 60, density_gradient: float = 0.0):
    """Lattice de Espuma de Kelvin (ver _strut_field_kelvin)."""
    cell_size = float(cell_size)
    X, Y, Z, xs, ys, zs, warning = _make_field_grid(bbox, resolution, cell_size)
    field = _strut_field_kelvin(X, Y, Z, cell_size, float(strut_diameter), density_gradient=density_gradient)
    verts, faces = _field_to_mesh(field, xs, ys, zs)
    return verts, faces, warning


def _strut_field_kagome(X, Y, Z, cell_size: float, strut_diameter: float, density_gradient: float = 0.0) -> np.ndarray:
    """Celosía Kagome 3D: entramado de estrellas tripolares que proyecta
    sombras en forma de estrella de David y diamantes simétricos."""
    if density_gradient != 0.0:
        zmin_val, zmax_val = Z.min(), Z.max()
        z_norm = (Z - zmin_val) / (zmax_val - zmin_val + 1e-9)
        local_cell = cell_size * np.clip(1.0 + density_gradient * z_norm, 0.15, 6.0)
    else:
        local_cell = cell_size

    k = 2.0 * np.pi / local_cell
    Xk, Yk, Zk = k * X, k * Y, k * Z
    
    # Campo armónico de Kagome 3D (entramado estelar)
    f = (np.cos(Xk)*np.cos(Yk) + np.cos(Yk)*np.cos(Zk) + np.cos(Zk)*np.cos(Xk) +
         0.5 * (np.cos(2*Xk) + np.cos(2*Yk) + np.cos(2*Zk)))
    
    t = (np.pi * float(strut_diameter)) / cell_size
    field = t - np.abs(f)
    return field


def generate_kagome_lattice(bbox: dict, cell_size: float, strut_diameter: float, resolution: int = 60, density_gradient: float = 0.0):
    """Celosía Kagome 3D de alta velocidad (ver _strut_field_kagome)."""
    cell_size = float(cell_size)
    X, Y, Z, xs, ys, zs, warning = _make_field_grid(bbox, resolution, cell_size)
    field = _strut_field_kagome(X, Y, Z, cell_size, float(strut_diameter), density_gradient=density_gradient)
    verts, faces = _field_to_mesh(field, xs, ys, zs)
    return verts, faces, warning


def _strut_field_girih(X, Y, Z, cell_size: float, wall_thickness: float, resolution: int = 60, density_gradient: float = 0.0) -> np.ndarray:
    """Patrón de celosía moruna Girih (estrellas geométricas entrelazadas de 8/10 puntas)."""
    if density_gradient != 0.0:
        zmin_val, zmax_val = Z.min(), Z.max()
        z_norm = (Z - zmin_val) / (zmax_val - zmin_val + 1e-9)
        local_cell = cell_size * np.clip(1.0 + density_gradient * z_norm, 0.15, 6.0)
    else:
        local_cell = cell_size

    k = 2.0 * np.pi / local_cell
    Xk, Yk = k * X, k * Y
    
    # Mosaico de estrellas Girih
    star8 = (np.cos(4*Xk) + np.cos(4*Yk) - np.cos(2*Xk)*np.cos(2*Yk))
    
    t = (np.pi * float(wall_thickness)) / cell_size
    field = t - np.abs(star8)
    return field


def generate_girih_lattice(bbox: dict, cell_size: float, wall_thickness: float, resolution: int = 60, density_gradient: float = 0.0):
    """Patrón Girih Árabe de celosía estelar (ver _strut_field_girih)."""
    cell_size = float(cell_size)
    X, Y, Z, xs, ys, zs, warning = _make_field_grid(bbox, resolution, cell_size)
    field = _strut_field_girih(X, Y, Z, cell_size, float(wall_thickness), resolution, density_gradient=density_gradient)
    verts, faces = _field_to_mesh(field, xs, ys, zs)
    return verts, faces, warning

