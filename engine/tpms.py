import numpy as np
from skimage import measure
import manifold3d
import trimesh

from engine import grid_utils

def gyroid(x, y, z):
    return np.sin(x)*np.cos(y) + np.sin(y)*np.cos(z) + np.sin(z)*np.cos(x)

def schwartz_p(x, y, z):
    return np.cos(x) + np.cos(y) + np.cos(z)

def schwartz_d(x, y, z):
    return (np.sin(x)*np.sin(y)*np.sin(z) +
            np.sin(x)*np.cos(y)*np.cos(z) +
            np.cos(x)*np.sin(y)*np.cos(z) +
            np.cos(x)*np.cos(y)*np.sin(z))

def neovius(x, y, z):
    return 3*(np.cos(x)+np.cos(y)+np.cos(z)) + 4*np.cos(x)*np.cos(y)*np.cos(z)

def iwp(x, y, z):
    return (2.0 * (np.cos(x)*np.cos(y) + np.cos(y)*np.cos(z) + np.cos(z)*np.cos(x)) -
            (np.cos(2*x) + np.cos(2*y) + np.cos(2*z)))

def lidinoid(x, y, z):
    return (0.5*(np.sin(2*x)*np.cos(y)*np.sin(z) +
                 np.sin(2*y)*np.cos(z)*np.sin(x) +
                 np.sin(2*z)*np.cos(x)*np.sin(y)) -
            0.5*(np.cos(2*x)*np.cos(2*y) +
                 np.cos(2*y)*np.cos(2*z) +
                 np.cos(2*z)*np.cos(2*x)) + 0.15)

def fischer_koch_s(x, y, z):
    return (np.cos(2*x)*np.sin(y)*np.cos(z) +
            np.cos(x)*np.cos(2*y)*np.sin(z) +
            np.sin(x)*np.cos(y)*np.cos(2*z))

def pmy(x, y, z):
    return (2*np.cos(x)*np.cos(y)*np.cos(z) +
            np.sin(2*x)*np.sin(y) +
            np.sin(x)*np.sin(2*z) +
            np.sin(2*y)*np.sin(z))

def split_p(x, y, z):
    return (1.1*(np.sin(2*x)*np.cos(y)*np.sin(z) +
                 np.sin(2*y)*np.cos(z)*np.sin(x) +
                 np.sin(2*z)*np.cos(x)*np.sin(y)) -
            0.2*(np.cos(2*x)*np.cos(2*y) +
                 np.cos(2*y)*np.cos(2*z) +
                 np.cos(2*z)*np.cos(2*x)) -
            0.4*(np.cos(2*x) + np.cos(2*y) + np.cos(2*z)))

def frd(x, y, z):
    return (4*np.cos(x)*np.cos(y)*np.cos(z) -
            (np.cos(2*x)*np.cos(2*y) +
             np.cos(2*y)*np.cos(2*z) +
             np.cos(2*z)*np.cos(2*x)))

# Nombre base -> función. Cada patrón admite un sufijo '_sheet' genérico
# (ver más abajo) que produce el modo lámina/ribbon en vez de sólido, así
# que este registro por sí solo ya duplica el catálogo expuesto al usuario.
_PATTERN_FUNCS = {
    'gyroid': gyroid,
    'schwartz_p': schwartz_p,
    'schwartz_d': schwartz_d,
    'neovius': neovius,
    'lidinoid': lidinoid,
    'iwp': iwp,
    'fischer_koch_s': fischer_koch_s,
    'pmy': pmy,
    'split_p': split_p,
    'frd': frd,
}

# Techo total de vóxels (grid_res_x * grid_res_y * grid_res_z) del grid de
# marching cubes. El auto-bump de abajo (req_res) sube grid_resolution sin
# límite cuando cell_size es pequeño relativo al bbox — necesario para
# resolver las celdas correctamente, pero sin techo puede pedir un grid de
# cientos de millones de vóxels (varios GB solo en los arrays X/Y/Z/V) en un
# bbox grande con cell_size fino. Si el pedido excede el presupuesto, se
# recorta el grid proporcionalmente entre los 3 ejes (mismo enfoque que el
# techo de celdas de lattice.py) en vez de dejar que reviente la RAM (8GB,
# ver memoria system-fedora-ram).
_MAX_GRID_VOXELS = 3_500_000
_MAX_TPMS_CELLS = 1_500


def _capped_cell_size(Lx: float, Ly: float, Lz: float, cell_size: float):
    nx = max(1, int(np.ceil(Lx / cell_size)))
    ny = max(1, int(np.ceil(Ly / cell_size)))
    nz = max(1, int(np.ceil(Lz / cell_size)))
    total = nx * ny * nz
    if total <= _MAX_TPMS_CELLS:
        return cell_size, None
    scale = (total / _MAX_TPMS_CELLS) ** (1.0 / 3.0)
    new_cell_size = cell_size * scale
    warning = (f"cell_size ajustado de {cell_size:.2f}mm a {new_cell_size:.2f}mm "
               f"({total} celdas pedidas > límite de {_MAX_TPMS_CELLS}). "
               f"El patrón se escala proporcionalmente para mantener la nitidez "
               f"y la estética sobre la pieza grande.")
    return new_cell_size, warning


def generate_tpms(pattern_name, bbox, cell_size, wall_thickness, grid_resolution=100, density_gradient=0.0, params=None):
    xmin, xmax = float(bbox['xmin']), float(bbox['xmax'])
    ymin, ymax = float(bbox['ymin']), float(bbox['ymax'])
    zmin, zmax = float(bbox['zmin']), float(bbox['zmax'])
    
    if params is None:
        params = {"density_gradient": density_gradient}
    else:
        params = dict(params)
        if "density_gradient" not in params:
            params["density_gradient"] = density_gradient

    Lx = xmax - xmin
    Ly = ymax - ymin
    Lz = zmax - zmin

    # 1. Adaptar cell_size para evitar sobre-densidad en bbox grandes
    cell_size, cap_warning = _capped_cell_size(Lx, Ly, Lz, float(cell_size))

    # 2. Requerimiento de resolución de rejilla adaptado al grosor de pared
    req_voxels_per_cell = max(3.5, 2.0 * cell_size / max(0.4, float(wall_thickness)))
    grid_res_x, grid_res_y, grid_res_z, grid_warning = grid_utils.adaptive_grid_resolution(
        bbox, cell_size, grid_resolution, _MAX_GRID_VOXELS, min_voxels_per_cell=req_voxels_per_cell)

    warnings = [w for w in (cap_warning, grid_warning) if w]
    warning = " ".join(warnings) if warnings else None

    # 3. Centrar coordenadas en el centro del bbox para simetría exacta
    xc = (xmin + xmax) / 2.0
    yc = (ymin + ymax) / 2.0
    zc = (zmin + zmax) / 2.0

    x = np.linspace(xmin - xc, xmax - xc, grid_res_x)
    y = np.linspace(ymin - yc, ymax - yc, grid_res_y)
    z = np.linspace(zmin - zc, zmax - zc, grid_res_z)
    
    X_grid, Y_grid, Z_grid = np.meshgrid(x, y, z, indexing='ij')
    
    # Scale coordinates by 2*pi / local_cell with spatial gradient & attractor support
    scale_field = grid_utils.compute_scale_field(X_grid + xc, Y_grid + yc, Z_grid + zc, bbox, params)
    local_cell = cell_size * scale_field
    k = 2.0 * np.pi / local_cell
        
    X_scaled = k * X_grid
    Y_scaled = k * Y_grid
    Z_scaled = k * Z_grid
    
    # Evaluate selected pattern. Cualquier nombre base admite el sufijo
    # '_sheet' (p.ej. 'neovius_sheet') para el modo lámina/ribbon.
    pattern_name = pattern_name.lower()
    is_sheet_mode = pattern_name.endswith('_sheet')
    base_name = pattern_name[:-len('_sheet')] if is_sheet_mode else pattern_name
    if base_name not in _PATTERN_FUNCS:
        raise ValueError(f"Unknown TPMS pattern: {pattern_name}")
    V = _PATTERN_FUNCS[base_name](X_scaled, Y_scaled, Z_scaled)

    # 4. Isovalor con grosor de pared efectivo protegido contra la resolución del grid
    dx = Lx / (grid_res_x - 1) if grid_res_x > 1 else 1.0
    dy = Ly / (grid_res_y - 1) if grid_res_y > 1 else 1.0
    dz = Lz / (grid_res_z - 1) if grid_res_z > 1 else 1.0
    max_voxel = max(dx, dy, dz)
    effective_wall = max(float(wall_thickness), 0.9 * max_voxel)

    t = (np.pi * effective_wall) / cell_size
    
    # Aplicar Zona Sólida Protegida (Pared Lisa) si solid_mask > 0
    solid_mask = grid_utils.compute_solid_zone_mask(X_grid + xc, Y_grid + yc, Z_grid + zc, bbox, params)
    t_effective = (1.0 - solid_mask) * t if np.any(solid_mask > 0) else t

    if is_sheet_mode:
        # Sheet / Ribbon mode: open single-surface wave strips
        V_solid = t_effective - np.abs(V - 0.5)
    else:
        # Standard solid volume TPMS
        V_solid = t_effective - np.abs(V)
    
    # Pad the voxel grid with negative values to ensure watertightness
    padded = np.pad(V_solid, 1, mode='constant', constant_values=-1.0)
    
    # Use marching_cubes
    if hasattr(measure, 'marching_cubes'):
        marching_fn = measure.marching_cubes
    else:
        marching_fn = measure.marching_cubes_lewiner
        
    verts, faces, normals, values = marching_fn(padded, level=0.0)
    
    # Map back to physical space:
    # Since we padded by 1, verts are shifted by 1.
    verts_physical = np.empty_like(verts)
    verts_physical[:, 0] = xmin + (verts[:, 0] - 1.0) * dx
    verts_physical[:, 1] = ymin + (verts[:, 1] - 1.0) * dy
    verts_physical[:, 2] = zmin + (verts[:, 2] - 1.0) * dz
    
    # Reverse winding order of faces to ensure outward-facing normals (positive volume)
    faces_reversed = faces[:, [0, 2, 1]]

    # ── Post-cleanup: merge duplicate vertices
    tmesh = trimesh.Trimesh(vertices=verts_physical, faces=faces_reversed, process=False)
    tmesh.merge_vertices(merge_tex=False)
    tmesh.remove_unreferenced_vertices()
    
    return tmesh.vertices.astype(np.float32), tmesh.faces.astype(np.int32), warning
