import numpy as np


def adaptive_grid_resolution(bbox: dict, cell_size: float, base_resolution: int,
                              max_voxels: int, min_voxels_per_cell: float = 4.5):
    """Resolución de grid (marching cubes) que resuelve cell_size correctamente
    y se reparte proporcionalmente entre ejes según el bbox, recortada a
    max_voxels si excede el presupuesto de RAM.

    Escala la resolución respetando la preferencia `base_resolution` del usuario/UI:
    resoluciones bajas (25-45) responden en ~0.2s - 1s (ideal borrador/iteración),
    resoluciones medias (50-60) responden en ~1.5s - 3s (equilibrado),
    y resoluciones altas (75-90) responden en ~5s - 9s (máxima calidad de exportación).

    Devuelve (grid_res_x, grid_res_y, grid_res_z, warning: str | None).
    """
    xmin, xmax = float(bbox['xmin']), float(bbox['xmax'])
    ymin, ymax = float(bbox['ymin']), float(bbox['ymax'])
    zmin, zmax = float(bbox['zmin']), float(bbox['zmax'])
    Lx, Ly, Lz = xmax - xmin, ymax - ymin, zmax - zmin
    L_max = max(Lx, Ly, Lz, 1e-9)

    res_factor = float(base_resolution) / 60.0
    effective_min_voxels = max(2.0, min_voxels_per_cell * res_factor)
    req_res = int(np.ceil(effective_min_voxels * L_max / max(float(cell_size), 1e-6)))

    if base_resolution < 60:
        actual_res = min(int(base_resolution), req_res)
    else:
        actual_res = max(int(base_resolution), req_res)

    grid_res_x = max(5, int(np.round(actual_res * (Lx / L_max))))
    grid_res_y = max(5, int(np.round(actual_res * (Ly / L_max))))
    grid_res_z = max(5, int(np.round(actual_res * (Lz / L_max))))

    warning = None
    total_voxels = grid_res_x * grid_res_y * grid_res_z
    if total_voxels > max_voxels:
        scale = (max_voxels / total_voxels) ** (1.0 / 3.0)
        grid_res_x = max(5, int(grid_res_x * scale))
        grid_res_y = max(5, int(grid_res_y * scale))
        grid_res_z = max(5, int(grid_res_z * scale))
        warning = (f"Resolución de grid recortada a {grid_res_x}x{grid_res_y}x{grid_res_z} "
                   f"({total_voxels} vóxels pedidos > límite de {max_voxels}). "
                   f"El patrón puede verse más basto de lo esperado; reduce el tamaño "
                   f"del objeto o aumenta cell_size para recuperar nitidez.")
    return grid_res_x, grid_res_y, grid_res_z, warning


def compute_scale_field(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, bbox: dict, params: dict) -> np.ndarray:
    """Calcula el campo multiplicador de escala de celda local `local_scale`
    combinando el gradiente Z lineal y atrractores puntuales 3D (Point Attractors).

    local_cell = base_cell_size * local_scale
    Valores < 1.0 aumentan la densidad (celdas más pequeñas y apretadas).
    Valores > 1.0 disminuyen la densidad (celdas más grandes y abiertas).
    """
    density_gradient = float(params.get("density_gradient", 0.0))
    zmin = float(bbox.get("zmin", Z.min()))
    zmax = float(bbox.get("zmax", Z.max()))
    
    if density_gradient != 0.0:
        z_norm = (Z - zmin) / (zmax - zmin + 1e-9)
        scale = np.clip(1.0 + density_gradient * z_norm, 0.15, 6.0)
    else:
        scale = np.ones_like(Z, dtype=float)
        
    attractors = list(params.get("attractors", []))
    if not attractors and "attractor_x" in params:
        attractors.append({
            "x": float(params.get("attractor_x", 0.0)),
            "y": float(params.get("attractor_y", 0.0)),
            "z": float(params.get("attractor_z", 0.0)),
            "radius": float(params.get("attractor_radius", 30.0)),
            "strength": float(params.get("attractor_strength", 1.0)),
        })
        
    for att in attractors:
        ax = float(att.get("x", 0.0))
        ay = float(att.get("y", 0.0))
        az = float(att.get("z", 0.0))
        r = max(1.0, float(att.get("radius", 30.0)))
        s = float(att.get("strength", 1.0))
        
        # Distancia 3D al punto atractor
        dist = np.sqrt((X - ax)**2 + (Y - ay)**2 + (Z - az)**2)
        inf = np.clip(1.0 - dist / r, 0.0, 1.0)
        # Smoothstep (transición C1 suave)
        smooth_inf = 3.0 * inf**2 - 2.0 * inf**3
        
        # Atractor: comprime la celda (hace las celdas más pequeñas y densas)
        scale *= (1.0 - 0.7 * s * smooth_inf)

    detractors = list(params.get("detractors", []))
    if not detractors and float(params.get("detractor_radius", 0.0)) > 0.0:
        detractors.append({
            "x": float(params.get("detractor_x", 0.0)),
            "y": float(params.get("detractor_y", 0.0)),
            "z": float(params.get("detractor_z", 0.0)),
            "radius": float(params.get("detractor_radius", 30.0)),
            "strength": float(params.get("detractor_strength", 1.0)),
        })
        
    for det in detractors:
        dx_pt = float(det.get("x", 0.0))
        dy_pt = float(det.get("y", 0.0))
        dz_pt = float(det.get("z", 0.0))
        r = max(1.0, float(det.get("radius", 30.0)))
        s = float(det.get("strength", 1.0))
        
        # Distancia 3D al punto destractor
        dist = np.sqrt((X - dx_pt)**2 + (Y - dy_pt)**2 + (Z - dz_pt)**2)
        inf = np.clip(1.0 - dist / r, 0.0, 1.0)
        smooth_inf = 3.0 * inf**2 - 2.0 * inf**3
        
        # Destractor: expande la celda (hace las celdas más grandes y abiertas)
        scale *= (1.0 + 1.2 * s * smooth_inf)

    return np.clip(scale, 0.15, 6.0)


def compute_solid_zone_mask(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, bbox: dict, params: dict) -> np.ndarray:
    """Calcula la máscara continua [0.0, 1.0] de la Zona Sólida Protegida (Pared Lisa).
    Donde la máscara es 1.0, el patrón de relleno se suprime y se vuelve macizo/liso.
    Donde es 0.0, el patrón actúa con normalidad.

    Parámetros en params:
    - solid_zone_mode: 'off', 'z_linear', 'radial'
    - solid_zone_thickness: Grosor / Ancho de la franja lisa protegida en mm (0 = desactivado)
    - solid_zone_center / solid_zone_radius: Posición central en mm (Z o Radio cilíndrico)
    - solid_zone_angle: Ángulo de inclinación en grados (0° a 90°)
    """
    mode = str(params.get("solid_zone_mode", "off")).lower()
    thickness = float(params.get("solid_zone_thickness", 0.0))
    if mode in ("off", "none", "false") or thickness <= 0.0:
        return np.zeros_like(Z, dtype=float)

    center = float(params.get("solid_zone_center", 0.0))
    angle_deg = float(params.get("solid_zone_angle", 0.0))
    angle_rad = np.radians(np.clip(angle_deg, 0.0, 90.0))
    half_t = max(thickness / 2.0, 0.5)

    if mode == "radial":
        r_target = float(params.get("solid_zone_radius", center))
        dist_xy = np.sqrt(X**2 + Y**2)
        dist = np.abs(dist_xy - r_target)
    else:  # "z_linear" por defecto (franja con ángulo de inclinación 0° a 90°)
        Z_rot = (Z - center) * np.cos(angle_rad) + X * np.sin(angle_rad)
        dist = np.abs(Z_rot)

    t_mask = np.clip(1.0 - dist / half_t, 0.0, 1.0)
    # Transición suave C1 (Smoothstep)
    return 3.0 * t_mask**2 - 2.0 * t_mask**3
