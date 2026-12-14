"""Primitivas geométricas de Delta Studio.

Cada función devuelve (verts: np.ndarray float32 Nx3, faces: np.ndarray int32 Mx3).
Las formas simples usan manifold3d; las torneadas usan un mallado de revolución propio
y luego se convierten a Manifold para aplicar el vaciado booleano.
"""
from __future__ import annotations

import numpy as np
import trimesh
import manifold3d

from engine import boolean_ops


# ── Conversión manifold ↔ numpy ───────────────────────────────────────────────

def to_numpy_mesh(m: manifold3d.Manifold):
    mesh = m.to_mesh()
    verts = np.array(mesh.vert_properties[:, :3], dtype=np.float32)
    faces = np.array(mesh.tri_verts, dtype=np.int32)
    return verts, faces


# ── Núcleo de biselado de aristas (redondeado vs chaflán) ─────────────────────

def _octahedron_manifold(size: float) -> manifold3d.Manifold:
    """Octaedro regular de 'radio' size. Usado como núcleo de Minkowski para
    producir chaflán (corte plano a 45°) en vez de redondeo esférico."""
    s = max(0.01, float(size))
    pts = np.array([
        [ s, 0, 0], [-s, 0, 0],
        [0,  s, 0], [0, -s, 0],
        [0, 0,  s], [0, 0, -s],
    ], dtype=np.float64)
    hull = trimesh.convex.convex_hull(pts)
    return boolean_ops.to_manifold(hull.vertices, hull.faces, repair=True)


def _bevel_kernel(style: str, size: float, segments: int = 32) -> manifold3d.Manifold:
    """Núcleo de Minkowski para biselar aristas/esquinas de cualquier forma:
    esfera → 'round' (redondeado, el comportamiento original), octaedro → 'chamfer'
    (chaflán plano). El tamaño (radio/alcance del bisel) es el mismo parámetro
    en ambos casos, solo cambia la forma del núcleo."""
    if str(style).lower() == "chamfer":
        return _octahedron_manifold(size)
    return manifold3d.Manifold.sphere(radius=max(0.01, float(size)), circular_segments=segments)


# ── Motor de mallado por revolución ──────────────────────────────────────────

def _lathe_solid(r_fn, height: float, n_z: int = 60, n_theta: int = 80, auto_support: bool = False):
    """Revuelve r_fn(z_norm [0..1], theta [0..2π])→radio alrededor del eje Z.
    Devuelve (verts, faces) watertight centrado en el origen."""
    h = float(height)
    zs = np.linspace(0, h, n_z)
    thetas = np.linspace(0, 2 * np.pi, n_theta, endpoint=False)
    N = n_theta

    # 1. Evaluar todos los radios originales
    radii = np.zeros((n_z, N))
    for iz, z in enumerate(zs):
        z_norm = z / max(h, 1e-9)
        for it, t in enumerate(thetas):
            radii[iz, it] = max(1e-4, float(r_fn(z_norm, t)))

    # 2. Aplicar el filtro de auto-soporte descendente (de arriba a abajo)
    if auto_support:
        # Pendiente máxima de voladizo segura: 1.10 (~47.7 grados)
        slope_limit = 1.10
        for iz in range(n_z - 2, -1, -1):
            dz = zs[iz+1] - zs[iz]
            for it in range(N):
                min_allowed_r = radii[iz+1, it] - dz * slope_limit
                if radii[iz, it] < min_allowed_r:
                    radii[iz, it] = min_allowed_r

    # 3. Construir los vértices a partir de los radios resultantes
    verts_list: list[list[float]] = []
    for iz, z in enumerate(zs):
        for it, t in enumerate(thetas):
            r = radii[iz, it]
            verts_list.append([r * np.cos(t), r * np.sin(t), z - h / 2])

    verts = np.array(verts_list, dtype=np.float32)
    faces: list[list[int]] = []

    # Paredes laterales: normal apunta hacia afuera (radial)
    for iz in range(n_z - 1):
        for it in range(N):
            a = iz * N + it
            b = iz * N + (it + 1) % N
            c = (iz + 1) * N + it
            d = (iz + 1) * N + (it + 1) % N
            faces += [[a, b, d], [a, d, c]]

    # Tapa inferior (normal apunta -z)
    bc = len(verts)
    verts = np.vstack([verts, [[0.0, 0.0, -h / 2]]])
    for it in range(N):
        faces.append([bc, (it + 1) % N, it])

    # Tapa superior (normal apunta +z)
    tc = len(verts)
    top0 = (n_z - 1) * N
    verts = np.vstack([verts, [[0.0, 0.0, h / 2]]])
    for it in range(N):
        faces.append([tc, top0 + it, top0 + (it + 1) % N])

    return verts, np.array(faces, dtype=np.int32)


def _to_manifold(r_fn, height: float, n_z: int = 60, n_theta: int = 80, auto_support: bool = False) -> manifold3d.Manifold:
    v, f = _lathe_solid(r_fn, height, n_z, n_theta, auto_support)
    m_mesh = manifold3d.Mesh(
        vert_properties=v.astype(np.float32),
        tri_verts=f.astype(np.uint32),
    )
    return manifold3d.Manifold(mesh=m_mesh)


def _lathe(r_fn, height: float, wall_thickness: float, hollow: bool,
           n_z: int = 60, n_theta: int = 80, auto_support: bool = False,
           wall_thickness_top: float | None = None):
    """Crea forma de revolución, sólida o vaciada.

    Si `wall_thickness_top` se indica (distinto de None), la pared se ahúsa
    linealmente desde `wall_thickness` (base, z_norm=0) hasta `wall_thickness_top`
    (arriba, z_norm=1). Si se omite, la pared es uniforme (comportamiento
    original, sin cambios)."""
    h, wt_bot = float(height), float(wall_thickness)
    wt_top = float(wall_thickness_top) if wall_thickness_top is not None else wt_bot
    outer = _to_manifold(r_fn, h, n_z, n_theta, auto_support)
    if hollow and (wt_bot > 0 or wt_top > 0):
        wt_avg = (wt_bot + wt_top) / 2.0
        inner_h = h - 2 * wt_avg
        if inner_h > 1.0:
            def r_inner(z_norm, theta):
                wt_z = wt_bot + (wt_top - wt_bot) * z_norm
                return max(1e-4, r_fn(z_norm, theta) - wt_z)
            inner = _to_manifold(r_inner, inner_h, n_z, n_theta, auto_support)
            try:
                outer = outer - inner
            except Exception:
                pass  # si el booleano falla, devolver la forma sólida
    return to_numpy_mesh(outer)


# ── Primitivas básicas (manifold3d nativo) ────────────────────────────────────

def _round_manifold(m: manifold3d.Manifold, corner_radius: float, segments: int = 8) -> manifold3d.Manifold:
    """Redondea aristas y esquinas de cualquier Manifold usando inflate (offset 3D).
    Aplica un shrink previo para conservar las dimensiones originales."""
    cr = max(0.0, float(corner_radius))
    if cr < 0.05:
        return m
    # Reducir la forma en cr (inset) y luego inflar en cr (offset)
    # → las esquinas quedan con radio cr sin cambiar el bounding-box neto.
    try:
        shrunk = m.trim_by_half_spaces([])
        # manifold3d >= 2.x: usa offset() directamente si está disponible,
        # si no, empleamos la suma de Minkowski con una esfera pequeña.
        if hasattr(manifold3d.Manifold, 'offset'):
            result = m.offset(-cr).offset(cr, circular_segments=segments * 2)
        else:
            # Fallback: shrink manual + Minkowski implícito vía inflate
            sphere = manifold3d.Manifold.sphere(radius=cr, circular_segments=segments * 4)
            # Escalar el cubo original para dejar margen y luego inflar
            scale = lambda v, k: max(0.01, v - 2.0 * k)
            bb = m.bounding_box()
            sx = scale(bb[3] - bb[0], cr)
            sy = scale(bb[4] - bb[1], cr)
            sz = scale(bb[5] - bb[2], cr)
            small = manifold3d.Manifold.cube(size=(sx, sy, sz), center=True)
            result = small.minkowski_sum(sphere)
    except Exception:
        result = m  # si falla, devolver la forma original sin redondeo
    return result


def box(width=40.0, depth=40.0, height=40.0, wall_thickness=2.0, hollow=False,
        corner_radius=0.0, edge_style="round"):
    w, d, h, wt = float(width), float(depth), float(height), float(wall_thickness)
    cr = float(corner_radius)
    # Limitar corner_radius a la mitad de la dimensión mínima
    cr = max(0.0, min(cr, min(w, d, h) / 2.0 - 0.1))

    if cr >= 0.05:
        # Construir la caja reducida en cr para que tras el bisel
        # se conserven las dimensiones originales.
        inner_w = max(0.1, w - 2.0 * cr)
        inner_d = max(0.1, d - 2.0 * cr)
        inner_h = max(0.1, h - 2.0 * cr)
        base = manifold3d.Manifold.cube(size=(inner_w, inner_d, inner_h), center=True)
        kernel = _bevel_kernel(edge_style, cr)
        try:
            outer = base.minkowski_sum(kernel)
        except Exception:
            outer = manifold3d.Manifold.cube(size=(w, d, h), center=True)
    else:
        outer = manifold3d.Manifold.cube(size=(w, d, h), center=True)

    if hollow and wt > 0:
        in_w, in_d, in_h = w - 2*wt, d - 2*wt, h - 2*wt
        if in_w > 0 and in_d > 0 and in_h > 0:
            # Hueco interior también biselado si procede
            in_cr = max(0.0, cr - wt)
            if in_cr >= 0.05:
                small_w = max(0.1, in_w - 2.0 * in_cr)
                small_d = max(0.1, in_d - 2.0 * in_cr)
                small_h = max(0.1, in_h - 2.0 * in_cr)
                inner_base = manifold3d.Manifold.cube(size=(small_w, small_d, small_h), center=True)
                inner_kernel = _bevel_kernel(edge_style, in_cr)
                try:
                    inner = inner_base.minkowski_sum(inner_kernel)
                except Exception:
                    inner = manifold3d.Manifold.cube(size=(in_w, in_d, in_h), center=True)
            else:
                inner = manifold3d.Manifold.cube(size=(in_w, in_d, in_h), center=True)
            outer = outer - inner
    return to_numpy_mesh(outer)



def sphere(radius=20.0, wall_thickness=2.0, hollow=False, auto_support=False):
    r, wt = float(radius), float(wall_thickness)
    if auto_support:
        def r_fn(z_norm, _theta):
            z_clamped = np.clip(2.0 * z_norm - 1.0, -0.999, 0.999)
            return r * np.sqrt(1.0 - z_clamped**2)
        return _lathe(r_fn, 2*r, wt, hollow, n_z=70, n_theta=90, auto_support=True)
    outer = manifold3d.Manifold.sphere(radius=r, circular_segments=64)
    if hollow and wt > 0 and r - wt > 0:
        outer = outer - manifold3d.Manifold.sphere(radius=r - wt, circular_segments=64)
    return to_numpy_mesh(outer)


def cylinder(radius=18.0, height=40.0, wall_thickness=2.0, hollow=False,
             corner_radius=0.0, edge_style="round", wall_thickness_top=None):
    r, h, wt_bot = float(radius), float(height), float(wall_thickness)
    wt_top = float(wall_thickness_top) if wall_thickness_top is not None else wt_bot
    cr = max(0.0, min(float(corner_radius), min(r, h / 2.0) - 0.1))
    if cr >= 0.05:
        # Cilindro ligeramente más corto → inflar con el núcleo de bisel → bordes redondeados/chaflán
        base = manifold3d.Manifold.cylinder(height=max(0.1, h - 2*cr),
                                            radius_low=max(0.1, r - cr),
                                            radius_high=max(0.1, r - cr),
                                            circular_segments=64, center=True)
        kernel = _bevel_kernel(edge_style, cr)
        try:
            outer = base.minkowski_sum(kernel)
        except Exception:
            outer = manifold3d.Manifold.cylinder(height=h, radius_low=r, radius_high=r,
                                                 circular_segments=64, center=True)
    else:
        outer = manifold3d.Manifold.cylinder(height=h, radius_low=r, radius_high=r,
                                             circular_segments=64, center=True)
    if hollow and (wt_bot > 0 or wt_top > 0):
        # Pared ahusada: radio interior distinto en la base (wt_bot) y arriba (wt_top).
        # El hueco interior se desplaza en Z para que cada extremo conserve su grosor exacto.
        in_r_bot, in_r_top = r - wt_bot, r - wt_top
        in_h = h - wt_bot - wt_top
        if in_r_bot > 0 and in_r_top > 0 and in_h > 1.0:
            in_cr = max(0.0, cr - max(wt_bot, wt_top))
            z_shift = (wt_bot - wt_top) / 2.0
            if in_cr >= 0.05:
                inner_base = manifold3d.Manifold.cylinder(height=max(0.1, in_h - 2*in_cr),
                                                          radius_low=max(0.1, in_r_bot - in_cr),
                                                          radius_high=max(0.1, in_r_top - in_cr),
                                                          circular_segments=64, center=True)
                inner_kernel = _bevel_kernel(edge_style, in_cr)
                try:
                    inner = inner_base.minkowski_sum(inner_kernel)
                except Exception:
                    inner = manifold3d.Manifold.cylinder(height=in_h, radius_low=in_r_bot, radius_high=in_r_top,
                                                         circular_segments=64, center=True)
            else:
                inner = manifold3d.Manifold.cylinder(height=in_h, radius_low=in_r_bot, radius_high=in_r_top,
                                                     circular_segments=64, center=True)
            outer = outer - inner.translate((0.0, 0.0, z_shift))
    return to_numpy_mesh(outer)


def cone(radius_base=20.0, radius_top=0.0, height=40.0, wall_thickness=2.0, hollow=False,
         corner_radius=0.0, edge_style="round", wall_thickness_top=None):
    rb, rt, h, wt_bot = float(radius_base), float(radius_top), float(height), float(wall_thickness)
    wt_top = float(wall_thickness_top) if wall_thickness_top is not None else wt_bot
    cr = max(0.0, min(float(corner_radius), min(rb, h / 2.0) - 0.1))
    if cr >= 0.05 and rt == 0.0:
        # Solo biselar base para conos puros; para troncocono usar forma estándar
        base = manifold3d.Manifold.cylinder(height=max(0.1, h - cr),
                                            radius_low=max(0.1, rb - cr),
                                            radius_high=max(0.05, cr * 0.5),
                                            circular_segments=64, center=True)
        kernel = _bevel_kernel(edge_style, cr)
        try:
            outer = base.minkowski_sum(kernel)
        except Exception:
            outer = manifold3d.Manifold.cylinder(height=h, radius_low=rb, radius_high=rt,
                                                 circular_segments=64, center=True)
    else:
        outer = manifold3d.Manifold.cylinder(height=h, radius_low=rb, radius_high=rt,
                                             circular_segments=64, center=True)
    if hollow and (wt_bot > 0 or wt_top > 0):
        in_rb, in_rt = max(0.0, rb - wt_bot), max(0.0, rt - wt_top)
        in_h = h - wt_bot - wt_top
        if in_h > 0 and (in_rb > 0 or in_rt > 0):
            z_shift = (wt_bot - wt_top) / 2.0
            inner = manifold3d.Manifold.cylinder(
                height=in_h, radius_low=in_rb, radius_high=in_rt,
                circular_segments=64, center=True)
            outer = outer - inner.translate((0.0, 0.0, z_shift))
    return to_numpy_mesh(outer)


def prism(radius=20.0, n_sides=6, height=40.0, wall_thickness=2.0, hollow=False,
          corner_radius=0.0, edge_style="round", wall_thickness_top=None):
    """Prisma de N caras (hexagonal, pentagonal…) con esquinas opcionales biseladas."""
    n = max(3, int(n_sides))
    r, h, wt_bot = float(radius), float(height), float(wall_thickness)
    wt_top = float(wall_thickness_top) if wall_thickness_top is not None else wt_bot
    cr = max(0.0, min(float(corner_radius), min(r, h / 2.0) - 0.1))
    if cr >= 0.05:
        base = manifold3d.Manifold.cylinder(height=max(0.1, h - 2*cr),
                                            radius_low=max(0.1, r - cr),
                                            radius_high=max(0.1, r - cr),
                                            circular_segments=n, center=True)
        kernel = _bevel_kernel(edge_style, cr)
        try:
            outer = base.minkowski_sum(kernel)
        except Exception:
            outer = manifold3d.Manifold.cylinder(height=h, radius_low=r, radius_high=r,
                                                 circular_segments=n, center=True)
    else:
        outer = manifold3d.Manifold.cylinder(height=h, radius_low=r, radius_high=r,
                                             circular_segments=n, center=True)
    if hollow and (wt_bot > 0 or wt_top > 0):
        in_r_bot, in_r_top = r - wt_bot, r - wt_top
        in_h = h - wt_bot - wt_top
        if in_r_bot > 0 and in_r_top > 0 and in_h > 0:
            z_shift = (wt_bot - wt_top) / 2.0
            inner = manifold3d.Manifold.cylinder(
                height=in_h, radius_low=in_r_bot, radius_high=in_r_top,
                circular_segments=n, center=True)
            outer = outer - inner.translate((0.0, 0.0, z_shift))
    return to_numpy_mesh(outer)


def pyramid(radius_base=20.0, radius_top=0.0, n_sides=4, height=40.0, wall_thickness=2.0, hollow=False,
            corner_radius=0.0, edge_style="round", wall_thickness_top=None):
    """Pirámide o tronco de pirámide de N caras (triangular, cuadrangular, pentagonal…)
    con esquinas opcionales biseladas y vaciado."""
    rb, rt, h = float(radius_base), float(radius_top), float(height)
    n = max(3, int(n_sides))
    wt_bot = float(wall_thickness)
    wt_top = float(wall_thickness_top) if wall_thickness_top is not None else wt_bot
    cr = max(0.0, min(float(corner_radius), min(rb, h / 2.0) - 0.1))
    if cr >= 0.05 and rt == 0.0:
        base = manifold3d.Manifold.cylinder(height=max(0.1, h - cr),
                                            radius_low=max(0.1, rb - cr),
                                            radius_high=max(0.05, cr * 0.5),
                                            circular_segments=n, center=True)
        kernel = _bevel_kernel(edge_style, cr)
        try:
            outer = base.minkowski_sum(kernel)
        except Exception:
            outer = manifold3d.Manifold.cylinder(height=h, radius_low=rb, radius_high=rt,
                                                 circular_segments=n, center=True)
    elif cr >= 0.05:
        base = manifold3d.Manifold.cylinder(height=max(0.1, h - 2 * cr),
                                            radius_low=max(0.1, rb - cr),
                                            radius_high=max(0.1, rt - cr),
                                            circular_segments=n, center=True)
        kernel = _bevel_kernel(edge_style, cr)
        try:
            outer = base.minkowski_sum(kernel)
        except Exception:
            outer = manifold3d.Manifold.cylinder(height=h, radius_low=rb, radius_high=rt,
                                                 circular_segments=n, center=True)
    else:
        outer = manifold3d.Manifold.cylinder(height=h, radius_low=rb, radius_high=rt,
                                             circular_segments=n, center=True)
    if hollow and (wt_bot > 0 or wt_top > 0):
        in_rb, in_rt = max(0.0, rb - wt_bot), max(0.0, rt - wt_top)
        in_h = h - wt_bot - wt_top
        if in_h > 0 and (in_rb > 0 or in_rt > 0):
            z_shift = (wt_bot - wt_top) / 2.0
            inner = manifold3d.Manifold.cylinder(
                height=in_h, radius_low=in_rb, radius_high=in_rt,
                circular_segments=n, center=True)
            outer = outer - inner.translate((0.0, 0.0, z_shift))
    return to_numpy_mesh(outer)


def capsule(radius=15.0, height=30.0, wall_thickness=2.0, hollow=False,
            wall_thickness_top=None):
    """Cápsula / píldora: cilindro con extremos semiesféricos (altura total = height + 2*radius)."""
    r, h, wt_bot = float(radius), float(height), float(wall_thickness)
    wt_top = float(wall_thickness_top) if wall_thickness_top is not None else wt_bot
    
    cyl = manifold3d.Manifold.cylinder(height=h, radius_low=r, radius_high=r,
                                       circular_segments=64, center=True)
    s_top = manifold3d.Manifold.sphere(radius=r, circular_segments=64).translate((0.0, 0.0, h / 2.0))
    s_bot = manifold3d.Manifold.sphere(radius=r, circular_segments=64).translate((0.0, 0.0, -h / 2.0))
    outer = cyl + s_top + s_bot
    
    if hollow and (wt_bot > 0 or wt_top > 0):
        in_r_bot, in_r_top = max(0.1, r - wt_bot), max(0.1, r - wt_top)
        in_h = max(0.1, h)
        if in_r_bot > 0 and in_r_top > 0:
            in_cyl = manifold3d.Manifold.cylinder(height=in_h, radius_low=in_r_bot, radius_high=in_r_top,
                                                  circular_segments=64, center=True)
            in_s_top = manifold3d.Manifold.sphere(radius=in_r_top, circular_segments=64).translate((0.0, 0.0, in_h / 2.0))
            in_s_bot = manifold3d.Manifold.sphere(radius=in_r_bot, circular_segments=64).translate((0.0, 0.0, -in_h / 2.0))
            inner = in_cyl + in_s_top + in_s_bot
            z_shift = (wt_bot - wt_top) / 2.0
            outer = outer - inner.translate((0.0, 0.0, z_shift))
    return to_numpy_mesh(outer)



# ── Primitivas torneadas (lathe) ──────────────────────────────────────────────

def vase(radius_base=25.0, neck_radius=12.0, rim_radius=20.0, height=60.0,
         wall_thickness=2.0, hollow=True, auto_support=False, corner_radius=0.0,
         wall_thickness_top=None):
    """Jarrón: base ancha → cuello estrecho → borde abierto.
    Usa interpolación smooth-step cúbica por segmentos y redondeo opcional de bordes."""
    rb, nr, rr, h = float(radius_base), float(neck_radius), float(rim_radius), float(height)
    cr = max(0.0, min(float(corner_radius), min(rb, rr, h / 2.0) - 0.1))

    def _smooth(a, b, t):
        t = max(0.0, min(1.0, t))
        return a + (b - a) * (3 * t**2 - 2 * t**3)

    def get_profile_r(z_norm, current_height, current_cr, current_rb, current_rr):
        if z_norm < 0.55:
            r_val = _smooth(current_rb, nr, z_norm / 0.55)
        else:
            r_val = _smooth(nr, current_rr, (z_norm - 0.55) / 0.45)

        if current_cr >= 0.05:
            cr_norm = current_cr / current_height
            if z_norm < cr_norm:
                z_abs = z_norm * current_height
                r_val = (current_rb - current_cr) + np.sqrt(max(0.0, current_cr**2 - (current_cr - z_abs)**2))
            elif z_norm > 1.0 - cr_norm:
                z_abs = z_norm * current_height
                r_val = (current_rr - current_cr) + np.sqrt(max(0.0, current_cr**2 - (z_abs - (current_height - current_cr))**2))
        return r_val

    def r_outer(z_norm, _theta):
        return get_profile_r(z_norm, h, cr, rb, rr)

    wt_bot = float(wall_thickness)
    wt_top = float(wall_thickness_top) if wall_thickness_top is not None else wt_bot
    outer = _to_manifold(r_outer, h, n_z=70, n_theta=90, auto_support=auto_support)

    if hollow and (wt_bot > 0 or wt_top > 0):
        # Pared ahusada: la base usa wt_bot, el borde/rim usa wt_top.
        inner_h = h - wt_bot - wt_top
        if inner_h > 1.0:
            in_cr = max(0.0, cr - wt_bot)
            in_rb = max(0.1, rb - wt_bot)
            in_rr = max(0.1, rr - wt_top)
            z_shift = (wt_bot - wt_top) / 2.0

            def r_inner(z_norm, _theta):
                return max(1e-4, get_profile_r(z_norm, inner_h, in_cr, in_rb, in_rr))

            inner = _to_manifold(r_inner, inner_h, n_z=70, n_theta=90, auto_support=auto_support)
            try:
                outer = outer - inner.translate((0.0, 0.0, z_shift))
            except Exception:
                pass
    return to_numpy_mesh(outer)


def barrel(radius_base=18.0, radius_mid=28.0, height=50.0, wall_thickness=2.0, hollow=False,
           auto_support=False, wall_thickness_top=None):
    """Barril: más estrecho en los extremos, más ancho en el centro."""
    rb, rm, h = float(radius_base), float(radius_mid), float(height)

    def r_fn(z, _theta):
        return rb + (rm - rb) * np.sin(np.pi * z)

    return _lathe(r_fn, h, float(wall_thickness), hollow, auto_support=auto_support,
                  wall_thickness_top=wall_thickness_top)


def chalice(radius=25.0, stem_radius=5.0, height=65.0, wall_thickness=2.0, hollow=True,
            auto_support=False, wall_thickness_top=None):
    """Cáliz / copa: pie → tallo fino → copa abierta."""
    r, sr, h = float(radius), float(stem_radius), float(height)

    def r_fn(z, _theta):
        if z < 0.08:
            # Pie: se ensancha brevemente y vuelve al tallo
            return sr + (r * 0.6 - sr) * np.sin(np.pi * z / 0.08)
        elif z < 0.42:
            # Tallo fino
            return sr
        else:
            # Copa: smooth-step desde tallo hasta borde
            t = (z - 0.42) / 0.58
            return sr + (r - sr) * (3 * t**2 - 2 * t**3)

    return _lathe(r_fn, h, float(wall_thickness), hollow, n_z=70, n_theta=90,
                  auto_support=auto_support, wall_thickness_top=wall_thickness_top)


def hemisphere(radius=25.0, wall_thickness=2.0, hollow=False, auto_support=False):
    """Hemisferio: cúpula con base plana."""
    R, wt = float(radius), float(wall_thickness)

    def r_fn(z_norm, _theta):
        return max(1e-4, R * np.sqrt(max(0.0, 1.0 - z_norm**2)))

    outer = _to_manifold(r_fn, R, n_z=50, n_theta=80, auto_support=auto_support)
    if hollow and wt > 0:
        Ri = R - wt
        if Ri > 0:
            def r_inner(z_norm, _theta):
                return max(1e-4, Ri * np.sqrt(max(0.0, 1.0 - z_norm**2)))
            inner = _to_manifold(r_inner, Ri, n_z=50, n_theta=80, auto_support=auto_support)
            try:
                outer = outer - inner
            except Exception:
                pass
    return to_numpy_mesh(outer)


def egg(radius_max=22.0, height=50.0, wall_thickness=2.0, hollow=False,
        auto_support=False, wall_thickness_top=None):
    """Huevo / Ovoide: perfil asimétrico suave, más ancho en el tercio inferior."""
    rm, h = float(radius_max), float(height)

    def r_fn(z_norm, _theta):
        z = np.clip(z_norm, 0.0, 1.0)
        base_sin = np.sin(np.pi * z)
        asymmetry = 1.0 + 0.35 * (1.0 - 2.0 * z)
        return max(1e-4, rm * base_sin * asymmetry)

    return _lathe(r_fn, h, float(wall_thickness), hollow, n_z=70, n_theta=90,
                  auto_support=auto_support, wall_thickness_top=wall_thickness_top)



def flower(radius=20.0, petals=6, petal_depth=8.0, height=40.0,
           wall_thickness=2.0, hollow=False, auto_support=False, wall_thickness_top=None):
    """Flor / pétalos: sección transversal sinusoidal."""
    r, pd, h = float(radius), float(petal_depth), float(height)
    n = max(3, int(petals))
    pd = min(pd, r - 1.0)  # no permitir radio negativo

    def r_fn(z_norm, theta):
        # Envolvente: se estrecha ligeramente hacia arriba
        base = r * (1.0 - 0.08 * z_norm)
        amp = pd * (1.0 - 0.15 * z_norm)
        return max(1e-4, base + amp * np.cos(n * theta))

    return _lathe(r_fn, h, float(wall_thickness), hollow, auto_support=auto_support,
                  wall_thickness_top=wall_thickness_top)


def star_prism(outer_radius=22.0, inner_radius=10.0, n_points=6, height=40.0,
               wall_thickness=2.0, hollow=False, wall_thickness_top=None):
    """Prisma estrella: N puntas afiladas."""
    ro, ri, h = float(outer_radius), float(inner_radius), float(height)
    n = max(3, int(n_points))
    sector = 2 * np.pi / n
    half = sector / 2

    def r_fn(z_norm, theta):
        tl = theta % sector
        t = tl / half if tl < half else (sector - tl) / half
        return ri + (ro - ri) * t

    return _lathe(r_fn, h, float(wall_thickness), hollow, wall_thickness_top=wall_thickness_top)


def twisted_prism(radius=22.0, n_sides=6, height=40.0, twist_angle=90.0,
                  wall_thickness=2.0, hollow=False, wall_thickness_top=None):
    """Prisma retorcido: N-gono que rota a lo largo del eje Z."""
    r, h = float(radius), float(height)
    n = max(3, int(n_sides))
    twist_rad = float(twist_angle) * np.pi / 180.0
    sector = 2 * np.pi / n
    half = sector / 2

    def r_fn(z_norm, theta):
        effective = (theta - z_norm * twist_rad) % (2 * np.pi)
        tl = effective % sector - half
        return max(1e-4, r * np.cos(np.pi / n) / max(1e-9, np.cos(tl)))

    return _lathe(r_fn, h, float(wall_thickness), hollow, wall_thickness_top=wall_thickness_top)


def twisted_cone(radius_base=22.0, radius_top=0.0, n_sides=4, height=40.0, twist_angle=90.0,
                 wall_thickness=2.0, hollow=False, wall_thickness_top=None):
    """Cono o pirámide retorcida: N-gono que se ahúsa y rota a lo largo del eje Z."""
    rb, rt, h = float(radius_base), float(radius_top), float(height)
    n = max(3, int(n_sides))
    twist_rad = float(twist_angle) * np.pi / 180.0
    sector = 2 * np.pi / n
    half = sector / 2

    def r_fn(z_norm, theta):
        effective = (theta - z_norm * twist_rad) % (2 * np.pi)
        tl = effective % sector - half
        r_profile = rb + (rt - rb) * z_norm
        return max(1e-4, r_profile * np.cos(np.pi / n) / max(1e-9, np.cos(tl)))

    return _lathe(r_fn, h, float(wall_thickness), hollow, wall_thickness_top=wall_thickness_top)



# ── Formas especiales (mesh directo) ─────────────────────────────────────────

def torus(major_radius=30.0, minor_radius=8.0, n_major: int = 80, n_minor: int = 40):
    """Toro (donut). No admite vaciado (ya es una superficie cerrada)."""
    R, r = float(major_radius), float(minor_radius)
    us = np.linspace(0, 2 * np.pi, n_major, endpoint=False)
    vs = np.linspace(0, 2 * np.pi, n_minor, endpoint=False)

    verts = np.array([
        [(R + r * np.cos(v)) * np.cos(u),
         (R + r * np.cos(v)) * np.sin(u),
         r * np.sin(v)]
        for u in us for v in vs
    ], dtype=np.float32)

    faces: list[list[int]] = []
    for iu in range(n_major):
        for iv in range(n_minor):
            a = iu * n_minor + iv
            b = iu * n_minor + (iv + 1) % n_minor
            c = ((iu + 1) % n_major) * n_minor + iv
            d = ((iu + 1) % n_major) * n_minor + (iv + 1) % n_minor
            faces += [[a, b, d], [a, d, c]]

    return verts, np.array(faces, dtype=np.int32)


def ellipsoid(radius_x=30.0, radius_y=20.0, radius_z=15.0):
    """Elipsoide: esfera escalada en los tres ejes."""
    import trimesh as _trimesh
    mesh = _trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    v = mesh.vertices.astype(np.float32).copy()
    v[:, 0] *= float(radius_x)
    v[:, 1] *= float(radius_y)
    v[:, 2] *= float(radius_z)
    return v, mesh.faces.astype(np.int32)


def icosahedron(radius=20.0, wall_thickness=2.0, hollow=False):
    """Icosaedro regular (poliedro platónico de 20 caras triangulares)."""
    r, wt = float(radius), float(wall_thickness)
    mesh = trimesh.creation.icosphere(subdivisions=0, radius=r)
    outer = boolean_ops.to_manifold(mesh.vertices, mesh.faces, repair=True)
    if hollow and wt > 0 and r - wt > 0.5:
        inner_mesh = trimesh.creation.icosphere(subdivisions=0, radius=r - wt)
        inner = boolean_ops.to_manifold(inner_mesh.vertices, inner_mesh.faces, repair=True)
        try:
            outer = outer - inner
        except Exception:
            pass
    return to_numpy_mesh(outer)



def led_spindle(radius=8.0, height=50.0, turns=6.0, groove_depth=2.0):
    """Eje central LED con una ranura helicoidal procedural para enrollar una tira LED."""
    r, h, t = float(radius), float(height), float(turns)
    
    def r_fn(z_norm, theta):
        # Onda helicoidal: llega a 1 una vez por cada vuelta
        wave = np.cos(theta - 2.0 * np.pi * t * z_norm)
        # Ranura gaussiana de ancho ~0.3 en espacio de fase
        groove = groove_depth * np.exp(-((wave - 1.0) / 0.3) ** 2)
        return max(2.0, r - groove)
        
    outer = _to_manifold(r_fn, h, n_z=100, n_theta=80)
    return to_numpy_mesh(outer)
