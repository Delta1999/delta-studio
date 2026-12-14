"""Fase Lámpara — Luz, conexiones, particionado y BASES CUSTOM AVANZADAS.

Extraído de pipeline.py para mantener el pipeline genérico (base → ops → mesh)
separado de la lógica específica de lámpara (fuente de luz, bayoneta/snap-fit,
cavidades LED, canales de cable y las 4 opciones de bases custom).

Soporta 4 opciones de bases custom integradas:
1. boolean_socket: Zócalo negativo FDM con tolerancia de encaje.
2. organic_footprint: Pedestal de contorno orgánico extruido imitando la pantalla.
3. magnetic_snap: Zócalo negativo con alojamientos encarados para imanes de neodimio.
4. glow_ring: Base flotante con anillo/halo de difusión de luz ambiental.
"""
from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import ConvexHull

from engine import boolean_ops, primitives
from engine.meshio import to_trimesh


def _create_pin(cx: float, cy: float, z: float,
                r_neck: float, theta: float) -> trimesh.Trimesh:
    """Pin cilíndrico de bayoneta, posicionado radialmente sobre el cuello."""
    p = trimesh.creation.cylinder(radius=1.2, height=3.0, sections=12)
    p.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    p.apply_transform(trimesh.transformations.rotation_matrix(theta, [0, 0, 1]))
    p.apply_translation([cx + r_neck * np.cos(theta),
                         cy + r_neck * np.sin(theta), z])
    return p


def _add_spindle(m_mesh, cx: float, cy: float, z_center: float,
                 height: float, radius: float = 8.0,
                 turns: float = 6.0):
    """Añade el soporte helicoidal para tira LED (union) al manifold."""
    sp_v, sp_f = primitives.led_spindle(radius=radius, height=height, turns=turns)
    sp_v = sp_v + np.array([cx, cy, z_center])
    m_spindle = boolean_ops.to_manifold(sp_v, sp_f, repair=True)
    return m_mesh + m_spindle


def _add_bambu_led_cavity(m_mesh, cx: float, cy: float, zmin: float,
                          R_base: float):
    """Resta la cavidad Bambu LED 001 (Ø60mm, 10mm alto), orificio pasacables
    central (Ø20mm) y canal de cable horizontal (Ø6mm) del manifold."""
    disc = trimesh.creation.cylinder(radius=30.0, height=10.0, sections=40)
    disc.apply_translation([cx, cy, zmin + 5.0])
    m_disc = boolean_ops.to_manifold(disc.vertices, disc.faces, repair=True)
    m_mesh = m_mesh - m_disc

    hole = trimesh.creation.cylinder(radius=10.0, height=30.0, sections=20)
    hole.apply_translation([cx, cy, zmin + 15.0])
    m_hole = boolean_ops.to_manifold(hole.vertices, hole.faces, repair=True)
    m_mesh = m_mesh - m_hole

    cable = trimesh.creation.cylinder(radius=3.0, height=R_base + 10.0, sections=12)
    cable.apply_transform(
        trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    cable.apply_translation([cx + R_base / 2.0, cy, zmin + 3.0])
    m_cable = boolean_ops.to_manifold(cable.vertices, cable.faces, repair=True)
    m_mesh = m_mesh - m_cable

    return m_mesh


def _add_magnets(m_mesh, cx: float, cy: float, z_surface: float, z_dir: float,
                 R_mag: float, count: int = 4, diameter: float = 6.2, depth: float = 2.2):
    """Corta huecos cilíndricos para imanes de neodimio en la cara de contacto Z."""
    r_cyl = diameter / 2.0
    angles = [i * (2.0 * np.pi / count) for i in range(count)]
    for angle in angles:
        mag = trimesh.creation.cylinder(radius=r_cyl, height=depth + 0.2, sections=24)
        z_center = z_surface + z_dir * (depth / 2.0)
        mag.apply_translation([cx + R_mag * np.cos(angle),
                               cy + R_mag * np.sin(angle),
                               z_center])
        m_mag = boolean_ops.to_manifold(mag.vertices, mag.faces, repair=True)
        m_mesh = m_mesh - m_mag
    return m_mesh


def _add_glow_ring(m_base, cx: float, cy: float, z_joint: float, R_base: float,
                   glow_width: float = 3.0, glow_height: float = 4.0):
    """Crea una ranura anular exterior y canales radiales de difusión de luz."""
    ring = trimesh.creation.cylinder(radius=R_base, height=glow_height, sections=40)
    ring.apply_translation([cx, cy, z_joint - glow_height / 2.0])
    inner_ring = trimesh.creation.cylinder(radius=max(5.0, R_base - glow_width), height=glow_height + 2.0, sections=40)
    inner_ring.apply_translation([cx, cy, z_joint - glow_height / 2.0])
    
    m_ring = boolean_ops.to_manifold(ring.vertices, ring.faces, repair=True)
    m_inner = boolean_ops.to_manifold(inner_ring.vertices, inner_ring.faces, repair=True)
    m_channel = m_ring - m_inner
    
    m_base = m_base - m_channel

    # 4 ventanas radiales de luz que comunican con el centro
    for angle in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
        win = trimesh.creation.cylinder(radius=glow_height / 2.0, height=R_base + 5.0, sections=12)
        win.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
        win.apply_transform(trimesh.transformations.rotation_matrix(angle, [0, 0, 1]))
        win.apply_translation([cx, cy, z_joint - glow_height / 2.0])
        m_win = boolean_ops.to_manifold(win.vertices, win.faces, repair=True)
        m_base = m_base - m_win

    return m_base


def _create_organic_footprint_mesh(orig_mesh: trimesh.Trimesh, cx: float, cy: float,
                                    zmin: float, z_joint: float,
                                    margin: float = 6.0, sections: int = 48) -> trimesh.Trimesh:
    """Genera un pedestal extruido cuyo perfil 2D imita la envoltura convexa orgànica de la pantalla."""
    pedestal_height = z_joint - zmin
    verts = orig_mesh.vertices
    bottom_verts = verts[verts[:, 2] <= (z_joint + 5.0)]
    if len(bottom_verts) >= 6:
        try:
            verts_2d = bottom_verts[:, :2]
            hull = ConvexHull(verts_2d)
            hull_pts = verts_2d[hull.vertices]
            c_hull = np.mean(hull_pts, axis=0)
            
            dirs = hull_pts - c_hull
            norms = np.linalg.norm(dirs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            expanded_pts = hull_pts + (dirs / norms) * margin

            n = len(expanded_pts)
            v_bot = np.column_stack([expanded_pts, np.full(n, zmin)])
            v_top = np.column_stack([expanded_pts, np.full(n, z_joint)])
            vertices = np.vstack([v_bot, v_top])

            faces = []
            for i in range(n):
                next_i = (i + 1) % n
                b1, b2 = i, next_i
                t1, t2 = i + n, next_i + n
                faces.append([b1, b2, t2])
                faces.append([b1, t2, t1])

            c_bot_idx = len(vertices)
            c_top_idx = len(vertices) + 1
            c_bot = np.array([c_hull[0], c_hull[1], zmin])
            c_top = np.array([c_hull[0], c_hull[1], z_joint])
            vertices = np.vstack([vertices, c_bot, c_top])

            for i in range(n):
                next_i = (i + 1) % n
                faces.append([c_bot_idx, next_i, i])
                faces.append([c_top_idx, i + n, next_i + n])

            pedestal_mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=True)
            if len(pedestal_mesh.faces) > 0:
                return pedestal_mesh
        except Exception as e:
            print(f"Info: cayendo a cilindro adaptativo en footprint orgánico: {e}")

    dists = np.linalg.norm(bottom_verts[:, :2] - np.array([cx, cy]), axis=1) if len(bottom_verts) > 0 else np.array([35.0])
    R_pedestal = float(max(35.0, np.percentile(dists, 95) + margin))
    cyl = trimesh.creation.cylinder(radius=R_pedestal, height=pedestal_height, sections=sections)
    cyl.apply_translation([cx, cy, zmin + pedestal_height / 2.0])
    return cyl


def _build_custom_base(orig_mesh: trimesh.Trimesh, m_mesh, bbox: dict, spec: dict,
                       light_source: str, connection_type: str, export_part: str,
                       R_base: float) -> trimesh.Trimesh:
    """Construye una base personalizada según una de las 4 opciones avanzadas:
    1. boolean_socket: Zócalo negativo FDM.
    2. organic_footprint: Pedestal de contorno orgánico extruido.
    3. magnetic_snap: Zócalo negativo con alojamientos encarados para imanes.
    4. glow_ring: Base flotante con anillo/halo de luz ambiental.
    """
    lamp_cfg = spec.get("lamp") or {}
    custom_cfg = lamp_cfg.get("custom_base") or {}

    socket_clearance = float(custom_cfg.get("socket_clearance", 0.30))
    socket_depth = float(custom_cfg.get("socket_depth", 8.0))
    socket_chamfer = float(custom_cfg.get("socket_chamfer", 1.0))

    footprint_margin = float(custom_cfg.get("footprint_margin", 6.0))
    pedestal_height = float(custom_cfg.get("pedestal_height", 15.0))

    magnet_dia = float(custom_cfg.get("magnet_diameter", 6.2))
    magnet_depth = float(custom_cfg.get("magnet_depth", 2.2))
    magnet_count = int(custom_cfg.get("magnet_count", 4))

    glow_width = float(custom_cfg.get("glow_width", 3.0))
    glow_height = float(custom_cfg.get("glow_height", 4.0))

    cx = (bbox["xmin"] + bbox["xmax"]) / 2.0
    cy = (bbox["ymin"] + bbox["ymax"]) / 2.0
    zmin, zmax = bbox["zmin"], bbox["zmax"]
    h = zmax - zmin

    z_joint = zmin + pedestal_height

    # 1. Cortar en Pantalla (Shade) y Base (Base Raw)
    s_box = trimesh.creation.box(
        extents=[(bbox["xmax"] - bbox["xmin"]) * 2.5,
                 (bbox["ymax"] - bbox["ymin"]) * 2.5, h + 50.0])
    s_box.apply_translation([cx, cy, z_joint + (h + 50.0) / 2.0])
    m_s_box = boolean_ops.to_manifold(s_box.vertices, s_box.faces, repair=True)

    m_shade = m_mesh ^ m_s_box
    m_base_raw = m_mesh - m_s_box

    # 2. Generar cuerpo del pedestal según el modo
    if connection_type == "organic_footprint":
        pedestal_trimesh = _create_organic_footprint_mesh(orig_mesh, cx, cy, zmin, z_joint, margin=footprint_margin)
        m_base = boolean_ops.to_manifold(pedestal_trimesh.vertices, pedestal_trimesh.faces, repair=True)
        R_pedestal = max(R_base + footprint_margin, 35.0)
    else:
        R_pedestal = max(R_base + 3.0, 35.0)
        base_body = trimesh.creation.cylinder(radius=R_pedestal, height=pedestal_height, sections=48)
        base_body.apply_translation([cx, cy, zmin + pedestal_height / 2.0])
        m_base_cyl = boolean_ops.to_manifold(base_body.vertices, base_body.faces, repair=True)
        m_base = m_base_raw + m_base_cyl

    # 3. Zócalo Negativo FDM
    scale_factor = 1.0 + (socket_clearance / max(R_base, 10.0))
    s_cut_box = trimesh.creation.box(
        extents=[(bbox["xmax"] - bbox["xmin"]) * 2.2,
                 (bbox["ymax"] - bbox["ymin"]) * 2.2, socket_depth * 2.0])
    s_cut_box.apply_translation([cx, cy, z_joint + socket_depth])
    m_s_cut_box = boolean_ops.to_manifold(s_cut_box.vertices, s_cut_box.faces, repair=True)

    m_socket_part = m_shade ^ m_s_cut_box
    v_sock, f_sock = boolean_ops.from_manifold(m_socket_part)
    if len(v_sock) > 0:
        v_sock_dil = v_sock.copy()
        v_sock_dil[:, 0] = cx + (v_sock[:, 0] - cx) * scale_factor
        v_sock_dil[:, 1] = cy + (v_sock[:, 1] - cy) * scale_factor
        m_socket_dil = boolean_ops.to_manifold(v_sock_dil, f_sock, repair=True)
        m_base = m_base - m_socket_dil

    if socket_chamfer > 0:
        chamfer = trimesh.creation.cone(radius=R_pedestal, height=socket_chamfer * 2.0, radius2=max(5.0, R_pedestal - socket_chamfer), sections=40)
        chamfer.apply_translation([cx, cy, z_joint])
        m_chamfer = boolean_ops.to_manifold(chamfer.vertices, chamfer.faces, repair=True)
        m_base = m_base - m_chamfer

    # 4. Fijación Magnética (Opción 3)
    if connection_type == "magnetic_snap" or custom_cfg.get("magnetic_enable"):
        R_mag = max(R_base - 8.0, 15.0)
        m_base = _add_magnets(m_base, cx, cy, z_joint, z_dir=-1.0, R_mag=R_mag,
                             count=magnet_count, diameter=magnet_dia, depth=magnet_depth)
        m_shade = _add_magnets(m_shade, cx, cy, z_joint, z_dir=1.0, R_mag=R_mag,
                              count=magnet_count, diameter=magnet_dia, depth=magnet_depth)

    # 5. Anillo Halo de Luz Ambient (Opción 4)
    if connection_type == "glow_ring" or custom_cfg.get("glow_ring_enable"):
        m_base = _add_glow_ring(m_base, cx, cy, z_joint, R_pedestal,
                               glow_width=glow_width, glow_height=glow_height)

    # 6. Inyectar cavidad de luz
    if light_source == "spindle":
        sp_h = zmax - z_joint
        m_base = _add_spindle(m_base, cx, cy, z_joint + sp_h / 2.0, sp_h, turns=max(2.0, sp_h / 10.0))
    elif light_source == "bambu_led":
        m_base = _add_bambu_led_cavity(m_base, cx, cy, zmin, R_base)

    # 7. Retornar según la parte solicitada
    if export_part == "shade":
        mesh = to_trimesh(*boolean_ops.from_manifold(m_shade))
        if len(mesh.vertices) > 0:
            mesh.apply_translation([0.0, 0.0, -mesh.bounds[0][2]])
    elif export_part == "base":
        mesh = to_trimesh(*boolean_ops.from_manifold(m_base))
        if len(mesh.vertices) > 0:
            mesh.apply_translation([0.0, 0.0, -mesh.bounds[0][2]])
    else:
        mesh = to_trimesh(*boolean_ops.from_manifold(m_shade + m_base))

    return mesh


def _build_connection(m_mesh, bbox: dict, spec: dict, light_source: str,
                      connection_type: str, export_part: str,
                      R_base: float) -> trimesh.Trimesh:
    """Corta la malla en shade + base con cuello, pines de bayoneta/slots,
    inyecta fuente de luz en la base y devuelve la parte solicitada."""
    cx = (bbox["xmin"] + bbox["xmax"]) / 2.0
    cy = (bbox["ymin"] + bbox["ymax"]) / 2.0
    zmin, zmax = bbox["zmin"], bbox["zmax"]
    h = zmax - zmin
    z_joint = zmin + 15.0

    base_cfg = spec.get("base", {})
    base_type = base_cfg.get("type", "")
    base_params = base_cfg.get("params", {})
    hollow = False
    wt = 2.5
    if base_type == "assembly":
        parts_list = base_params.get("parts", [])
        if parts_list:
            first_part = parts_list[0]
            first_params = first_part.get("params", {})
            hollow = first_params.get("hollow", False)
            wt = float(first_params.get("wall_thickness",
                                        first_params.get("wall", 2.5)))
    else:
        hollow = base_params.get("hollow", False)
        wt = float(base_params.get("wall_thickness",
                                   base_params.get("wall", 2.5)))

    if hollow and wt > 0:
        R_neck = R_base - wt + 0.6
    else:
        R_neck = R_base - 3.4
    R_neck = max(R_neck, 5.0)

    if light_source == "bambu_led":
        R_neck = max(R_neck, 32.0)

    s_box = trimesh.creation.box(
        extents=[(bbox["xmax"] - bbox["xmin"]) * 2.2,
                 (bbox["ymax"] - bbox["ymin"]) * 2.2, h])
    s_box.apply_translation([cx, cy, z_joint + h / 2.0])
    m_s_box = boolean_ops.to_manifold(s_box.vertices, s_box.faces, repair=True)
    m_shade = m_mesh ^ m_s_box
    m_base = m_mesh - m_s_box

    neck = trimesh.creation.cylinder(radius=R_neck, height=8.0, sections=40)
    neck.apply_translation([cx, cy, z_joint + 4.0])
    m_neck = boolean_ops.to_manifold(neck.vertices, neck.faces, repair=True)
    m_base = m_base + m_neck
    m_shade = m_shade - m_neck

    angles = [0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0]
    for angle in angles:
        pin = _create_pin(cx, cy, z_joint + 4.0, R_neck, angle)
        m_pin = boolean_ops.to_manifold(pin.vertices, pin.faces, repair=True)
        m_base = m_base + m_pin

        slot_parts = []
        vc = trimesh.creation.cylinder(radius=1.6, height=7.0, sections=16)
        vc.apply_translation([cx + R_neck * np.cos(angle),
                              cy + R_neck * np.sin(angle), z_joint + 2.5])
        slot_parts.append(vc)
        if connection_type == "bayonet":
            for angle_deg in range(1, 21, 3):
                angle_rad = angle + np.radians(angle_deg)
                hc = trimesh.creation.cylinder(radius=1.6, height=3.2, sections=12)
                hc.apply_translation([cx + R_neck * np.cos(angle_rad),
                                      cy + R_neck * np.sin(angle_rad),
                                      z_joint + 4.0])
                slot_parts.append(hc)

        m_slot = None
        for part in slot_parts:
            m_part = boolean_ops.to_manifold(part.vertices, part.faces, repair=True)
            if m_slot is None:
                m_slot = m_part
            else:
                m_slot = m_slot + m_part
        m_shade = m_shade - m_slot

    if light_source == "spindle":
        sp_h = zmax - z_joint
        m_base = _add_spindle(m_base, cx, cy, z_joint + sp_h / 2.0, sp_h,
                              turns=max(2.0, sp_h / 10.0))
    elif light_source == "bambu_led":
        m_base = _add_bambu_led_cavity(m_base, cx, cy, zmin, R_base)

    if export_part == "shade":
        mesh = to_trimesh(*boolean_ops.from_manifold(m_shade))
        if len(mesh.vertices) > 0:
            mesh.apply_translation([0.0, 0.0, -mesh.bounds[0][2]])
    elif export_part == "base":
        mesh = to_trimesh(*boolean_ops.from_manifold(m_base))
        if len(mesh.vertices) > 0:
            mesh.apply_translation([0.0, 0.0, -mesh.bounds[0][2]])
    else:
        mesh = to_trimesh(*boolean_ops.from_manifold(m_shade + m_base))

    return mesh


def _build_solid(m_mesh, bbox: dict, spec: dict, light_source: str,
                 R_base: float) -> trimesh.Trimesh:
    """Conexión sólida (una sola pieza): inyecta la fuente de luz directamente."""
    cx = (bbox["xmin"] + bbox["xmax"]) / 2.0
    cy = (bbox["ymin"] + bbox["ymax"]) / 2.0
    zmin = bbox["zmin"]
    h = bbox["zmax"] - zmin

    if light_source == "spindle":
        sp_cfg = spec.get("lamp") or {}
        sp_r = float(sp_cfg.get("spindle_radius", 8.0))
        sp_turns = float(sp_cfg.get("spindle_turns", 6.0))
        m_mesh = _add_spindle(m_mesh, cx, cy, zmin + h / 2.0, h,
                              radius=sp_r, turns=sp_turns)
    elif light_source == "bambu_led":
        m_mesh = _add_bambu_led_cavity(m_mesh, cx, cy, zmin, R_base)

    return to_trimesh(*boolean_ops.from_manifold(m_mesh))


def apply_lamp_features(mesh: trimesh.Trimesh, spec: dict,
                        bbox: dict) -> trimesh.Trimesh:
    """Aplica las funcionalidades de lámpara sobre la malla resuelta."""
    lamp_cfg = spec.get("lamp") or {}
    light_source = lamp_cfg.get("light_source", "none")
    connection_type = lamp_cfg.get("connection_type", "solid")
    export_part = lamp_cfg.get("export_part", "all")

    if lamp_cfg.get("spindle_enable", False) and light_source == "none":
        light_source = "spindle"

    custom_types = ("boolean_socket", "organic_footprint", "magnetic_snap", "glow_ring")
    
    if light_source == "none" and connection_type not in ("bayonet", "snap_fit") and connection_type not in custom_types:
        return mesh

    h = bbox["zmax"] - bbox["zmin"]
    if h <= 20.0:
        return mesh

    cx = (bbox["xmin"] + bbox["xmax"]) / 2.0
    cy = (bbox["ymin"] + bbox["ymax"]) / 2.0
    zmin = bbox["zmin"]

    verts = mesh.vertices
    bottom_verts = verts[verts[:, 2] <= (zmin + 5.0)]
    if len(bottom_verts) > 0:
        dists = np.linalg.norm(bottom_verts[:, :2] - np.array([cx, cy]), axis=1)
        R_base = float(np.percentile(dists, 95))
    else:
        R_base = 35.0

    m_mesh = boolean_ops.to_manifold(mesh.vertices, mesh.faces, repair=True)

    if connection_type in custom_types:
        return _build_custom_base(mesh, m_mesh, bbox, spec, light_source,
                                 connection_type, export_part, R_base)
    elif connection_type in ("bayonet", "snap_fit"):
        return _build_connection(m_mesh, bbox, spec, light_source,
                                 connection_type, export_part, R_base)
    else:
        return _build_solid(m_mesh, bbox, spec, light_source, R_base)
