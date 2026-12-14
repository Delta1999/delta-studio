"""Generador de G-code non-planar para Delta Studio.

Portado de textureforge/gcode_generator.py.
Genera una espiral de pared cilíndrica con offset Z de patrón,
calibrada para Artillery Sidewinder X1 / Klipper.

Uso típico:
    cfg = GcodeConfig(radius_base=40, height=60, pattern="facets", ...)
    gcode_str = generate_nonplanar_gcode(cfg)
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

try:
    import noise as _noise
    _HAS_NOISE = True
except ImportError:
    _HAS_NOISE = False


@dataclass
class GcodeConfig:
    # Posición en la cama (center x/y)
    cx: float = 150.0
    cy: float = 150.0

    # Velocidades e impresora
    print_speed: int = 30       # mm/s
    travel_speed: int = 120     # mm/s
    nozzle_temp: int = 215
    bed_temp: int = 60
    layer_height: float = 0.3
    line_width: float = 0.6
    flow_pct: float = 100.0
    nozzle_diameter: float = 0.4
    nozzle_style: str = "standard" # standard | pointed

    # Geometría
    shape: str = "circle"       # circle | polygon | star | scallop
    n_sides: int = 6
    star_inner_ratio: float = 0.5
    radius_base: float = 40.0
    radius_top: float = 40.0
    height: float = 50.0
    profile: str = "cylinder"   # cylinder | cone | barrel | sphere | vase

    # Modificadores
    twist: float = 0.0          # grados/mm de giro
    tilt: float = 0.0

    # Paredes
    wall_count: int = 1
    wall_spacing: float = 0.65

    # Suelo / tapa
    floor_enable: bool = True
    floor_thickness: float = 0.9
    cap_enable: bool = False
    cap_thickness: float = 0.9

    # Modo de impresión y parámetros artísticos (estilo FullControl)
    print_mode: str = "planar"  # planar | nonplanar_texture | nonplanar_artistic
    artistic_amplitude: float = 0.0
    artistic_frequency: float = 4.0
    artistic_phase: float = 0.0

    # Patrón
    pattern: str = "smooth"
    pattern_amplitude: float = 1.5
    pattern_frequency: float = 8.0
    pattern_param_2: float = 6.0
    rim_height: float = 3.0
    pattern_fade: float = 0.2

    # Resolución
    radial_segments: int = 120


PATTERN_NAMES = [
    "smooth", "facets", "ribs", "stripes", "weave", "grid", "diamonds",
    "dots", "scales", "chevron", "hexagonal", "gyroid_surface", "noise",
    "arches",
]

PROFILE_NAMES = ["cylinder", "cone", "barrel", "sphere", "hemisphere", "vase", "chalice"]
SHAPE_NAMES = ["circle", "polygon", "star", "scallop"]


# ── Perfil de sección transversal ────────────────────────────────────────────

def _profile_radius(z_norm: float, cfg: GcodeConfig) -> float:
    rb, rt = cfg.radius_base, cfg.radius_top
    p = cfg.profile.lower()
    if p == "cylinder":
        return rb
    if p in ("cone", "truncated_cone"):
        return rb + z_norm * (rt - rb)
    if p == "barrel":
        return rb + (rt - rb) * np.sin(np.pi * z_norm)
    if p == "sphere":
        return rb * np.sin(np.pi * z_norm) + 0.1
    if p == "hemisphere":
        return rb * np.sqrt(max(0.0, 1.0 - z_norm ** 2))
    if p == "vase":
        return rb * (1.0 - 0.2 * np.sin(3 * np.pi * z_norm) - 0.15 * z_norm)
    if p == "chalice":
        if z_norm < 0.15:
            r_scale = 1.0 - (z_norm / 0.15) * 0.5
        elif z_norm < 0.45:
            r_scale = 0.5
        else:
            t = (z_norm - 0.45) / 0.55
            r_scale = 0.5 + t * t * 0.7
        return rb * r_scale
    return rb


def _cross_section(theta: float, cfg: GcodeConfig) -> Tuple[float, float]:
    shape = cfg.shape.lower()
    if shape == "polygon":
        n = max(3, cfg.n_sides)
        alpha = 2 * np.pi / n
        theta_local = (theta + np.pi / n) % alpha - np.pi / n
        r = np.cos(np.pi / n) / np.cos(theta_local)
        return r * np.cos(theta), r * np.sin(theta)
    if shape == "star":
        n = max(3, cfg.n_sides)
        alpha = np.pi / n
        tl = theta % (2 * alpha)
        if tl < alpha:
            r = 1.0 - (tl / alpha) * (1.0 - cfg.star_inner_ratio)
        else:
            r = cfg.star_inner_ratio + ((tl - alpha) / alpha) * (1.0 - cfg.star_inner_ratio)
        return r * np.cos(theta), r * np.sin(theta)
    if shape == "scallop":
        r = 1.0 + 0.12 * np.cos(cfg.n_sides * theta)
        return r * np.cos(theta), r * np.sin(theta)
    return np.cos(theta), np.sin(theta)


# ── Offset Z de patrón ────────────────────────────────────────────────────────

def _smoothstep(a: float, b: float, x: float) -> float:
    if b <= a:
        return 0.0 if x < a else 1.0
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3.0 - 2.0 * t)


def _pattern_z_offset(theta: float, z_norm: float, z_actual: float,
                       cfg: GcodeConfig) -> float:
    pat = cfg.pattern.lower()
    amp = cfg.pattern_amplitude
    freq = cfg.pattern_frequency
    p2 = cfg.pattern_param_2

    if pat == "smooth" or amp == 0:
        return 0.0
    if pat == "facets":
        return amp * np.sin(freq * theta)
    if pat == "ribs":
        return amp * np.sin(2 * np.pi * z_actual / max(p2, 1.0))
    if pat == "stripes":
        phase = theta / (2 * np.pi) + z_actual * p2 / 100.0
        f = (phase * freq) % 1.0
        return amp * max(0.0, np.sin(np.pi * f * 2.0))
    if pat == "weave":
        return amp * np.sin(freq * theta) * np.sin(p2 * 2 * np.pi * z_actual / 30.0)
    if pat == "grid":
        return amp * max(np.sin(freq * theta), np.sin(2 * np.pi * z_actual / max(p2, 1.0)))
    if pat == "diamonds":
        return amp * abs(np.sin(freq * theta) * np.sin(2 * np.pi * z_actual / max(p2, 1.0)))
    if pat == "dots":
        px = (theta / (2 * np.pi) * freq) % 1.0 - 0.5
        py = (z_actual / max(p2, 1.0)) % 1.0 - 0.5
        return amp * np.exp(-((px ** 2 + py ** 2) / 0.0625))
    if pat == "scales":
        row = np.floor(z_actual / max(p2, 2.0))
        dx = (theta / (2 * np.pi) * freq + (row % 2) * 0.5) % 1.0 - 0.5
        dy = (z_actual / max(p2, 2.0)) % 1.0 - 0.5
        return amp * max(0.0, 1.0 - (dx ** 2 + (dy + 0.3) ** 2) * 2.5)
    if pat == "chevron":
        val = np.sin(2 * np.pi * (
            z_actual / max(p2, 4.0) + abs((theta / (2 * np.pi) * freq) % 1.0 - 0.5)))
        return amp * val
    if pat == "hexagonal":
        px = theta / (2 * np.pi) * freq
        py = z_actual / max(p2, 5.0)
        gx, gy = np.floor(px), np.floor(py * np.sqrt(3.0))
        dist = 1.0
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                cy2 = gy + dy
                cx2 = gx + dx + 0.5 * (cy2 % 2)
                d = (px - cx2) ** 2 + (py - cy2 / np.sqrt(3.0)) ** 2
                dist = min(dist, d)
        return amp * (1.0 - np.clip(np.sqrt(dist) / 0.5, 0, 1))
    if pat == "gyroid_surface":
        R = max(cfg.radius_base, 1.0)
        x = R * np.cos(theta)
        y = R * np.sin(theta)
        k = freq / R
        kz = 2 * np.pi / max(p2, 5.0)
        val = (np.sin(k * x) * np.cos(k * y) +
               np.sin(k * y) * np.cos(kz * z_actual) +
               np.sin(kz * z_actual) * np.cos(k * x))
        return amp * val * 0.5
    if pat == "noise" and _HAS_NOISE:
        val = _noise.pnoise2(theta / (2 * np.pi) * freq, z_actual / 10.0, octaves=3)
        return amp * float(val)
    if pat == "arches":
        val = np.maximum(0.0, np.sin(freq * theta)) ** 1.5
        return amp * val
    return 0.0


# ── Generación principal ──────────────────────────────────────────────────────

def validate_gcode_config(cfg: GcodeConfig):
    R = cfg.radius_base
    pm = cfg.print_mode.lower()
    
    if pm != "planar":
        pattern_active = pm in ("nonplanar_texture", "nonplanar_artistic") and cfg.pattern.lower() != "smooth"
        A = cfg.pattern_amplitude if pattern_active else 0.0
        f = cfg.pattern_frequency
        
        # Amplitud y frecuencia combinadas si está activo el modo artístico
        A_art = cfg.artistic_amplitude if pm == "nonplanar_artistic" else 0.0
        f_art = cfg.artistic_frequency
        
        max_slope = (A * f + A_art * f_art) / R
        if max_slope > 0:
            slope_angle_deg = np.arctan(max_slope) * 180.0 / np.pi
            limit = 60.0 if cfg.nozzle_style == "pointed" else 40.0
            if slope_angle_deg > limit:
                raise ValueError(
                    f"[Sección G-code] La inclinación de la trayectoria no-planar ({slope_angle_deg:.1f}°) es demasiado pronunciada "
                    f"y la boquilla ({cfg.nozzle_style}) chocaría con la pieza (límite: {limit:.1f}°). "
                    f"Solución: reduce la 'Amplitud mm', la 'Frecuencia' o la 'Amplitud Artística', o usa una boquilla 'Puntiaguda'."
                )
            
    # Límites de altura de capa y ancho de línea basados en el diámetro de la boquilla
    nozzle_dia = cfg.nozzle_diameter
    if cfg.layer_height > 1.6 * nozzle_dia:
        raise ValueError(
            f"[Sección G-code] La altura de capa ({cfg.layer_height:.2f}mm) es demasiado alta "
            f"para una boquilla de {nozzle_dia:.2f}mm (máximo recomendado: {1.6 * nozzle_dia:.2f}mm). "
            f"Solución: reduce el valor en el campo 'Capa mm'."
        )
    if cfg.layer_height < 0.08:
        raise ValueError(
            f"[Sección G-code] La altura de capa ({cfg.layer_height:.2f}mm) es inferior al mínimo físico de 0.08mm. "
            f"Solución: incrementa el valor en el campo 'Capa mm'."
        )
    if cfg.line_width > 2.5 * nozzle_dia:
        raise ValueError(
            f"[Sección G-code] El ancho de línea ({cfg.line_width:.2f}mm) es excesivo para una boquilla de {nozzle_dia:.2f}mm "
            f"(máximo recomendado: {2.5 * nozzle_dia:.2f}mm). "
            f"Solución: reduce el diámetro de boquilla o ajusta los parámetros de extrusión."
        )
    if cfg.line_width < 0.8 * nozzle_dia:
        raise ValueError(
            f"[Sección G-code] El ancho de línea ({cfg.line_width:.2f}mm) es demasiado delgado para una boquilla de {nozzle_dia:.2f}mm "
            f"(mínimo recomendado: {0.8 * nozzle_dia:.2f}mm). "
            f"Solución: aumenta el ancho de extrusión."
        )


def generate_nonplanar_gcode(cfg: GcodeConfig) -> str:
    """Devuelve el G-code como string."""
    validate_gcode_config(cfg)
    FIL_AREA = np.pi * (1.75 / 2.0) ** 2
    epm = (cfg.line_width * cfg.layer_height) / FIL_AREA * (cfg.flow_pct / 100.0)

    lines: List[str] = []
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    lines += [
        f"; Delta Studio — G-code non-planar · {ts}",
        f"; shape={cfg.shape}  profile={cfg.profile}  pattern={cfg.pattern}",
        f"; r_base={cfg.radius_base}  h={cfg.height}  amp={cfg.pattern_amplitude}",
        f"M104 S{cfg.nozzle_temp}",
        f"M140 S{cfg.bed_temp}",
        f"M109 S{cfg.nozzle_temp}",
        f"M190 S{cfg.bed_temp}",
        "G28", "G92 E0", "M83 ; relative extrusion",
        "G1 X10 Y10 Z0.3 F3000",
        "G1 X100 Y10 E10 F1500 ; prime line",
        "G92 E0",
        "M204 S500", "M205 X8 Y8",
    ]

    # ── Suelo ─────────────────────────────────────────────────────────────────
    if cfg.floor_enable:
        n_floor = max(0, int(cfg.floor_thickness / cfg.layer_height))
        for li in range(n_floor):
            z = (li + 1) * cfg.layer_height
            z_norm = z / cfg.height
            r_z = _profile_radius(z_norm, cfg)
            ring_step = cfg.line_width
            n_rings = int(np.ceil(r_z / ring_step))
            lines.append(f"; floor layer {li + 1}")
            for ri in range(n_rings, 0, -1):
                s = min(ri * ring_step / r_z, 1.0)
                if s < 0.01:
                    continue
                steps = max(20, int(cfg.radial_segments * s))
                tw = cfg.twist * (np.pi / 180.0) * z
                for i in range(steps + 1):
                    theta = i * 2 * np.pi / steps
                    xc, yc = _cross_section(theta + tw, cfg)
                    x = cfg.cx + r_z * s * xc
                    y = cfg.cy + r_z * s * yc
                    if i == 0:
                        lines.append(f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} F{cfg.travel_speed * 60}")
                    else:
                        tprev = (i - 1) * 2 * np.pi / steps
                        xcp, ycp = _cross_section(tprev + tw, cfg)
                        xp = cfg.cx + r_z * s * xcp
                        yp = cfg.cy + r_z * s * ycp
                        dist = np.hypot(x - xp, y - yp)
                        lines.append(
                            f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} E{dist * epm:.5f} F{cfg.print_speed * 60}")

    # ── Espiral de pared ──────────────────────────────────────────────────────
    z_start = cfg.floor_thickness if cfg.floor_enable else 0.0
    h_walls = cfg.height - z_start
    if h_walls > 0:
        loops = int(h_walls / cfg.layer_height)
        ppl = cfg.radial_segments
        lines.append(f"; wall spiral: {loops} loops, {cfg.wall_count} walls")

        for loop_idx in range(loops):
            for w_idx in range(cfg.wall_count - 1, -1, -1):
                offset_r = w_idx * cfg.wall_spacing
                direction = 1 if w_idx % 2 == 0 else -1
                pts: List[Tuple[float, float, float, float]] = []

                for pt in range(ppl + 1):
                    frac = (loop_idx + pt / ppl) / loops
                    theta = direction * pt * 2 * np.pi / ppl % (2 * np.pi)
                    z_curr = z_start + frac * h_walls
                    z_norm = z_curr / cfg.height
                    tw = cfg.twist * (np.pi / 180.0) * z_curr
                    theta_tw = theta + tw

                    xc, yc = _cross_section(theta_tw, cfg)
                    r_z = _profile_radius(z_norm, cfg)
                    r_wall = max(0.1, r_z - offset_r)

                    # Envolvente para fade en suelo y rim
                    top_from_top = cfg.height - z_curr
                    env = min(
                        _smoothstep(0.0, cfg.rim_height, z_curr - z_start),
                        _smoothstep(0.0, cfg.rim_height + cfg.pattern_fade * 10, top_from_top),
                    )
                    
                    pm = cfg.print_mode.lower()
                    if pm == "planar":
                        z_off = 0.0
                    else:
                        z_off_pat = _pattern_z_offset(theta_tw, z_norm, z_curr, cfg) if pm in ("nonplanar_texture", "nonplanar_artistic") else 0.0
                        z_off_art = 0.0
                        if pm == "nonplanar_artistic":
                            z_off_art = cfg.artistic_amplitude * np.sin(cfg.artistic_frequency * theta_tw + cfg.artistic_phase * np.pi / 180.0)
                        z_off = (z_off_pat + z_off_art) * env
                        
                    pts.append((cfg.cx + r_wall * xc, cfg.cy + r_wall * yc, z_curr + z_off, z_off))

                for i, (x, y, z, z_off) in enumerate(pts):
                    if i == 0 and loop_idx == 0:
                        lines.append(f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} F{cfg.travel_speed * 60}")
                    elif i == 0:
                        lines.append(f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} F{cfg.travel_speed * 60}")
                    else:
                        xp, yp, zp, zp_off = pts[i - 1]
                        dist = np.sqrt((x - xp) ** 2 + (y - yp) ** 2 + (z - zp) ** 2)
                        
                        # Modulación dinámica de ancho de línea y flujo basada en el patrón
                        is_nonplanar = pm != "planar"
                        if is_nonplanar and cfg.pattern.lower() != "smooth" and cfg.pattern_amplitude > 0:
                            factor = max(0.0, z_off / cfg.pattern_amplitude)
                            w_dyn = cfg.line_width * (1.0 + 0.6 * factor)
                            epm_dyn = (w_dyn * cfg.layer_height) / FIL_AREA * (cfg.flow_pct / 100.0)
                        else:
                            epm_dyn = epm
                        
                        lines.append(
                            f"G1 X{x:.3f} Y{y:.3f} Z{z:.3f} E{dist * epm_dyn:.5f} F{cfg.print_speed * 60}")
                    if loop_idx == 1 and i == 1:
                        lines.append("M106 S255 ; fan on")

    # ── Postámbulo ────────────────────────────────────────────────────────────
    lines += [
        "M106 S0", "G91", "G1 E-2 F3000 ; retract",
        "G1 Z10 F3000", "G90", "G1 X10 Y290 F8000 ; park",
        "M104 S0", "M140 S0", "M84",
    ]
    return "\n".join(lines) + "\n"
