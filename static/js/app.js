import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';

// ── Esquemas de parámetros ────────────────────────────────────────────────────
// [clave, etiqueta, tipo ('num'|'bool'|'select'), valor_por_defecto (u opciones si es 'select')]
// edge_style: 'round' (redondeado, por defecto) | 'chamfer' (chaflán plano). Solo en
// formas con corner_radius (box/cylinder/cone/prism) — vase y las torneadas no lo soportan.
// wall_thickness_top: grosor de pared arriba (si se omite, pared uniforme = wall_thickness).
// No aplica a box/sphere/hemisphere (offset interior no ligado a un eje Z de revolución).
const BASE_PARAMS = {
  // Básicas
  box:          [['width','Ancho','num',40],['depth','Fondo','num',40],['height','Alto','num',40],
                 ['corner_radius','Radio esquinas mm','num',0],
                 ['edge_style','Estilo borde','select',['round','chamfer']],
                 ['wall_thickness','Pared mm','num',2],['hollow','Hueco','bool',false]],
  sphere:       [['radius','Radio','num',20],
                 ['wall_thickness','Pared mm','num',2],['hollow','Hueco','bool',false]],
  cylinder:     [['radius','Radio','num',18],['height','Alto','num',40],
                 ['corner_radius','Radio esquinas mm','num',0],
                 ['edge_style','Estilo borde','select',['round','chamfer']],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  cone:         [['radius_base','R base','num',20],['radius_top','R cima','num',0],
                 ['height','Alto','num',40],
                 ['corner_radius','Radio esquinas mm','num',0],
                 ['edge_style','Estilo borde','select',['round','chamfer']],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  prism:        [['radius','Radio','num',20],['n_sides','Lados','num',6],['height','Alto','num',40],
                 ['corner_radius','Radio esquinas mm','num',0],
                 ['edge_style','Estilo borde','select',['round','chamfer']],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  pyramid:      [['radius_base','R base','num',20],['radius_top','R cima','num',0],
                 ['n_sides','Lados','num',4],['height','Alto','num',40],
                 ['corner_radius','Radio esquinas mm','num',0],
                 ['edge_style','Estilo borde','select',['round','chamfer']],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  capsule:      [['radius','Radio','num',15],['height','Alto cuerpo','num',30],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  // Torneadas
  vase:         [['radius_base','R base','num',25],['neck_radius','R cuello','num',12],
                 ['rim_radius','R borde','num',20],['height','Alto','num',60],
                 ['corner_radius','Radio esquinas mm','num',0],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (borde)','num',2],
                 ['hollow','Hueco','bool',true]],
  barrel:       [['radius_base','R extremo','num',18],['radius_mid','R centro','num',28],
                 ['height','Alto','num',50],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  chalice:      [['radius','Radio copa','num',25],['stem_radius','R tallo','num',5],
                 ['height','Alto','num',65],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',true]],
  hemisphere:   [['radius','Radio','num',25],
                 ['wall_thickness','Pared mm','num',2],['hollow','Hueco','bool',false]],
  egg:          [['radius_max','R máximo','num',22],['height','Alto','num',50],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  // Perfiles
  flower:       [['radius','Radio','num',20],['petals','Pétalos','num',6],
                 ['petal_depth','Prof. pétalo','num',8],['height','Alto','num',40],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  star_prism:   [['outer_radius','R exterior','num',22],['inner_radius','R interior','num',10],
                 ['n_points','Puntas','num',6],['height','Alto','num',40],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  twisted_prism:[['radius','Radio','num',22],['n_sides','Lados','num',6],['height','Alto','num',40],
                 ['twist_angle','Giro °','num',90],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  twisted_cone: [['radius_base','R base','num',22],['radius_top','R cima','num',0],
                 ['n_sides','Lados','num',4],['height','Alto','num',40],
                 ['twist_angle','Giro °','num',90],
                 ['wall_thickness','Pared mm (base)','num',2],
                 ['wall_thickness_top','Pared mm (arriba)','num',2],
                 ['hollow','Hueco','bool',false]],
  // Especiales
  torus:        [['major_radius','Radio mayor','num',30],['minor_radius','Radio tubo','num',8]],
  ellipsoid:    [['radius_x','Radio X','num',30],['radius_y','Radio Y','num',20],
                 ['radius_z','Radio Z','num',15]],
  icosahedron:  [['radius','Radio','num',20],
                 ['wall_thickness','Pared mm','num',2],['hollow','Hueco','bool',false]],
};

const OP_DEFS = {
  tpms: {
    title: 'TPMS',
    modes: ['infill', 'shell_open', 'shell_negative', 'frame_only', 'surface_texture'],
    fields: [
      ['pattern', 'Patrón', 'select', [
        'gyroid', 'gyroid_sheet',
        'schwartz_p', 'schwartz_p_sheet',
        'schwartz_d', 'schwartz_d_sheet',
        'neovius', 'neovius_sheet',
        'lidinoid', 'lidinoid_sheet',
        'iwp', 'iwp_sheet',
        'fischer_koch_s', 'fischer_koch_s_sheet',
        'pmy', 'pmy_sheet',
        'split_p', 'split_p_sheet',
        'frd', 'frd_sheet',
      ]],
      ['cell_size', 'Celda mm', 'num', 6],
      ['wall_thickness', 'Pared mm', 'num', 1.2],
      ['pattern_thickness', 'Espesor infill mm (0=macizo)', 'num', 0],
      ['infill_percent', 'Porcentaje de relleno % (0=manual)', 'num', 0],
      ['density_gradient', 'Gradiente Z (-2 a 2)', 'num', 0],
      ['attractor_radius', 'Radio Atractor mm (0=off)', 'num', 0],
      ['attractor_strength', 'Fuerza Atractor (-1 a 1)', 'num', 1.0],
      ['attractor_x', 'Atractor X mm', 'num', 0],
      ['attractor_y', 'Atractor Y mm', 'num', 0],
      ['attractor_z', 'Atractor Z mm', 'num', 0],
      ['detractor_radius', 'Radio Destractor mm (0=off)', 'num', 0],
      ['detractor_strength', 'Fuerza Destractor (0 a 2)', 'num', 1.0],
      ['detractor_x', 'Destractor X mm', 'num', 0],
      ['detractor_y', 'Destractor Y mm', 'num', 0],
      ['detractor_z', 'Destractor Z mm', 'num', 0],
      ['solid_zone_mode', 'Zona Lisa (Pared maciza)', 'select', ['off', 'z_linear', 'radial']],
      ['solid_zone_thickness', 'Grosor Zona Lisa mm', 'num', 0],
      ['solid_zone_center', 'Centro Z Zona Lisa mm', 'num', 0],
      ['solid_zone_radius', 'Radio Radial Zona Lisa mm', 'num', 0],
      ['solid_zone_angle', 'Ángulo Inclinación (0-90°)', 'num', 0],
      ['rim', 'Borde mm', 'num', 0],
      ['boundaries', 'Invertir (Paredes/Líneas)', 'bool', false],
      ['resolution', 'Resolución', 'num', 50],
      ['shell_wall', 'Grosor pared (shell_negative) mm', 'num', 2.0],
    ],
  },
  lattice: {
    title: 'Lattice',
    modes: ['infill', 'shell_open', 'shell_negative', 'frame_only'],
    // strut_diameter aplica a bcc/octet/diamond/kelvin/kagome (struts cilíndricos/SDF);
    // wall_thickness aplica a honeycomb/girih (celdas hexagonales/estrellas, como
    // TPMS). Se muestran ambos campos siempre — el backend usa el que
    // corresponda según 'kind' (ver pipeline._thickness_key_for_op).
    fields: [
      ['kind', 'Tipo', 'select', ['bcc', 'octet', 'diamond', 'honeycomb', 'kelvin', 'kagome', 'girih']],
      ['cell_size', 'Celda mm', 'num', 8],
      ['strut_diameter', 'Strut mm (bcc/octet/diamond/kelvin/kagome)', 'num', 1.5],
      ['wall_thickness', 'Pared mm (honeycomb/girih)', 'num', 1.2],
      ['pattern_thickness', 'Espesor infill mm (0=macizo)', 'num', 0],
      ['infill_percent', 'Porcentaje de relleno % (0=manual)', 'num', 0],
      ['density_gradient', 'Gradiente Z (-2 a 2)', 'num', 0],
      ['attractor_radius', 'Radio Atractor mm (0=off)', 'num', 0],
      ['attractor_strength', 'Fuerza Atractor (-1 a 1)', 'num', 1.0],
      ['attractor_x', 'Atractor X mm', 'num', 0],
      ['attractor_y', 'Atractor Y mm', 'num', 0],
      ['attractor_z', 'Atractor Z mm', 'num', 0],
      ['detractor_radius', 'Radio Destractor mm (0=off)', 'num', 0],
      ['detractor_strength', 'Fuerza Destractor (0 a 2)', 'num', 1.0],
      ['detractor_x', 'Destractor X mm', 'num', 0],
      ['detractor_y', 'Destractor Y mm', 'num', 0],
      ['detractor_z', 'Destractor Z mm', 'num', 0],
      ['solid_zone_mode', 'Zona Lisa (Pared maciza)', 'select', ['off', 'z_linear', 'radial']],
      ['solid_zone_thickness', 'Grosor Zona Lisa mm', 'num', 0],
      ['solid_zone_center', 'Centro Z Zona Lisa mm', 'num', 0],
      ['solid_zone_radius', 'Radio Radial Zona Lisa mm', 'num', 0],
      ['solid_zone_angle', 'Ángulo Inclinación (0-90°)', 'num', 0],
      ['rim', 'Borde mm', 'num', 0],
      ['boundaries', 'Invertir (Paredes/Líneas)', 'bool', false],
      ['shell_wall', 'Grosor pared (shell_negative) mm', 'num', 2.0],
    ],
  },
  voronoi: {
    title: 'Voronoi (lattice)',
    modes: ['infill', 'shell_open', 'shell_negative', 'frame_only'],
    fields: [
      ['kind', 'Tipo', 'select', ['standard', 'spiral']],
      ['n_cells', 'Celdas', 'num', 40],
      ['strut_diameter', 'Strut mm', 'num', 1.5],
      ['pattern_thickness', 'Espesor infill mm (0=macizo)', 'num', 0],
      ['seed', 'Semilla', 'num', 42],
      ['infill_percent', 'Porcentaje de relleno % (0=manual)', 'num', 0],
      ['density_gradient', 'Gradiente Z (-2 a 2)', 'num', 0],
      ['attractor_radius', 'Radio Atractor mm (0=off)', 'num', 0],
      ['attractor_strength', 'Fuerza Atractor (-1 a 1)', 'num', 1.0],
      ['attractor_x', 'Atractor X mm', 'num', 0],
      ['attractor_y', 'Atractor Y mm', 'num', 0],
      ['attractor_z', 'Atractor Z mm', 'num', 0],
      ['detractor_radius', 'Radio Destractor mm (0=off)', 'num', 0],
      ['detractor_strength', 'Fuerza Destractor (0 a 2)', 'num', 1.0],
      ['detractor_x', 'Destractor X mm', 'num', 0],
      ['detractor_y', 'Destractor Y mm', 'num', 0],
      ['detractor_z', 'Destractor Z mm', 'num', 0],
      ['solid_zone_mode', 'Zona Lisa (Pared maciza)', 'select', ['off', 'z_linear', 'radial']],
      ['solid_zone_thickness', 'Grosor Zona Lisa mm', 'num', 0],
      ['solid_zone_center', 'Centro Z Zona Lisa mm', 'num', 0],
      ['solid_zone_radius', 'Radio Radial Zona Lisa mm', 'num', 0],
      ['solid_zone_angle', 'Ángulo Inclinación (0-90°)', 'num', 0],
      ['rim', 'Borde mm', 'num', 0],
      ['boundaries', 'Invertir (Paredes/Líneas)', 'bool', false],
      ['shell_wall', 'Grosor pared (shell_negative) mm', 'num', 2.0],
    ],
  },
  organic: {
    title: 'Voronoi orgánico',
    // shell_open = perforaciones pasantes; surface_texture = relieve/grabado
    // superficial (no atraviesa la pared) — se mantiene disponible a propósito.
    modes: ['shell_open', 'shell_negative', 'surface_texture'],
    fields: [
      ['seed', 'Semilla', 'num', 4242],
      ['density', 'Densidad', 'num', 160],
      ['inset', 'Inset mm', 'num', 0.9],
      ['rim', 'Borde mm', 'num', 6],
      ['wall', 'Pared mm', 'num', 2],
      ['boundaries', 'Invertir (Paredes/Líneas)', 'bool', false],
      ['density_gradient', 'Gradiente Z (-2 a 2)', 'num', 0],
      ['attractor_radius', 'Radio Atractor mm (0=off)', 'num', 0],
      ['attractor_strength', 'Fuerza Atractor (-1 a 1)', 'num', 1.0],
      ['attractor_x', 'Atractor X mm', 'num', 0],
      ['attractor_y', 'Atractor Y mm', 'num', 0],
      ['attractor_z', 'Atractor Z mm', 'num', 0],
      ['detractor_radius', 'Radio Destractor mm (0=off)', 'num', 0],
      ['detractor_strength', 'Fuerza Destractor (0 a 2)', 'num', 1.0],
      ['detractor_x', 'Destractor X mm', 'num', 0],
      ['detractor_y', 'Destractor Y mm', 'num', 0],
      ['detractor_z', 'Destractor Z mm', 'num', 0],
      ['shell_wall', 'Grosor pared (shell_negative) mm', 'num', 2.0],
    ],
  },
  texture: {
    title: 'Textura',
    modes: ['surface'],
    fields: [
      ['pattern', 'Patrón', 'select', [
        'checkerboard', 'stripes_vertical', 'stripes_horizontal',
        'hex_grid', 'triangles', 'dots', 'chevron',
        'perlin_noise', 'voronoi_cells', 'wood_grain', 'marble',
        'scales', 'dunes', 'weave_pattern', 'knitted', 'canvas',
        'herringbone', 'brick', 'diamond_plate', 'corrugated',
        'cobblestone', 'swirls', 'starry', 'waves',
      ]],
      ['projection', 'Proyección', 'select', ['cylindrical', 'triplanar', 'spherical']],
      ['amplitude', 'Amplitud mm', 'num', 1.5],
      ['frequency', 'Frecuencia', 'num', 8],
      ['resolution', 'Resolución', 'num', 128],
    ],
  },
  voronoi_skin: {
    title: 'Voronoi tallado (piel)',
    // Celdas Voronoi 3D reales talladas en la superficie via SDF + marching
    // cubes (funciona en cualquier forma, incl. cajas — a diferencia de
    // "Voronoi orgánico", que proyecta radialmente). frame = cáscara
    // perforada (red de aristas, tipo pantalla de lámpara); carve = grabado
    // superficial sobre la pieza sólida, sin atravesarla (tipo piedra
    // tallada). Ninguno se combina con boolean_ops como el resto de ops —
    // la propia op decide el resultado final.
    modes: ['frame', 'carve'],
    fields: [
      ['cell_size', 'Celda mm', 'num', 8],
      ['wall_thickness', 'Pared/grieta mm', 'num', 1.5],
      ['shell_thickness', 'Cáscara/grabado mm', 'num', 2.7],
      ['jitter', 'Variación (0-1)', 'num', 0.5],
      ['density_gradient', 'Gradiente Z (-2 a 2)', 'num', 0],
      ['seed', 'Semilla', 'num', 42],
      ['resolution', 'Resolución', 'num', 50],
    ],
  },
  phyllotaxis: {
    title: 'Filotaxis (Fibonacci)',
    modes: ['perforation', 'relief_out', 'relief_in'],
    fields: [
      ['face', 'Cara', 'select', ['front', 'back', 'left', 'right', 'top', 'bottom', 'sides', 'all']],
      ['n_points', 'Número de puntos', 'num', 120],
      ['spacing', 'Espaciado mm', 'num', 4.0],
      ['radius', 'Radio de herramienta mm', 'num', 2.0],
    ],
  },
};

const PRESETS = [
  {
    name: 'Gyroid',
    base: { type: 'sphere', params: { radius: 22 } },
    ops: [{ type: 'tpms', mode: 'infill', params: { pattern: 'gyroid', cell_size: 6, wall_thickness: 1.2, resolution: 90 } }],
  },
  {
    name: 'BCC Box',
    base: { type: 'box', params: { width: 40, depth: 40, height: 40 } },
    ops: [{ type: 'lattice', mode: 'infill', params: { kind: 'bcc', cell_size: 8, strut_diameter: 1.5 } }],
  },
  {
    name: 'Voronoi',
    base: { type: 'sphere', params: { radius: 25 } },
    ops: [{ type: 'voronoi', mode: 'infill', params: { n_cells: 40, strut_diameter: 1.5, seed: 42 } }],
  },
  {
    name: 'Voronoi orgánico',
    base: { type: 'cylinder', params: { radius: 25, height: 60, wall_thickness: 2, hollow: false } },
    ops: [{ type: 'organic', mode: 'shell_open',
            params: { seed: 4242, density: 160, inset: 0.9, rim: 6, wall: 2 } }],
  },
];

let ops = [];
let currentUuid = null;
let quality = 'balanced';

// ── STL subido como forma base ────────────────────────────────────────────────
// El backend cachea la malla subida bajo un uuid (services/session.py, 8
// entradas máx); aquí guardamos una copia acotada de la última previsualización
// por ref para poder redibujarla en undo/redo sin volver a pedirla al servidor
// (no hay endpoint para releer una malla cacheada por uuid, solo generar).
const UPLOAD_CACHE_MAX = 4;
const uploadCache = new Map(); // ref (uuid) -> {positions, indices, stats, gate, filename}
let uploadedRef = null;
let uploadedFilename = null;

function cacheUpload(ref, entry) {
  uploadCache.set(ref, entry);
  if (uploadCache.size > UPLOAD_CACHE_MAX) uploadCache.delete(uploadCache.keys().next().value);
}

function assemblySafeOptionsHtml(html) {
  // El ensamblaje no soporta piezas type=="upload" (preview_part()/_build_base()
  // no lo manejan) — se excluye del <select> clonado para piezas.
  const tmp = document.createElement('select');
  tmp.innerHTML = html;
  tmp.querySelectorAll('option[data-no-assembly]').forEach(o => o.remove());
  return tmp.innerHTML;
}

// ── Ensamblaje: piezas base con transform + modo de combinación ──────────────
const PART_MODES = ['union', 'difference', 'intersection'];
const TRANSFORM_FIELDS = [
  ['x', 'X mm'], ['y', 'Y mm'], ['z', 'Z mm'],
  ['rx', 'Rot X°'], ['ry', 'Rot Y°'], ['rz', 'Rot Z°'],
  ['scale', 'Escala'],
];
function defaultTransform() { return { x: 0, y: 0, z: 0, rx: 0, ry: 0, rz: 0, scale: 1 }; }

let assemblyMode = false;
let parts = [];

function defaultPartParams(type) {
  const params = {};
  (BASE_PARAMS[type] || []).forEach(([k, , kind, v]) => {
    if (kind === 'bool') params[k] = !!v;
    else if (kind === 'select') params[k] = v[0];
    else params[k] = v;
  });
  return params;
}

// ── Historial undo/redo ───────────────────────────────────────────────────────
let histPast = [];
let histFuture = [];
const HIST_MAX = 20;

function snapshotState() {
  return JSON.parse(JSON.stringify({ ops, base: readBase(), assemblyMode, parts }));
}

function readBase() {
  const t = document.getElementById('base-type').value;
  if (t === 'upload') return { type: 'upload', ref: uploadedRef };
  const params = {};
  (BASE_PARAMS[t] || []).forEach(([k, , kind]) => {
    const el = document.getElementById('base-' + k);
    if (!el) return;
    if (kind === 'bool') params[k] = el.checked ? 1 : 0;
    else if (kind === 'select') params[k] = el.value;
    else params[k] = parseFloat(el.value);
  });
  return { type: t, params };
}

function formatStats(s) {
  return `▸ ${s.faces.toLocaleString()} caras · ${s.vertices.toLocaleString()} vértices\n` +
    `▸ estanca: ${s.watertight ? 'sí' : 'no'}` +
    (s.volume_cm3 ? `\n▸ volumen: ${s.volume_cm3.toFixed(1)} cm³` : '');
}

// Restaura la previsualización de un STL subido tras undo/redo. Si el ref ya
// no está en uploadCache (se subieron >4 STL distintos desde entonces), no
// intentamos adivinar la malla: mejor avisar que reproducirla mal.
function restoreUploadSnap(ref) {
  uploadedRef = ref || null;
  const nameEl = document.getElementById('upload-filename');
  const cached = uploadedRef && uploadCache.get(uploadedRef);
  if (cached) {
    uploadedFilename = cached.filename;
    showMesh(cached.positions, cached.indices);
    currentUuid = uploadedRef;
    document.getElementById('stats').textContent = formatStats(cached.stats);
    renderGateBadge(cached.gate);
    if (nameEl) nameEl.textContent = cached.filename;
  } else {
    uploadedFilename = null;
    renderGateBadge(null);
    if (nameEl) nameEl.textContent = 'Sube el STL de nuevo para ver este estado.';
  }
}

function pushHistory() {
  histPast.push(snapshotState());
  if (histPast.length > HIST_MAX) histPast.shift();
  histFuture = [];
  updateToolbar();
}

function applySnap(snap) {
  document.getElementById('base-type').value = snap.base.type;
  renderBaseParams();
  (BASE_PARAMS[snap.base.type] || []).forEach(([k, , kind]) => {
    const el = document.getElementById('base-' + k);
    if (el && snap.base.params[k] !== undefined) {
      if (kind === 'bool') el.checked = !!snap.base.params[k];
      else el.value = snap.base.params[k];
    }
  });
  if (snap.base.type === 'upload') restoreUploadSnap(snap.base.ref);
  ops = snap.ops;
  parts = snap.parts || [];
  setAssemblyMode(!!snap.assemblyMode);
  renderOps();
  renderParts();
  updateToolbar();
}

function undo() {
  if (!histPast.length) return;
  histFuture.push(snapshotState());
  applySnap(histPast.pop());
}

function redo() {
  if (!histFuture.length) return;
  histPast.push(snapshotState());
  applySnap(histFuture.pop());
}

function updateToolbar() {
  document.getElementById('btn-undo').disabled = !histPast.length;
  document.getElementById('btn-redo').disabled = !histFuture.length;
}

function applyPreset(idx) {
  const p = PRESETS[idx];
  if (!p) return;
  pushHistory();
  // Si hay un STL subido activo, un preset solo debería aportar el patrón
  // (ops) — sobrescribir también la base descartaría en silencio el STL del
  // usuario (bug real: "subo un STL, pulso un preset, Delta Studio pasa del
  // STL y usa la esfera del preset"). Sin STL activo, el preset se comporta
  // como siempre: reemplaza también la forma base.
  const hasUploadedBase = document.getElementById('base-type').value === 'upload' && uploadedRef;
  if (!hasUploadedBase) {
    document.getElementById('base-type').value = p.base.type;
    renderBaseParams();
    (BASE_PARAMS[p.base.type] || []).forEach(([k]) => {
      const el = document.getElementById('base-' + k);
      if (el && p.base.params[k] !== undefined) el.value = p.base.params[k];
    });
  }
  ops = p.ops.map(o => JSON.parse(JSON.stringify(o)));
  renderOps();
  setStatus(hasUploadedBase
    ? `Preset: ${p.name} (patrón aplicado sobre tu STL subido)`
    : 'Preset: ' + p.name);
}

// ── Three.js (aislado: un fallo de WebGL no debe romper la UI) ────────────────
const viewport = document.getElementById('viewport');
// Sombreado suave global (flatShading:false); las aristas duras se preservan
// vértice a vértice mediante toCreasedNormals en showMesh(), así que superficies
// curvas (esfera, cilindro) quedan lisas y solo los bordes CSG afilados se ven planos.
const localClipPlane = new THREE.Plane(new THREE.Vector3(0, -1, 0), 999999);
let clippingMode = false;
const material = new THREE.MeshStandardMaterial({ color: 0xdedede, metalness: 0.1, roughness: 0.65, flatShading: false });
material.clippingPlanes = [localClipPlane];
let scene = null, camera = null, renderer = null, controls = null, meshObj = null, viewerOk = false;
let hemiLight = null, dirLight = null;
let lampShadowMode = false;
let lampBulb = null;
let lampPointLight = null;
let roomBox = null;

function initViewer() {
  try {
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(45, 1, 0.1, 5000);
    camera.position.set(60, 50, 80);
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.localClippingEnabled = true;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    viewport.appendChild(renderer.domElement);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;

    hemiLight = new THREE.HemisphereLight(0xffffff, 0x222222, 1.1);
    scene.add(hemiLight);
    dirLight = new THREE.DirectionalLight(0xffffff, 1.6);
    dirLight.position.set(40, 80, 60);
    scene.add(dirLight);
    scene.add(new THREE.GridHelper(200, 20, 0x333333, 0x1c1c1c));

    window.addEventListener('resize', resize);
    new ResizeObserver(resize).observe(viewport);
    renderer.domElement.addEventListener('pointerdown', onPointerDown, true);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerUp);
    viewerOk = true;
    requestAnimationFrame(resize);
    animate();
  } catch (e) {
    viewport.innerHTML = '<div style="color:#8a8a8a;padding:24px;font-size:12px">' +
      'Visor 3D no disponible (WebGL desactivado en este navegador).<br>' +
      'La generación y descarga de STL funcionan igualmente.</div>' +
      '<span class="vp-badge">DELTA STUDIO · sin WebGL</span>';
    console.warn('Visor 3D deshabilitado:', e.message);
  }
}

function resize() {
  if (!viewerOk) return;
  const rect = viewport.getBoundingClientRect();
  const w = rect.width || viewport.clientWidth;
  const h = rect.height || viewport.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}

function animate() {
  if (!viewerOk) return;
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}

// Offset de centrado aplicado a la última malla mostrada (en coordenadas
// Three.js, tras el giro Z-up -> Y-up) — el toolpath del G-code necesita el
// mismo offset para alinearse visualmente con la pieza.
let lastCenterOffset = new THREE.Vector3();

function showMesh(positions, indices) {
  if (!viewerOk) return;
  if (meshObj) { scene.remove(meshObj); meshObj.geometry.dispose(); }
  clearSelectionHandles();
  clearPartGroups();
  selectedPartIndex = -1;
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geo.setIndex(indices);
  // El motor Python (manifold3d/trimesh) genera con Z como eje "arriba";
  // Three.js usa Y como eje "arriba" por convención. Sin este giro la pieza
  // aparece tumbada 90° en el visor.
  geo.rotateX(-Math.PI / 2);
  geo.computeVertexNormals();
  // Umbral de 35°: por debajo se promedian normales (superficies curvas lisas,
  // p.ej. los ~5.6° entre facetas de una esfera de 64 segmentos); por encima
  let creased = geo;
  try {
    if (typeof toCreasedNormals === 'function') {
      creased = toCreasedNormals(geo, THREE.MathUtils.degToRad(35));
    }
  } catch (err) {
    console.warn('toCreasedNormals fallback:', err);
  }
  creased.computeBoundingBox();
  creased.boundingBox.getCenter(lastCenterOffset);
  creased.center();
  creased.computeBoundingBox();

  // Configurar los límites del slider Z en el visor a partir de los límites reales de la malla
  const box = creased.boundingBox;
  const slider = document.getElementById('lamp-light-z');
  if (slider) {
    const minVal = Math.round(box.min.y + 5);
    const maxVal = Math.round(box.max.y - 5);
    slider.min = minVal;
    slider.max = maxVal;
    const defaultVal = Math.round((minVal + maxVal) / 2);
    slider.value = defaultVal;
    const valSpan = document.getElementById('lamp-light-z-val');
    if (valSpan) valSpan.innerText = defaultVal;
  }

  // Configurar los límites del slider Z de corte en el visor
  const clipSlider = document.getElementById('lamp-clip-z');
  if (clipSlider) {
    const minVal = Math.round(box.min.y);
    const maxVal = Math.round(box.max.y);
    clipSlider.min = minVal;
    clipSlider.max = maxVal;
    const defaultVal = Math.round((minVal + maxVal) / 2);
    clipSlider.value = defaultVal;
    const clipValSpan = document.getElementById('lamp-clip-z-val');
    if (clipValSpan) clipValSpan.innerText = defaultVal;
  }

  meshObj = new THREE.Mesh(creased, material);
  meshObj.castShadow = lampShadowMode;
  meshObj.receiveShadow = false;
  scene.add(meshObj);
  
  // Visualizaciones y simulaciones WebGL adicionales
  updateOverhangVisualization();
  updateMaterialTranslucency();

  creased.computeBoundingSphere();
  const r = creased.boundingSphere.radius || 30;
  camera.position.set(r * 1.6, r * 1.3, r * 2.0);
  controls.target.set(0, 0, 0);
  updateClippingPlane();
  clearToolpath();
}

function updateLampShadowSimulation() {
  if (!viewerOk) return;

  const toggle = document.getElementById('lamp-shadow-toggle');
  lampShadowMode = toggle.checked;

  const container = document.getElementById('light-z-container');
  if (container) {
    container.style.display = lampShadowMode ? 'grid' : 'none';
  }

  // Actualizar la propiedad castShadow de la malla o piezas existentes
  if (meshObj) {
    meshObj.castShadow = lampShadowMode;
    meshObj.receiveShadow = false;
    meshObj.material.needsUpdate = true;
  }
  partGroups.forEach(g => {
    if (g) {
      g.children.forEach(c => {
        if (c.isMesh && !c.userData.isSelectionHelper) {
          c.castShadow = lampShadowMode;
          c.receiveShadow = false;
          c.material.needsUpdate = true;
        }
      });
    }
  });

  if (lampShadowMode) {
    // 1. Atenuar luces del entorno para simular habitación a oscuras
    if (hemiLight) hemiLight.intensity = 0.05;
    if (dirLight) dirLight.intensity = 0.0;

    // 2. Determinar centro para la bombilla virtual
    const zSlider = document.getElementById('lamp-light-z');
    const zVal = zSlider ? parseFloat(zSlider.value) : 0;
    const bulbPos = new THREE.Vector3(0, zVal, 0);

    // 3. Crear bombilla física (esfera emisora de luz)
    if (!lampBulb) {
      const bulbGeo = new THREE.SphereGeometry(3, 16, 16);
      const bulbMat = new THREE.MeshBasicMaterial({ color: 0xffdd88 });
      lampBulb = new THREE.Mesh(bulbGeo, bulbMat);
      scene.add(lampBulb);
    }
    lampBulb.position.copy(bulbPos);
    lampBulb.visible = true;

    // 4. Crear luz puntual para proyectar sombras
    if (!lampPointLight) {
      lampPointLight = new THREE.PointLight(0xffaa44, 3, 500, 1.0);
      lampPointLight.castShadow = true;
      lampPointLight.shadow.mapSize.width = 1024;
      lampPointLight.shadow.mapSize.height = 1024;
      lampPointLight.shadow.bias = -0.002;
      scene.add(lampPointLight);
    }
    lampPointLight.position.copy(bulbPos);
    lampPointLight.visible = true;

    // 5. Crear la habitación virtual
    if (!roomBox) {
      const roomGeo = new THREE.BoxGeometry(400, 300, 400);
      const roomMat = new THREE.MeshStandardMaterial({
        color: 0xf3f3f3,
        side: THREE.BackSide,
        roughness: 0.9,
        metalness: 0.0
      });
      roomBox = new THREE.Mesh(roomGeo, roomMat);
      roomBox.receiveShadow = true;
      scene.add(roomBox);
    }
    roomBox.visible = true;
  } else {
    // Restaurar luces normales
    if (hemiLight) hemiLight.intensity = 1.1;
    if (dirLight) dirLight.intensity = 1.6;

    // Ocultar elementos de la lámpara
    if (lampBulb) lampBulb.visible = false;
    if (lampPointLight) lampPointLight.visible = false;
    if (roomBox) roomBox.visible = false;
  }
}

function updateClippingPlane() {
  if (!viewerOk) return;
  const toggle = document.getElementById('lamp-clip-toggle');
  clippingMode = toggle ? toggle.checked : false;

  const container = document.getElementById('clip-z-container');
  if (container) {
    container.style.display = clippingMode ? 'grid' : 'none';
  }

  if (clippingMode) {
    const slider = document.getElementById('lamp-clip-z');
    const zVal = slider ? parseFloat(slider.value) : 0;
    localClipPlane.constant = zVal;
  } else {
    localClipPlane.constant = 999999;
  }
}

let bumpTexture = null;

function createProceduralNoiseTexture() {
  const canvas = document.createElement('canvas');
  canvas.width = 128;
  canvas.height = 128;
  const ctx = canvas.getContext('2d');
  const imgData = ctx.createImageData(128, 128);
  for (let i = 0; i < imgData.data.length; i += 4) {
    const y = Math.floor((i / 4) / 128);
    const val = Math.sin(y * 0.8) * 127 + 128 + (Math.random() - 0.5) * 40;
    const c = Math.max(0, Math.min(255, val));
    imgData.data[i] = c;     // R
    imgData.data[i + 1] = c; // G
    imgData.data[i + 2] = c; // B
    imgData.data[i + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(40, 40);
  return tex;
}

function updateOverhangVisualization() {
  if (!meshObj || !meshObj.geometry) return;
  const geo = meshObj.geometry;
  const toggle = document.getElementById('lamp-overhang-toggle');
  const enable = toggle && toggle.checked;

  if (enable) {
    const normals = geo.attributes.normal.array;
    const colors = [];
    for (let i = 0; i < normals.length; i += 3) {
      const ny = normals[i + 1]; // Y es vertical en Three.js después de rotateX(-90)
      if (ny <= -0.707) {
        // Rojo para voladizos críticos (<45° respecto a la horizontal)
        colors.push(1.0, 0.1, 0.1);
      } else if (ny < -0.4) {
        // Gradiente naranja/amarillo
        const t = (ny - (-0.707)) / (-0.4 - (-0.707)); // 0 a 1
        colors.push(1.0, 0.1 + t * 0.8, 0.1);
      } else {
        // Gris base
        colors.push(0.87, 0.87, 0.87);
      }
    }
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
    material.vertexColors = true;
  } else {
    if (geo.deleteAttribute) {
      geo.deleteAttribute('color');
    } else if (geo.removeAttribute) {
      geo.removeAttribute('color');
    }
    material.vertexColors = false;
  }
  
  if (meshObj.material) {
    meshObj.material.vertexColors = material.vertexColors;
    meshObj.material.needsUpdate = true;
  }
}

function updateMaterialTranslucency() {
  if (!meshObj) return;

  const transToggle = document.getElementById('lamp-translucent-toggle');
  const enableTrans = transToggle && transToggle.checked;

  const textureSelect = document.getElementById('lamp-microtexture');
  const enableTexture = textureSelect && textureSelect.value === 'ribbed';

  if (!bumpTexture && enableTexture) {
    bumpTexture = createProceduralNoiseTexture();
  }

  let activeMat;

  if (enableTrans) {
    activeMat = new THREE.MeshPhysicalMaterial({
      color: 0xffffff,
      roughness: 0.45,
      metalness: 0.1,
      transmission: 0.85,
      thickness: 3.0,
      ior: 1.45,
      side: THREE.DoubleSide,
      flatShading: false
    });
  } else {
    activeMat = material.clone();
  }
  activeMat.clippingPlanes = [localClipPlane];

  if (enableTexture && bumpTexture) {
    activeMat.bumpMap = bumpTexture;
    activeMat.bumpScale = 0.15;
  } else {
    activeMat.bumpMap = null;
  }

  activeMat.vertexColors = material.vertexColors;

  meshObj.material = activeMat;
  meshObj.material.needsUpdate = true;
}

// ── Preview del toolpath del G-code non-planar ────────────────────────────────
// El G-code se genera en coordenadas de la cama (cx/cy=150 por defecto, ver
// GcodeConfig en engine/gcode.py) mientras la malla se muestra centrada en el
// origen (creased.center() en showMesh()); para superponerlos hay que aplicar
// el mismo giro Z-up->Y-up ((x,y,z) -> (x,z,-y)) y restar cx/cy + el offset de
// centrado guardado en lastCenterOffset. Es una superposición aproximada: si
// el usuario cambia radius_base/radius_top del G-code a mano, puede no calzar
// exactamente con la silueta de la malla generada por el pipeline.
const GCODE_CX = 150, GCODE_CY = 150;
let toolpathObj = null;

function clearToolpath() {
  if (toolpathObj) { scene.remove(toolpathObj); toolpathObj.geometry.dispose(); toolpathObj = null; }
  const cb = document.getElementById('toolpath-toggle');
  cb.checked = false;
  cb.disabled = true;
}

function parseGcodeToPoints(text) {
  const pts = [];
  let x = 0, y = 0, z = 0;
  for (const line of text.split('\n')) {
    if (!line.startsWith('G1 ') && !line.startsWith('G0 ')) continue;
    const mx = line.match(/X(-?[\d.]+)/), my = line.match(/Y(-?[\d.]+)/), mz = line.match(/Z(-?[\d.]+)/);
    if (mx) x = parseFloat(mx[1]);
    if (my) y = parseFloat(my[1]);
    if (mz) z = parseFloat(mz[1]);
    if (mx || my || mz) {
      pts.push(new THREE.Vector3(
        x - GCODE_CX - lastCenterOffset.x,
        z - lastCenterOffset.y,
        -(y - GCODE_CY) - lastCenterOffset.z,
      ));
    }
  }
  return pts;
}

async function loadToolpathPreview(downloadUrl) {
  if (!viewerOk) return;
  try {
    const text = await (await fetch(downloadUrl)).text();
    const pts = parseGcodeToPoints(text);
    clearToolpath();
    if (pts.length < 2) return;
    const geo = new THREE.BufferGeometry().setFromPoints(pts);
    toolpathObj = new THREE.Line(geo, new THREE.LineBasicMaterial({ color: 0xd71921 }));
    toolpathObj.visible = false;
    scene.add(toolpathObj);
    const cb = document.getElementById('toolpath-toggle');
    cb.disabled = false;
  } catch (e) {
    console.warn('No se pudo previsualizar el toolpath:', e.message);
  }
}

document.getElementById('toolpath-toggle').addEventListener('change', e => {
  if (toolpathObj) toolpathObj.visible = e.target.checked;
});

// ── Ensamblaje: gizmos interactivos en el visor (mover/rotar/escalar) ─────────
// Convención de ejes: el motor Python es Z-up, Three.js es Y-up. Igual que
// showMesh() aplica geo.rotateX(-90°), un punto (x,y,z) del motor equivale a
// (x, z, -y) en Three.js — ese cambio de coordenadas ES una rotación de -90°
// sobre el eje X (M). El backend compone la rotación de una pieza como
// Rz(rz)·Ry(ry)·Rx(rx) (orden X→Y→Z, ver _apply_transform en pipeline.py);
// conjugando por M (M·R·M⁻¹, misma operación con la que se transforma
// cualquier rotación al cambiar de base) da la rotación equivalente en
// espacio Three.js: rz sigue mapeando 1:1 al eje Y, pero rx mapea al eje X
// (sin cambio, es el propio eje de giro de M) y ry mapea al eje Z invertido
// (-ry). Verificado numéricamente (ver checkpoint del gizmo rx/ry): para
// cualquier rx/ry/rz, Ry(rz)·Rz(-ry)·Rx(rx) == M·(Rz(rz)·Ry(ry)·Rx(rx))·M⁻¹.
// Antes de este fix, rx/ry solo se aplicaban al resolver en el backend y el
// visor los ignoraba por completo (la pieza se veía sin inclinar aunque el
// STL final SÍ la generaba inclinada) — ver setGroupTransform().
const PART_HANDLE_SIZE = 3.5; // mm, tamaño visual fijo de los tiradores
const handleMaterial = new THREE.MeshBasicMaterial({ color: 0xd71921 });
const rotateHandleMaterial = new THREE.MeshBasicMaterial({ color: 0xf5f5f5 });
const tiltXHandleMaterial = new THREE.MeshBasicMaterial({ color: 0x4a90d9 }); // azul: inclina rx
const tiltZHandleMaterial = new THREE.MeshBasicMaterial({ color: 0x4ad971 }); // verde: inclina ry
const selectionBoxMaterial = new THREE.LineBasicMaterial({ color: 0xd71921 });
// Sensibilidad del arrastre de inclinación: grados por píxel vertical de
// movimiento del ratón (arrastre en espacio de pantalla, no raycasting 3D —
// más simple que un trackball real y suficiente para ajustar rx/ry a ojo,
// igual de "aproximado" que el resto de tiradores de este visor).
const TILT_DEG_PER_PX = 0.5;

let partGroups = [];
const partGeomCache = new Map();
let selectedPartIndex = -1;
let assemblySyncToken = 0;

function partCacheKey(part) { return part.type + '|' + JSON.stringify(part.params); }
function threePosFromTransform(t) { return new THREE.Vector3(t.x, t.z, -t.y); }

async function fetchPartGeometry(part) {
  const key = partCacheKey(part);
  if (partGeomCache.has(key)) return partGeomCache.get(key);
  const r = await fetch('/api/preview_part', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ type: part.type, params: part.params }),
  });
  const d = await r.json();
  if (!d.ok) throw new Error(d.error || 'error de previsualización');
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.Float32BufferAttribute(d.positions, 3));
  geo.setIndex(d.indices);
  geo.rotateX(-Math.PI / 2);
  geo.computeVertexNormals();
  geo.computeBoundingBox();
  partGeomCache.set(key, geo);
  return geo;
}

function clearPartGroups() {
  partGroups.forEach(g => { if (g) scene.remove(g); });
  partGroups = [];
}

const _qRx = new THREE.Quaternion(), _qRy = new THREE.Quaternion(), _qRz = new THREE.Quaternion();
const _axisX = new THREE.Vector3(1, 0, 0), _axisY = new THREE.Vector3(0, 1, 0), _axisZ = new THREE.Vector3(0, 0, 1);

function threeQuaternionFromTransform(t) {
  // Ver comentario de convención de ejes más arriba: rx -> eje X (sin
  // cambio), ry -> eje Z invertido, rz -> eje Y. Se compone en el mismo
  // orden que el backend (Rx primero, luego Ry, luego Rz).
  _qRx.setFromAxisAngle(_axisX, THREE.MathUtils.degToRad(t.rx || 0));
  _qRy.setFromAxisAngle(_axisZ, THREE.MathUtils.degToRad(-(t.ry || 0)));
  _qRz.setFromAxisAngle(_axisY, THREE.MathUtils.degToRad(t.rz || 0));
  return _qRz.clone().multiply(_qRy).multiply(_qRx);
}

function setGroupTransform(group, t) {
  group.position.copy(threePosFromTransform(t));
  group.quaternion.copy(threeQuaternionFromTransform(t));
  group.scale.setScalar(t.scale || 1);
  group.updateMatrixWorld(true);
}

function applyGroupTransform(i) {
  const g = partGroups[i];
  if (!g) return;
  setGroupTransform(g, parts[i].transform);
}

function clearSelectionHandles() {
  partGroups.forEach(g => {
    if (!g) return;
    [...g.children].forEach(c => {
      if (c.userData.isSelectionHelper) { g.remove(c); c.geometry.dispose(); }
    });
  });
}

function buildSelectionHandles(group, box) {
  const size = box.getSize(new THREE.Vector3());
  const half = size.clone().multiplyScalar(0.5);
  const topY = box.max.y;
  const centerY = (box.min.y + box.max.y) / 2;

  const wire = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z)), selectionBoxMaterial);
  wire.position.set(0, centerY, 0);
  wire.userData.isSelectionHelper = true;
  group.add(wire);

  [[half.x, half.z], [-half.x, half.z], [-half.x, -half.z], [half.x, -half.z]].forEach(([x, z]) => {
    const h = new THREE.Mesh(
      new THREE.BoxGeometry(PART_HANDLE_SIZE, PART_HANDLE_SIZE, PART_HANDLE_SIZE), handleMaterial);
    h.position.set(x, topY, z);
    h.userData.isScaleHandle = true;
    h.userData.isSelectionHelper = true;
    group.add(h);
  });

  // Tirador de rotación: más allá de la esquina frontal-derecha, en diagonal.
  const rot = new THREE.Mesh(new THREE.SphereGeometry(PART_HANDLE_SIZE * 0.7, 16, 16), rotateHandleMaterial);
  rot.position.set(half.x * 1.6, topY, half.z * 1.6);
  rot.userData.isRotateHandle = true;
  rot.userData.isSelectionHelper = true;
  group.add(rot);

  // Tiradores de inclinación (rx/ry): conos a los lados +X y +Z, separados
  // de la diagonal del tirador de rotación para no solaparse.
  const tiltX = new THREE.Mesh(
    new THREE.ConeGeometry(PART_HANDLE_SIZE * 0.65, PART_HANDLE_SIZE * 1.6, 12), tiltXHandleMaterial);
  tiltX.position.set(half.x * 1.9, topY, 0);
  tiltX.rotation.z = -Math.PI / 2;
  tiltX.userData.isTiltXHandle = true;
  tiltX.userData.isSelectionHelper = true;
  group.add(tiltX);

  const tiltZ = new THREE.Mesh(
    new THREE.ConeGeometry(PART_HANDLE_SIZE * 0.65, PART_HANDLE_SIZE * 1.6, 12), tiltZHandleMaterial);
  tiltZ.position.set(0, topY, half.z * 1.9);
  tiltZ.rotation.x = Math.PI / 2;
  tiltZ.userData.isTiltZHandle = true;
  tiltZ.userData.isSelectionHelper = true;
  group.add(tiltZ);
}

function refreshSelectionHandles() {
  clearSelectionHandles();
  const group = partGroups[selectedPartIndex];
  if (!group) return;
  const mesh = group.children.find(c => !c.userData.isSelectionHelper);
  if (mesh) buildSelectionHandles(group, mesh.geometry.boundingBox);
}

function selectPart(i) {
  selectedPartIndex = i;
  refreshSelectionHandles();
}

async function syncAssemblyViewer() {
  if (!viewerOk) return;
  if (!assemblyMode) { clearPartGroups(); return; }
  const token = ++assemblySyncToken;
  if (meshObj) { scene.remove(meshObj); meshObj.geometry.dispose(); meshObj = null; }
  clearPartGroups();

  const geoms = await Promise.all(parts.map(p => fetchPartGeometry(p).catch(e => {
    setStatus('Error previsualizando pieza: ' + e.message, 'err');
    return null;
  })));
  if (token !== assemblySyncToken) return; // el usuario ya cambió algo mientras esperábamos

  parts.forEach((part, i) => {
    const geo = geoms[i];
    if (!geo) return;
    const group = new THREE.Group();
    const m = new THREE.Mesh(geo, material);
    m.castShadow = lampShadowMode;
    m.receiveShadow = false;
    group.add(m);
    setGroupTransform(group, part.transform);
    scene.add(group);
    partGroups[i] = group;
  });
  refreshSelectionHandles();

  if (parts.length) {
    const box = new THREE.Box3();
    partGroups.forEach(g => { if (g) box.expandByObject(g); });
    if (!box.isEmpty()) {
      const size = box.getSize(new THREE.Vector3());
      const r = Math.max(size.length() * 0.6, 30);
      const center = box.getCenter(new THREE.Vector3());
      camera.position.set(center.x + r * 1.1, center.y + r * 0.9, center.z + r * 1.4);
      controls.target.copy(center);
    }
  }
}

function syncPartTransformInputs(i) {
  const t = parts[i].transform;
  TRANSFORM_FIELDS.forEach(([k]) => {
    const el = document.querySelector(`#parts-list [data-p-i="${i}"][data-p-key="transform.${k}"]`);
    if (el && document.activeElement !== el) el.value = Math.round(t[k] * 100) / 100;
  });
}

// ── Interacción de arrastre (mover/escalar/rotar) ─────────────────────────────
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
let dragMode = null; // 'move' | 'scale' | 'rotate' | 'tiltRx' | 'tiltRy'
let dragPartIndex = -1;
let dragStartGround = new THREE.Vector3();
let dragStartPos = new THREE.Vector3();
let dragStartScale = 1;
let dragStartLocalDist = 1;
let dragStartAngle = 0;
let dragStartRotY = 0;
let dragStartMouseY = 0;
let dragStartTiltDeg = 0;

function setPointerNDC(e) {
  const rect = viewport.getBoundingClientRect();
  pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
}

function raycastGroundAt(y) {
  const plane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -y);
  const hit = new THREE.Vector3();
  raycaster.setFromCamera(pointerNDC, camera);
  return raycaster.ray.intersectPlane(plane, hit) ? hit : null;
}

function selectionHelpersOfKind(kind) {
  const out = [];
  partGroups.forEach(g => { if (g) g.children.forEach(c => { if (c.userData[kind]) out.push(c); }); });
  return out;
}

function partBodyMeshes() {
  const out = [];
  partGroups.forEach(g => { if (g) g.children.forEach(c => { if (!c.userData.isSelectionHelper) out.push(c); }); });
  return out;
}

function groupIndexOf(obj3d) {
  let o = obj3d;
  while (o) {
    const idx = partGroups.indexOf(o);
    if (idx !== -1) return idx;
    o = o.parent;
  }
  return -1;
}

function startDrag(mode, idx, e) {
  dragMode = mode;
  dragPartIndex = idx;
  controls.enabled = false;
  pushHistory();
  const group = partGroups[idx];
  const t = parts[idx].transform;
  const hit = raycastGroundAt(group.position.y);
  if (mode === 'move') {
    if (hit) dragStartGround.copy(hit);
    dragStartPos.copy(group.position);
  } else if (mode === 'scale') {
    dragStartLocalDist = hit ? hit.distanceTo(group.position) : 1;
    dragStartScale = t.scale || 1;
  } else if (mode === 'rotate') {
    if (hit) dragStartAngle = Math.atan2(hit.z - group.position.z, hit.x - group.position.x);
    // t.rz (no group.rotation.y) es la fuente fiable: con rx/ry != 0 la
    // rotación del grupo ya no es una Euler pura en Y (ver setGroupTransform).
    dragStartRotY = THREE.MathUtils.degToRad(t.rz || 0);
  } else if (mode === 'tiltRx' || mode === 'tiltRy') {
    dragStartMouseY = e.clientY;
    dragStartTiltDeg = (mode === 'tiltRx' ? t.rx : t.ry) || 0;
  }
}

function onPointerDown(e) {
  if (!assemblyMode || !viewerOk || !partGroups.length) return;
  setPointerNDC(e);
  raycaster.setFromCamera(pointerNDC, camera);

  if (selectedPartIndex !== -1) {
    const scaleHits = raycaster.intersectObjects(selectionHelpersOfKind('isScaleHandle'), false);
    if (scaleHits.length) { e.stopPropagation(); startDrag('scale', selectedPartIndex, e); return; }
    const rotHits = raycaster.intersectObjects(selectionHelpersOfKind('isRotateHandle'), false);
    if (rotHits.length) { e.stopPropagation(); startDrag('rotate', selectedPartIndex, e); return; }
    const tiltXHits = raycaster.intersectObjects(selectionHelpersOfKind('isTiltXHandle'), false);
    if (tiltXHits.length) { e.stopPropagation(); startDrag('tiltRx', selectedPartIndex, e); return; }
    const tiltZHits = raycaster.intersectObjects(selectionHelpersOfKind('isTiltZHandle'), false);
    if (tiltZHits.length) { e.stopPropagation(); startDrag('tiltRy', selectedPartIndex, e); return; }
  }
  const bodyHits = raycaster.intersectObjects(partBodyMeshes(), false);
  if (bodyHits.length) {
    e.stopPropagation();
    const idx = groupIndexOf(bodyHits[0].object);
    if (idx !== selectedPartIndex) selectPart(idx);
    startDrag('move', idx, e);
    return;
  }
  if (selectedPartIndex !== -1) selectPart(-1);
}

function onPointerMove(e) {
  if (!dragMode) return;
  setPointerNDC(e);
  const group = partGroups[dragPartIndex];
  const t = parts[dragPartIndex] && parts[dragPartIndex].transform;
  if (!group || !t) return;

  if (dragMode === 'tiltRx' || dragMode === 'tiltRy') {
    // Arrastre en espacio de pantalla (no raycasting al suelo): mover el
    // ratón hacia arriba inclina en positivo, hacia abajo en negativo.
    const deltaDeg = (dragStartMouseY - e.clientY) * TILT_DEG_PER_PX;
    const newDeg = dragStartTiltDeg + deltaDeg;
    if (dragMode === 'tiltRx') t.rx = newDeg; else t.ry = newDeg;
    group.quaternion.copy(threeQuaternionFromTransform(t));
    group.updateMatrixWorld(true);
    syncPartTransformInputs(dragPartIndex);
    return;
  }

  const hit = raycastGroundAt(group.position.y);
  if (!hit) return;

  if (dragMode === 'move') {
    const delta = hit.clone().sub(dragStartGround);
    const newPos = dragStartPos.clone().add(delta);
    group.position.x = newPos.x;
    group.position.z = newPos.z;
    t.x = newPos.x;
    t.y = -newPos.z;
  } else if (dragMode === 'scale') {
    const dist = hit.distanceTo(group.position);
    const factor = dist / Math.max(dragStartLocalDist, 1e-3);
    const newScale = Math.max(0.05, dragStartScale * factor);
    group.scale.setScalar(newScale);
    t.scale = newScale;
  } else if (dragMode === 'rotate') {
    const angle = Math.atan2(hit.z - group.position.z, hit.x - group.position.x);
    const newRotY = dragStartRotY + (angle - dragStartAngle);
    t.rz = THREE.MathUtils.radToDeg(newRotY);
    // Reaplica la rotación completa (rx/ry/rz), no solo group.rotation.y:
    // con rx/ry != 0 asignar directamente group.rotation.y desharía la
    // inclinación ya aplicada por setGroupTransform().
    group.quaternion.copy(threeQuaternionFromTransform(t));
  }
  group.updateMatrixWorld(true);
  syncPartTransformInputs(dragPartIndex);
}

function onPointerUp() {
  if (!dragMode) return;
  dragMode = null;
  dragPartIndex = -1;
  controls.enabled = true;
  refreshSelectionHandles();
}

// ── UI dinámica ───────────────────────────────────────────────────────────────
function num(id, label, val) {
  return `<div class="field"><label>${label}</label>
    <input type="number" step="any" id="${id}" value="${val}"></div>`;
}

function renderUploadWidget() {
  const name = uploadedFilename || 'Ningún archivo subido todavía.';
  return `<div class="field field-upload" style="grid-column:1 / -1">
      <label>Archivo STL</label>
      <input type="file" id="upload-file" accept=".stl">
    </div>
    <div id="upload-filename" class="hint" style="grid-column:1 / -1">${name}</div>`;
}

function wireUploadWidget() {
  const input = document.getElementById('upload-file');
  if (!input) return;
  input.addEventListener('change', () => {
    const file = input.files && input.files[0];
    if (file) uploadStl(file);
  });
}

function renderBaseParams() {
  const t = document.getElementById('base-type').value;
  const container = document.getElementById('base-params');
  if (t === 'upload') {
    container.innerHTML = renderUploadWidget();
    wireUploadWidget();
    return;
  }
  container.innerHTML = (BASE_PARAMS[t] || []).map(([k, lbl, kind, v]) => {
      if (kind === 'bool') {
        return `<div class="field field-bool"><label>${lbl}</label>
          <input type="checkbox" id="base-${k}"${v ? ' checked' : ''}></div>`;
      }
      if (kind === 'select') {
        return `<div class="field"><label>${lbl}</label><select id="base-${k}">` +
          v.map(o => `<option value="${o}">${o}</option>`).join('') + '</select></div>';
      }
      return `<div class="field"><label>${lbl}</label>
        <input type="number" step="any" id="base-${k}" value="${v}"></div>`;
    }).join('');
  validateUIState();
}

let gcodePreviewMesh = null;

async function updateGcodePreview() {
  const toggle = document.getElementById('gcode-preview-toggle');
  if (!toggle) return;

  if (!toggle.checked || !currentUuid) {
    if (gcodePreviewMesh) {
      scene.remove(gcodePreviewMesh);
      gcodePreviewMesh.geometry.dispose();
      gcodePreviewMesh = null;
    }
    return;
  }

  try {
    const cx = 150;
    const cy = 150;
    
    const pattern = document.getElementById('gcode-pattern').value;
    const amplitude = parseFloat(document.getElementById('gcode-amp').value);
    const frequency = parseFloat(document.getElementById('gcode-freq').value);
    const print_speed = parseInt(document.getElementById('gcode-speed').value);
    const layer_height = parseFloat(document.getElementById('gcode-lh').value);
    const nozzle_diameter = parseFloat(document.getElementById('gcode-nozzle-dia').value);
    const nozzle_style = document.getElementById('gcode-nozzle-style').value;
    const print_mode = document.getElementById('gcode-mode').value;
    const artistic_amplitude = parseFloat(document.getElementById('gcode-art-amp').value);
    const artistic_frequency = parseFloat(document.getElementById('gcode-art-freq').value);
    const artistic_phase = parseFloat(document.getElementById('gcode-art-phase').value);
    
    if (print_mode !== 'planar') {
      const R = 30;
      const A = print_mode === 'nonplanar_texture' || print_mode === 'nonplanar_artistic' ? amplitude : 0;
      const A_art = print_mode === 'nonplanar_artistic' ? artistic_amplitude : 0;
      const maxSlope = (A * frequency + A_art * artistic_frequency) / R;
      const slopeAngle = Math.atan(maxSlope) * 180 / Math.PI;
      const limit = nozzle_style === 'pointed' ? 60 : 40;
      if (slopeAngle > limit) {
        if (gcodePreviewMesh) {
          scene.remove(gcodePreviewMesh);
          gcodePreviewMesh.geometry.dispose();
          gcodePreviewMesh = null;
        }
        return;
      }
    }

    const r = await fetch('/api/gcode', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        uuid: currentUuid,
        preview: true,
        print_mode: print_mode,
        pattern: pattern,
        amplitude: amplitude,
        frequency: frequency,
        print_speed: print_speed,
        layer_height: layer_height,
        nozzle_diameter: nozzle_diameter,
        nozzle_style: nozzle_style,
        artistic_amplitude: artistic_amplitude,
        artistic_frequency: artistic_frequency,
        artistic_phase: artistic_phase
      })
    });
    
    const d = await r.json();
    if (!d.ok) {
      if (gcodePreviewMesh) {
        scene.remove(gcodePreviewMesh);
        gcodePreviewMesh.geometry.dispose();
        gcodePreviewMesh = null;
      }
      return;
    }

    const points = d.points;
    if (!points || points.length === 0) return;

    let height = 40;
    if (meshObj && meshObj.geometry && meshObj.geometry.boundingBox) {
      const box = meshObj.geometry.boundingBox;
      height = box.max.y - box.min.y;
    }

    const vertices = [];
    for (let i = 0; i < points.length; i++) {
      const [x, y, z] = points[i];
      const tx = x - cx;
      const ty = z - (height / 2);
      const tz = -(y - cy);
      vertices.push(tx, ty, tz);
    }

    if (gcodePreviewMesh) {
      scene.remove(gcodePreviewMesh);
      gcodePreviewMesh.geometry.dispose();
      gcodePreviewMesh = null;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));

    const material = new THREE.LineBasicMaterial({
      color: 0x00f3ff,
      transparent: true,
      opacity: 0.8
    });

    gcodePreviewMesh = new THREE.Line(geometry, material);
    scene.add(gcodePreviewMesh);

  } catch (err) {
    console.error("Error actualizando previsualizacion de gcode:", err);
  }
}

// ── Validación en vivo de imprimibilidad de las operaciones ─────────────────
// Mirror en JS de las mismas fórmulas del backend (engine/printability.py y
// engine/pipeline.py) para avisar/bloquear ANTES de encolar una generación,
// en vez de esperar el ciclo completo generar → job → gate FDM.
const VEIN_MIN_MM = 1.2;              // mirror printability.GateConfig.vein_min_mm
const THICKNESS_CEILING_RATIO = 0.4;  // mirror pipeline._thickness_ceiling_mm
const HOLLOW_CAPABLE_BASES = new Set([
  'box', 'sphere', 'cylinder', 'cone', 'prism', 'pyramid', 'capsule', 'vase', 'barrel', 'chalice',
  'hemisphere', 'egg', 'flower', 'star_prism', 'twisted_prism', 'twisted_cone', 'icosahedron',
]); // mirror pipeline._HOLLOW_CAPABLE_BASES

// mirror pipeline._thickness_key_for_op / _THICKNESS_PARAM_BY_OP. 'organic'
// se autocorrige internamente y 'texture'/'phyllotaxis' no controlan un
// espesor de pared directo, así que no entran aquí (igual que en el backend).
function thicknessKeyForOp(op) {
  if (op.type === 'tpms') return 'wall_thickness';
  if (op.type === 'lattice') return (op.params.kind === 'honeycomb') ? 'wall_thickness' : 'strut_diameter';
  if (op.type === 'voronoi') return 'strut_diameter';
  if (op.type === 'voronoi_skin') return 'wall_thickness';
  return null;
}

// mirror pipeline._thickness_ceiling_mm: pasado esto, el patrón deja de
// tener huecos y se vuelve un bloque sólido indistinguible de la base.
function thicknessCeilingMm(op) {
  if (op.type !== 'tpms' && op.type !== 'lattice' && op.type !== 'voronoi_skin') return null;
  const cell = parseFloat(op.params.cell_size);
  return Number.isFinite(cell) ? cell * THICKNESS_CEILING_RATIO : null;
}

// mirror pipeline._texture_known_bound: cota de espesor (mm) que dejaría una
// op 'texture' sobre la base actual. null si la base no tiene un concepto de
// pared fiable aquí (ensamblaje/upload), como en el backend.
function textureKnownBoundMm(amplitude) {
  if (assemblyMode) return null;
  const baseTypeEl = document.getElementById('base-type');
  const baseType = baseTypeEl ? baseTypeEl.value : null;
  if (!baseType || baseType === 'upload') return null;
  if (!HOLLOW_CAPABLE_BASES.has(baseType)) return 1e6;
  const hollowEl = document.getElementById('base-hollow');
  if (!hollowEl || !hollowEl.checked) return 1e6;
  const wtEl = document.getElementById('base-wall_thickness');
  const wall = wtEl ? (parseFloat(wtEl.value) || 2.0) : 2.0;
  return Math.max(0, wall - 2 * amplitude);
}

function setFieldState(inputEl, state, message) {
  const field = inputEl.closest('.field');
  if (!field) return;
  field.classList.remove('field-warn', 'field-fail');
  const existingHint = field.querySelector('.field-hint');
  if (existingHint) existingHint.remove();
  if (!state) return;
  field.classList.add('field-' + state);
  const hint = document.createElement('div');
  hint.className = 'field-hint';
  hint.textContent = message;
  field.appendChild(hint);
}

// Motivo de bloqueo duro (mirror de pipeline._texture_infeasibility_reason,
// que lanza ValueError antes de generar) — null si no hay ninguno. A
// diferencia del caso de vena insuficiente en tpms/lattice/voronoi/
// voronoi_skin (el backend lo autocorrige engordando pared/strut), 'texture'
// no tiene parámetro ajustable, así que aquí SÍ bloqueamos Generar.
let opsInfeasibleReason = null;

function validateOpsPrintability() {
  opsInfeasibleReason = null;
  const list = document.getElementById('ops-list');
  if (!list) return;
  ops.forEach((op, i) => {
    const key = thicknessKeyForOp(op);
    if (key) {
      const input = list.querySelector(`input[data-i="${i}"][data-key="${key}"]`);
      if (input) {
        const val = parseFloat(input.value);
        const ceiling = thicknessCeilingMm(op);
        if (Number.isFinite(val) && val < VEIN_MIN_MM) {
          setFieldState(input, 'warn',
            `Por debajo de la vena mínima imprimible (${VEIN_MIN_MM}mm) — se engordará automáticamente al generar.`);
        } else if (ceiling != null && Number.isFinite(val) && val > ceiling) {
          setFieldState(input, 'warn',
            `Por encima del ${Math.round(THICKNESS_CEILING_RATIO * 100)}% del tamaño de celda (${ceiling.toFixed(2)}mm) — el patrón puede volverse macizo.`);
        } else {
          setFieldState(input, null);
        }
      }
    }
    if (op.type === 'texture') {
      const input = list.querySelector(`input[data-i="${i}"][data-key="amplitude"]`);
      if (input) {
        const amp = parseFloat(input.value);
        const bound = Number.isFinite(amp) ? textureKnownBoundMm(amp) : null;
        if (bound != null && bound < VEIN_MIN_MM) {
          const msg = `Dejaría una vena de ${bound.toFixed(2)}mm (mínimo ${VEIN_MIN_MM}mm) sobre la pared hueca de la base — baja la amplitud o sube el grosor de pared de la base.`;
          setFieldState(input, 'fail', msg);
          opsInfeasibleReason = `Configuración no imprimible: ${msg}`;
        } else {
          setFieldState(input, null);
        }
      }
    }
  });
}

function validateUIState() {
  const baseType = document.getElementById('base-type').value;
  if (baseType === 'upload') return;

  const hollowEl = document.getElementById('base-hollow');
  const wtEl = document.getElementById('base-wall_thickness');
  const wtTopEl = document.getElementById('base-wall_thickness_top');

  if (!wtEl) return;

  const wtContainer = wtEl.closest('.field');
  const wtTopContainer = wtTopEl ? wtTopEl.closest('.field') : null;
  if (hollowEl) {
    const isHollow = hollowEl.checked;
    if (wtContainer) {
      wtContainer.style.display = isHollow ? 'flex' : 'none';
    }
    if (wtTopContainer) {
      wtTopContainer.style.display = isHollow ? 'flex' : 'none';
    }
  }

  let maxWt = 99999;
  if (baseType === 'sphere' || baseType === 'hemisphere' || baseType === 'torus' || baseType === 'capsule' || baseType === 'icosahedron') {
    const radiusEl = document.getElementById('base-radius');
    if (radiusEl) {
      const radius = parseFloat(radiusEl.value) || 20;
      maxWt = radius - 1.0;
    }
  } else if (baseType === 'egg') {
    const rmEl = document.getElementById('base-radius_max');
    if (rmEl) {
      const rm = parseFloat(rmEl.value) || 22;
      maxWt = rm - 1.0;
    }
  } else if (baseType === 'cylinder' || baseType === 'prism' || baseType === 'twisted_prism') {
    const radiusEl = document.getElementById('base-radius');
    if (radiusEl) {
      const radius = parseFloat(radiusEl.value) || 18;
      maxWt = radius - 1.0;
    }
  } else if (baseType === 'box') {
    const wEl = document.getElementById('base-width');
    const dEl = document.getElementById('base-depth');
    if (wEl && dEl) {
      const width = parseFloat(wEl.value) || 40;
      const depth = parseFloat(dEl.value) || 40;
      maxWt = Math.min(width, depth) / 2.0 - 1.0;
    }
  } else if (baseType === 'cone' || baseType === 'pyramid' || baseType === 'twisted_cone') {
    const rBaseEl = document.getElementById('base-radius_base');
    const rTopEl = document.getElementById('base-radius_top');
    if (rBaseEl) {
      const rb = parseFloat(rBaseEl.value) || 20;
      const rt = rTopEl ? (parseFloat(rTopEl.value) || 0) : 0;
      const minR = rt > 0 ? Math.min(rb, rt) : rb;
      maxWt = minR - 1.0;
    }
  } else if (baseType === 'star_prism') {
    const outerEl = document.getElementById('base-outer_radius');
    const innerEl = document.getElementById('base-inner_radius');
    if (outerEl && innerEl) {
      const ro = parseFloat(outerEl.value) || 22;
      const ri = parseFloat(innerEl.value) || 10;
      maxWt = Math.min(ro, ri) - 1.0;
    }
  } else if (baseType === 'ellipsoid') {
    const rxEl = document.getElementById('base-rx');
    const ryEl = document.getElementById('base-ry');
    const rzEl = document.getElementById('base-rz');
    if (rxEl && ryEl && rzEl) {
      const rx = parseFloat(rxEl.value) || 20;
      const ry = parseFloat(ryEl.value) || 15;
      const rz = parseFloat(rzEl.value) || 25;
      maxWt = Math.min(rx, ry, rz) - 1.0;
    }
  }

  maxWt = Math.max(0.5, maxWt);
  wtEl.max = maxWt;
  wtEl.min = 0.5;

  const currentWt = parseFloat(wtEl.value) || 2.0;
  if (currentWt > maxWt) {
    wtEl.value = Math.round(maxWt * 10) / 10;
  }

  if (wtTopEl) {
    wtTopEl.max = maxWt;
    wtTopEl.min = 0.5;
    const currentWtTop = parseFloat(wtTopEl.value) || 2.0;
    if (currentWtTop > maxWt) {
      wtTopEl.value = Math.round(maxWt * 10) / 10;
    }
  }

  const nSidesEl = document.getElementById('base-n_sides') || document.getElementById('base-n_points') || document.getElementById('base-petals');
  if (nSidesEl) {
    let val = parseInt(nSidesEl.value) || 3;
    val = Math.max(3, val);
    nSidesEl.value = val;
  }
}

function updateGcodeUIControls() {
  const mode = document.getElementById('gcode-mode').value;
  const patternGroup = document.getElementById('gcode-pattern-group');
  const artisticGroup = document.getElementById('gcode-artistic-group');
  const nonplanarFields = document.querySelectorAll('.gcode-nonplanar-only');

  if (mode === 'planar') {
    if (patternGroup) patternGroup.style.display = 'none';
    if (artisticGroup) artisticGroup.style.display = 'none';
    nonplanarFields.forEach(el => el.style.display = 'none');
  } else if (mode === 'nonplanar_texture') {
    if (patternGroup) patternGroup.style.display = 'block';
    if (artisticGroup) artisticGroup.style.display = 'none';
    nonplanarFields.forEach(el => el.style.display = 'flex');
  } else if (mode === 'nonplanar_artistic') {
    if (patternGroup) patternGroup.style.display = 'block';
    if (artisticGroup) artisticGroup.style.display = 'flex';
    nonplanarFields.forEach(el => el.style.display = 'flex');
  }
  
  validateGcodeParams();
}

function validateGcodeParams() {
  const mode = document.getElementById('gcode-mode').value;
  const pattern = document.getElementById('gcode-pattern').value;
  const ampEl = document.getElementById('gcode-amp');
  const freqEl = document.getElementById('gcode-freq');
  const lhEl = document.getElementById('gcode-lh');
  const nozzleDiaEl = document.getElementById('gcode-nozzle-dia');
  const nozzleStyle = document.getElementById('gcode-nozzle-style').value;
  const artAmpEl = document.getElementById('gcode-art-amp');
  const artFreqEl = document.getElementById('gcode-art-freq');
  
  if (!ampEl || !freqEl || !lhEl || !nozzleDiaEl || !artAmpEl || !artFreqEl) return;
  
  const nozzleDia = parseFloat(nozzleDiaEl.value) || 0.4;
  
  const maxLh = 1.6 * nozzleDia;
  const currentLh = parseFloat(lhEl.value) || 0.3;
  if (currentLh > maxLh) {
    lhEl.value = Math.round(maxLh * 100) / 100;
  }
  if (parseFloat(lhEl.value) < 0.08) {
    lhEl.value = 0.08;
  }

  if (mode !== 'planar') {
    const A = (mode === 'nonplanar_texture' || mode === 'nonplanar_artistic') ? (parseFloat(ampEl.value) || 0) : 0;
    const f = parseFloat(freqEl.value) || 0;
    const A_art = (mode === 'nonplanar_artistic') ? (parseFloat(artAmpEl.value) || 0) : 0;
    const f_art = parseFloat(artFreqEl.value) || 0;
    
    let R = 30;
    const baseType = document.getElementById('base-type').value;
    if (baseType === 'assembly') {
      if (meshObj && meshObj.geometry && meshObj.geometry.boundingBox) {
        const box = meshObj.geometry.boundingBox;
        R = Math.max(box.max.x - box.min.x, box.max.z - box.min.z) / 2.0;
      } else {
        let maxExt = 0;
        const pts = typeof parts !== 'undefined' ? parts : [];
        pts.forEach(part => {
          const t = part.type;
          const p = part.params || {};
          let partR = 20;
          if (t === 'box') {
            partR = Math.max(p.width || 40, p.depth || 40) / 2.0;
          } else if (t === 'sphere' || t === 'cylinder' || t === 'prism' || t === 'twisted_prism' || t === 'capsule' || t === 'icosahedron') {
            partR = p.radius || 20;
          } else if (t === 'cone' || t === 'pyramid' || t === 'twisted_cone') {
            partR = Math.max(p.radius_base || 20, p.radius_top || 0);
          } else if (t === 'egg') {
            partR = p.radius_max || 22;
          } else if (t === 'star_prism') {
            partR = p.outer_radius || 22;
          } else if (t === 'ellipsoid') {
            partR = Math.max(p.radius_x || 30, p.radius_y || 20);
          } else if (t === 'vase') {
            partR = Math.max(p.radius_base || 25, p.rim_radius || 20);
          } else if (t === 'barrel') {
            partR = Math.max(p.radius_base || 18, p.radius_mid || 28);
          } else if (t === 'chalice') {
            partR = p.radius || 25;
          }
          const scale = part.transform ? (part.transform.scale || 1.0) : 1.0;
          const scaleX = part.transform ? (part.transform.scale_x || scale) : scale;
          const scaleY = part.transform ? (part.transform.scale_y || scale) : scale;
          partR *= Math.max(scaleX, scaleY);
          const tx = part.transform ? (part.transform.x || 0) : 0;
          const ty = part.transform ? (part.transform.y || 0) : 0;
          const dist = Math.hypot(tx, ty) + partR;
          if (dist > maxExt) maxExt = dist;
        });
        if (maxExt > 0) R = maxExt;
      }
    } else {
      const rEl = document.getElementById('base-radius') || document.getElementById('base-radius_base') || document.getElementById('base-outer_radius') || document.getElementById('base-radius_max');
      if (rEl) {
        R = parseFloat(rEl.value) || 30;
      } else if (document.getElementById('base-width') && document.getElementById('base-depth')) {
        const w = parseFloat(document.getElementById('base-width').value) || 40;
        const d = parseFloat(document.getElementById('base-depth').value) || 40;
        R = Math.max(w, d) / 2.0;
      }
    }
    
    const maxSlope = (A * f + A_art * f_art) / R;
    const slopeAngle = Math.atan(maxSlope) * 180 / Math.PI;
    const limit = nozzleStyle === 'pointed' ? 60 : 40;
    
    if (slopeAngle > limit) {
      if (mode === 'nonplanar_artistic' && A_art > 0) {
        const maxAllowedArtA = (Math.tan(limit * Math.PI / 180) * R - A * f) / f_art;
        if (maxAllowedArtA >= 0) {
          artAmpEl.value = Math.round(maxAllowedArtA * 10) / 10;
        } else {
          artAmpEl.value = 0;
          const maxAllowedA = (Math.tan(limit * Math.PI / 180) * R) / f;
          ampEl.value = Math.round(maxAllowedA * 10) / 10;
        }
      } else {
        const maxAllowedA = (Math.tan(limit * Math.PI / 180) * R) / f;
        ampEl.value = Math.round(maxAllowedA * 10) / 10;
      }
    }
  }

  updateGcodePreview();
}

// El motor Python (Z-up, misma convención que el resto de formas — ver
// showMesh()) espera que un STL de impresión 3D ya venga Z-up: por eso NO
// se aplica ninguna reorientación adicional aquí, solo el mismo giro Z-up→
// Y-up de showMesh(). Si se aplicara un giro distinto para "upload", la
// pieza aparecería tumbada respecto al resto de formas base.
async function uploadStl(file) {
  if (!file.name.toLowerCase().endsWith('.stl')) {
    setStatus('Sube un archivo .stl', 'err');
    return;
  }
  setStatus('Subiendo STL…', 'busy');
  try {
    const fd = new FormData();
    fd.append('file', file);
    const r = await fetch('/api/upload_stl', { method: 'POST', body: fd });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'error subiendo STL');
    uploadedRef = d.uuid;
    uploadedFilename = file.name;
    currentUuid = d.uuid;
    cacheUpload(uploadedRef, {
      positions: d.positions, indices: d.indices, stats: d.stats, gate: d.gate, filename: file.name,
    });
    showMesh(d.positions, d.indices);
    document.getElementById('stats').textContent = formatStats(d.stats);
    renderGateBadge(d.gate);
    const nameEl = document.getElementById('upload-filename');
    if (nameEl) nameEl.textContent = file.name;
    setStatus('STL cargado ✓ — añade operaciones y pulsa GENERAR, o exporta directamente.');
  } catch (e) {
    setStatus('Error: ' + e.message, 'err');
  }
}

function moveOp(i, dir) {
  const j = i + dir;
  if (j < 0 || j >= ops.length) return;
  pushHistory();
  [ops[i], ops[j]] = [ops[j], ops[i]];
  renderOps();
}

const FIELD_GROUPS = [
  {
    title: '📐 Geometría del Patrón y Celda',
    keys: ['pattern', 'kind', 'cell_size', 'wall_thickness', 'strut_diameter', 'pattern_thickness', 'infill_percent', 'n_cells', 'seed', 'density', 'inset', 'wall', 'projection', 'amplitude', 'frequency']
  },
  {
    title: '🎯 Atractor 3D (Compresión)',
    keys: ['attractor_radius', 'attractor_strength', 'attractor_x', 'attractor_y', 'attractor_z']
  },
  {
    title: '🧲 Destractor 3D (Apertura)',
    keys: ['detractor_radius', 'detractor_strength', 'detractor_x', 'detractor_y', 'detractor_z']
  },
  {
    title: '🛡️ Zona Lisa (Pared Maciza)',
    keys: ['solid_zone_mode', 'solid_zone_thickness', 'solid_zone_center', 'solid_zone_radius', 'solid_zone_angle']
  },
  {
    title: '⚙️ Gradiente Z y Ajustes Avanzados',
    keys: ['density_gradient', 'rim', 'boundaries', 'resolution', 'shell_wall']
  }
];

function renderSingleField([k, lbl, kind, opts], op, i, isHoneycomb, infillActive) {
  if (op.type === 'lattice') {
    if (k === 'strut_diameter' && isHoneycomb) return '';
    if (k === 'wall_thickness' && !isHoneycomb) return '';
  }
  
  let displayLabel = lbl;
  let isDisabled = '';
  if (infillActive && (k === 'wall_thickness' || k === 'strut_diameter')) {
    displayLabel = `${lbl} (Calculado por % Relleno)`;
    isDisabled = 'disabled';
  }

  if (kind === 'select') {
    return `<div class="field"><label>${displayLabel}</label><select data-i="${i}" data-key="${k}" ${isDisabled}>` +
      opts.map(o => `<option ${op.params[k] === o ? 'selected' : ''}>${o}</option>`).join('') + '</select></div>';
  }
  if (kind === 'bool') {
    return `<div class="field field-bool"><label>${displayLabel}</label>` +
      `<input type="checkbox" data-i="${i}" data-key="${k}"${op.params[k] ? ' checked' : ''} ${isDisabled}></div>`;
  }
  return `<div class="field"><label>${displayLabel}</label>` +
    `<input type="number" step="any" data-i="${i}" data-key="${k}" value="${op.params[k]}" ${isDisabled}></div>`;
}

function renderOps() {
  const list = document.getElementById('ops-list');
  list.innerHTML = ops.map((op, i) => {
    const def = OP_DEFS[op.type];
    const modeSel = `<select data-i="${i}" data-key="mode">` +
      def.modes.map(m => `<option ${op.mode === m ? 'selected' : ''}>${m}</option>`).join('') + '</select>';
      
    const isHoneycomb = op.params['kind'] === 'honeycomb';
    const infillActive = parseFloat(op.params['infill_percent'] || 0) > 0;

    const fieldMap = new Map(def.fields.map(f => [f[0], f]));
    const renderedKeys = new Set();

    let groupsHTML = FIELD_GROUPS.map(grp => {
      const grpFields = grp.keys.filter(k => fieldMap.has(k)).map(k => fieldMap.get(k));
      if (grpFields.length === 0) return '';

      const fieldsHTML = grpFields.map(f => {
        renderedKeys.add(f[0]);
        return renderSingleField(f, op, i, isHoneycomb, infillActive);
      }).join('');
      if (!fieldsHTML.trim()) return '';

      return `<div class="op-group">
        <div class="op-group-title">${grp.title}</div>
        <div class="params">${fieldsHTML}</div>
      </div>`;
    }).join('');

    const leftoverFields = def.fields.filter(f => !renderedKeys.has(f[0]));
    if (leftoverFields.length > 0) {
      const leftoverHTML = leftoverFields.map(f => renderSingleField(f, op, i, isHoneycomb, infillActive)).join('');
      if (leftoverHTML.trim()) {
        groupsHTML += `<div class="op-group">
          <div class="op-group-title">📋 Ajustes Generales</div>
          <div class="params">${leftoverHTML}</div>
        </div>`;
      }
    }

    return `<div class="op">
      <div class="op-head"><span class="op-title">${def.title}</span>
        <div class="op-actions">
          <button class="move" data-up="${i}" ${i === 0 ? 'disabled' : ''} title="Subir">▲</button>
          <button class="move" data-down="${i}" ${i === ops.length - 1 ? 'disabled' : ''} title="Bajar">▼</button>
          <button class="rm" data-rm="${i}">✕</button>
        </div></div>
      <label class="lbl">Modo de combinación</label>${modeSel}
      ${groupsHTML}
    </div>`;
  }).join('');

  list.querySelectorAll('[data-key]').forEach(el => {
    const onChange = e => {
      const i = +e.target.dataset.i, key = e.target.dataset.key;
      let v;
      if (e.target.type === 'checkbox') {
        v = e.target.checked;
      } else if (e.target.type === 'number') {
        v = parseFloat(e.target.value);
        if (isNaN(v)) v = 0;
      } else {
        v = e.target.value;
      }
      
      const prevInfill = ops[i].params ? ops[i].params['infill_percent'] : null;
      const prevKind = ops[i].params ? ops[i].params['kind'] : null;

      if (key === 'mode') {
        ops[i].mode = v;
      } else {
        ops[i].params[key] = v;
      }
      
      const currentInfill = ops[i].params ? ops[i].params['infill_percent'] : null;
      const currentKind = ops[i].params ? ops[i].params['kind'] : null;
      
      if (prevInfill !== currentInfill || prevKind !== currentKind) {
        renderOps();
      }
      validateOpsPrintability();
    };
    el.addEventListener('change', onChange);
    el.addEventListener('input', onChange);
  });
  list.querySelectorAll('[data-rm]').forEach(el => {
    el.addEventListener('click', e => {
      pushHistory();
      ops.splice(+e.target.dataset.rm, 1);
      renderOps();
    });
  });
  list.querySelectorAll('[data-up]').forEach(el =>
    el.addEventListener('click', e => moveOp(+e.target.dataset.up, -1)));
  list.querySelectorAll('[data-down]').forEach(el =>
    el.addEventListener('click', e => moveOp(+e.target.dataset.down, 1)));
  validateOpsPrintability();
}

function addOp(type) {
  pushHistory();
  const def = OP_DEFS[type];
  const params = {};
  def.fields.forEach(([k, , kind, opts]) => { params[k] = kind === 'select' ? opts[0] : opts; });
  ops.push({ type, mode: def.modes[0], params });
  renderOps();
}

// ── Ensamblaje: UI de piezas (misma mecánica de reordenar que renderOps) ─────
function setAssemblyMode(on) {
  assemblyMode = on;
  selectedPartIndex = -1;
  document.getElementById('simple-base-block').style.display = on ? 'none' : '';
  document.getElementById('assembly-block').style.display = on ? '' : 'none';
  document.querySelectorAll('#base-mode-toggle .q').forEach(b =>
    b.classList.toggle('active', b.dataset.mode === (on ? 'assembly' : 'simple')));
  syncAssemblyViewer();
}

function _pushPart(type) {
  parts.push({ type, params: defaultPartParams(type), transform: defaultTransform(), mode: 'union' });
}

function addPart(type) {
  pushHistory();
  _pushPart(type);
  selectedPartIndex = -1;
  renderParts();
  syncAssemblyViewer();
}

function movePart(i, dir) {
  const j = i + dir;
  if (j < 0 || j >= parts.length) return;
  pushHistory();
  [parts[i], parts[j]] = [parts[j], parts[i]];
  selectedPartIndex = -1;
  renderParts();
  syncAssemblyViewer();
}

function renderParts() {
  const list = document.getElementById('parts-list');
  list.innerHTML = parts.map((part, i) => {
    const shapeOpts = assemblySafeOptionsHtml(document.getElementById('base-type').innerHTML);
    const shapeSel = `<select data-p-i="${i}" data-p-key="type">${shapeOpts}</select>`;
    const shapeFields = (BASE_PARAMS[part.type] || []).map(([k, lbl, kind, opts]) => {
      if (kind === 'bool') {
        return `<div class="field field-bool"><label>${lbl}</label>
          <input type="checkbox" data-p-i="${i}" data-p-key="params.${k}"${part.params[k] ? ' checked' : ''}></div>`;
      }
      if (kind === 'select') {
        return `<div class="field"><label>${lbl}</label><select data-p-i="${i}" data-p-key="params.${k}">` +
          opts.map(o => `<option value="${o}" ${part.params[k] === o ? 'selected' : ''}>${o}</option>`).join('') + '</select></div>';
      }
      return `<div class="field"><label>${lbl}</label>
        <input type="number" step="any" data-p-i="${i}" data-p-key="params.${k}" value="${part.params[k]}"></div>`;
    }).join('');
    const modeRow = i === 0 ? '' : `
      <label class="lbl">Modo de combinación</label>
      <select data-p-i="${i}" data-p-key="mode">${
        PART_MODES.map(m => `<option ${part.mode === m ? 'selected' : ''}>${m}</option>`).join('')}</select>`;
    const transformFields = TRANSFORM_FIELDS.map(([k, lbl]) =>
      `<div class="field"><label>${lbl}</label>
        <input type="number" step="any" data-p-i="${i}" data-p-key="transform.${k}" value="${part.transform[k]}"></div>`
    ).join('');
    return `<div class="op part">
      <div class="op-head"><span class="op-title">Pieza ${i + 1}${i === 0 ? ' (base)' : ''}</span>
        <div class="op-actions">
          <button class="move" data-p-up="${i}" ${i === 0 ? 'disabled' : ''} title="Subir">▲</button>
          <button class="move" data-p-down="${i}" ${i === parts.length - 1 ? 'disabled' : ''} title="Bajar">▼</button>
          <button class="rm" data-p-rm="${i}">✕</button>
        </div></div>
      <label class="lbl">Forma</label>${shapeSel}
      <div class="params" style="margin-top:8px">${shapeFields}</div>
      ${modeRow}
      <label class="lbl" style="margin-top:8px;display:block">Transform (mm / °)</label>
      <div class="params" style="margin-top:8px">${transformFields}</div>
    </div>`;
  }).join('') || '<div class="gallery-empty">Añade al menos 2 piezas para ensamblar.</div>';

  // El <select> de forma se clona del HTML de #base-type, que trae "selected"
  // fijo en Esfera — hay que forzar el valor real de cada pieza tras insertar.
  parts.forEach((part, i) => {
    const sel = list.querySelector(`[data-p-i="${i}"][data-p-key="type"]`);
    if (sel) sel.value = part.type;
  });

  list.querySelectorAll('[data-p-key]').forEach(el => {
    const evt = el.type === 'checkbox' ? 'change' : (el.tagName === 'SELECT' ? 'change' : 'input');
    el.addEventListener(evt, e => {
      const i = +e.target.dataset.pI, key = e.target.dataset.pKey;
      const isNum = e.target.type === 'number';
      const value = e.target.type === 'checkbox' ? e.target.checked
        : isNum ? parseFloat(e.target.value) : e.target.value;
      if (key === 'type') {
        parts[i].type = value;
        parts[i].params = defaultPartParams(value);
        selectedPartIndex = -1;
        renderParts();
        syncAssemblyViewer();
        return;
      }
      const [group, field] = key.split('.');
      if (field) parts[i][group][field] = value; else parts[i][group] = value;
      if (group === 'transform') applyGroupTransform(i);
      else if (group === 'params') syncAssemblyViewer();
    });
  });
  list.querySelectorAll('[data-p-rm]').forEach(el =>
    el.addEventListener('click', e => {
      pushHistory();
      parts.splice(+e.target.dataset.pRm, 1);
      selectedPartIndex = -1;
      renderParts();
      syncAssemblyViewer();
    }));
  list.querySelectorAll('[data-p-up]').forEach(el =>
    el.addEventListener('click', e => movePart(+e.target.dataset.pUp, -1)));
  list.querySelectorAll('[data-p-down]').forEach(el =>
    el.addEventListener('click', e => movePart(+e.target.dataset.pDown, 1)));
}

function buildSpec() {
  let base;
  if (assemblyMode && parts.length) {
    base = { type: 'assembly', params: { parts: JSON.parse(JSON.stringify(parts)) } };
  } else {
    base = readBase();
  }
  base.auto_support = document.getElementById('base-auto-support').checked;
  base.clean_islands = document.getElementById('base-clean-islands').checked;
  base.reinforce_edges = document.getElementById('base-reinforce-edges').checked;
  base.edge_radius = parseFloat(document.getElementById('base-edge-radius').value) || 1.8;
  return {
    base, ops,
    gate: {
      build_volume: {
        x_mm: parseFloat(document.getElementById('bed-x').value) || 220,
        y_mm: parseFloat(document.getElementById('bed-y').value) || 220,
        z_mm: parseFloat(document.getElementById('bed-z').value) || 250,
      },
    },
    lamp: {
      light_source: document.getElementById('lamp-light-source').value,
      spindle_radius: parseFloat(document.getElementById('lamp-spindle-radius').value) || 8,
      spindle_turns: parseFloat(document.getElementById('lamp-spindle-turns').value) || 6,
      connection_type: document.getElementById('lamp-connection').value,
      export_part: document.getElementById('lamp-export-part').value,
      microtexture: document.getElementById('lamp-microtexture').value,
      custom_base: {
        socket_clearance: parseFloat(document.getElementById('socket-clearance').value) || 0.30,
        socket_depth: parseFloat(document.getElementById('socket-depth').value) || 8.0,
        socket_chamfer: parseFloat(document.getElementById('socket-chamfer').value) || 1.0,
        footprint_margin: parseFloat(document.getElementById('footprint-margin').value) || 6.0,
        pedestal_height: parseFloat(document.getElementById('pedestal-height').value) || 15.0,
        bevel_angle: parseFloat(document.getElementById('bevel-angle').value) || 45.0,
        magnet_diameter: parseFloat(document.getElementById('magnet-diameter').value) || 6.2,
        magnet_depth: parseFloat(document.getElementById('magnet-depth').value) || 2.2,
        magnet_count: parseInt(document.getElementById('magnet-count').value) || 4,
        glow_width: parseFloat(document.getElementById('glow-width').value) || 3.0,
        glow_height: parseFloat(document.getElementById('glow-height').value) || 4.0,
      },
    },
  };
}

// ── Proyectos: guardar/cargar diseños persistidos en el servidor ─────────────
function captureThumbnail() {
  return viewerOk ? renderer.domElement.toDataURL('image/png') : null;
}

async function saveProject() {
  const nameEl = document.getElementById('project-name');
  const name = nameEl.value.trim() || 'Sin título';
  try {
    const r = await fetch('/api/projects', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, spec: buildSpec(), thumbnail: captureThumbnail() }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'error');
    nameEl.value = '';
    setStatus('Proyecto guardado ✓');
    await loadProjects();
  } catch (e) {
    setStatus('Error guardando proyecto: ' + e.message, 'err');
  }
}

async function loadProjects() {
  const gallery = document.getElementById('project-gallery');
  try {
    const d = await (await fetch('/api/projects')).json();
    const items = (d.projects || []);
    if (!items.length) {
      gallery.innerHTML = '<div class="gallery-empty">Sin proyectos guardados todavía.</div>';
      return;
    }
    gallery.innerHTML = items.map(p => `
      <div class="gallery-item" data-load="${p.id}">
        <button class="gallery-del" data-del="${p.id}" title="Eliminar">✕</button>
        ${p.thumbnail ? `<img class="gallery-thumb" src="${p.thumbnail}">` : '<div class="gallery-thumb"></div>'}
        <div class="gallery-name">${p.name}</div>
      </div>`).join('');
    gallery.querySelectorAll('[data-load]').forEach(el =>
      el.addEventListener('click', e => {
        if (e.target.closest('[data-del]')) return;
        applyProject(e.currentTarget.dataset.load);
      }));
    gallery.querySelectorAll('[data-del]').forEach(el =>
      el.addEventListener('click', async e => {
        e.stopPropagation();
        await fetch(`/api/projects/${e.currentTarget.dataset.del}`, { method: 'DELETE' });
        await loadProjects();
      }));
  } catch (e) {
    gallery.innerHTML = '<div class="gallery-empty">Error cargando proyectos.</div>';
  }
}

async function applyProject(id) {
  try {
    const d = await (await fetch(`/api/projects/${id}`)).json();
    if (!d.ok) throw new Error(d.error || 'error');
    pushHistory();
    applySnap({ base: d.project.spec.base, ops: d.project.spec.ops || [] });
    setStatus('Proyecto cargado: ' + d.project.name);
  } catch (e) {
    setStatus('Error cargando proyecto: ' + e.message, 'err');
  }
}

function translateError(msg) {
  if (!msg) return 'Error desconocido en el servidor.';
  let cleanMsg = msg;
  if (msg.startsWith('Error: ')) {
    cleanMsg = msg.substring(7);
  }
  const msgLower = cleanMsg.toLowerCase();
  
  if (msgLower.includes("not watertight") || msgLower.includes("estanca") || msgLower.includes("open boundaries") || msgLower.includes("hole")) {
    return "Error: La pieza no es estanca (tiene agujeros o superficies abiertas). Solución: Intenta aumentar el grosor de pared de la base o reduce la densidad de las perforaciones.";
  }
  if (msgLower.includes("boolean") || msgLower.includes("difference") || msgLower.includes("intersection") || msgLower.includes("union") || msgLower.includes("combine")) {
    return "Error de unión o corte: Las operaciones o piezas intersectan de forma inválida o tienen caras coincidentes. Solución: Mueve ligeramente una de las piezas (0.1mm) para evitar que coincidan exactamente.";
  }
  if (msgLower.includes("none") && msgLower.includes("subscriptable")) {
    return "Error de geometría vacía: El motor ha devuelto un volumen vacío. Solución: Reduce el tamaño de las operaciones (espesor de patrón, inset) o aumenta las dimensiones del objeto base.";
  }
  if (msgLower.includes("qhull") || msgLower.includes("collinear") || msgLower.includes("voronoi")) {
    if (msgLower.includes("dimension") || msgLower.includes("collinear") || msgLower.includes("flat") || msgLower.includes("coplanar")) {
      return "Error en Voronoi: Las semillas del patrón han quedado alineadas en un mismo plano. Solución: Aumenta la altura de la pieza o reduce el borde (rim) de la textura orgánica.";
    }
  }
  if (msgLower.includes("out of bounds") || msgLower.includes("does not fit") || msgLower.includes("cama")) {
    return "Error de dimensiones: La pieza supera los límites de la cama de impresión física. Solución: Reduce el tamaño de la base o aumenta las dimensiones en el Gate FDM.";
  }
  if (msgLower.includes("nozzle") || msgLower.includes("layer height") || msgLower.includes("line width") || msgLower.includes("inclinación del patrón") || msgLower.includes("boquilla")) {
    return "Error en parámetros de G-code: " + cleanMsg;
  }
  if (msgLower.includes("timeout") || msgLower.includes("tiempo de espera")) {
    return "Error de tiempo de espera: La generación ha tardado demasiado en el servidor. Solución: Reduce la resolución del patrón (TPMS, Textura) o disminuye la densidad.";
  }
  
  return cleanMsg;
}

// ── Estado / red ──────────────────────────────────────────────────────────────
function setStatus(msg, mode = 'idle') {
  const s = document.getElementById('status');
  s.textContent = mode === 'err' ? translateError(msg) : msg;
  s.className = 'status' +
    (mode === 'err' ? ' err' : '') +
    (mode === 'busy' ? ' busy' : '');

  const logo = document.querySelector('.logo');
  if (logo) {
    logo.classList.remove('status-idle', 'status-working', 'status-error');
    if (mode === 'busy') {
      logo.classList.add('status-working');
    } else if (mode === 'err') {
      logo.classList.add('status-error');
    } else {
      logo.classList.add('status-idle');
    }
  }
}

function sleep(ms) { return new Promise(res => setTimeout(res, ms)); }

// El generate() real corre en un worker en background (services/jobs.py) para
// no bloquear el servidor con TPMS/lattice pesados o reintentos del gate FDM;
// aquí hacemos polling simple a /api/jobs/<id> hasta done|error.
async function pollJob(jobId, { intervalMs = 400, timeoutMs = 300000 } = {}) {
  const t0 = Date.now();
  while (Date.now() - t0 < timeoutMs) {
    const r = await fetch(`/api/jobs/${jobId}`);
    const d = await r.json();
    if (d.status === 'done') return d;
    if (d.status === 'error') throw new Error(d.error || 'error en el job');
    await sleep(intervalMs);
  }
  throw new Error('Tiempo de espera agotado generando la pieza.');
}

let lastGate = null;

function isForced() {
  const el = document.getElementById('force-unsafe');
  return !!(el && el.checked);
}

let isGeneratedState = false;

// El gate FAIL bloquea exportar/imprimir salvo que el usuario marque "forzar"
// explícitamente — nunca se entrega en silencio una pieza no imprimible.
function applyGateToButtons() {
  const blocked = lastGate && lastGate.verdict === 'FAIL' && !isForced();
  const hasMesh = !!currentUuid;

  document.querySelectorAll('#generate, #generate-topbar').forEach(genBtn => {
    genBtn.disabled = false;
    genBtn.classList.remove('working');
    if (genBtn.classList.contains('btn-run-circle')) {
      genBtn.innerHTML = '⚙';
    } else {
      genBtn.innerHTML = '⚙ GENERAR LÁMPARA';
    }
  });

  const exportBtn = document.getElementById('export');
  if (exportBtn) {
    exportBtn.disabled = !hasMesh || blocked;
  }

  const gcodeBtn = document.getElementById('gcode-gen');
  if (gcodeBtn) gcodeBtn.disabled = !hasMesh || blocked;

  const moonBtn = document.getElementById('moonraker-send');
  if (moonBtn) moonBtn.disabled = !hasMesh || blocked;
}

function renderGateBadge(gate) {
  lastGate = gate;
  const el = document.getElementById('gate-badge');
  if (!el) return;
  if (!gate) { el.textContent = ''; el.className = 'gate-badge'; applyGateToButtons(); return; }
  el.className = 'gate-badge gate-' + gate.verdict.toLowerCase();
  const parts = [`Imprimibilidad: ${gate.verdict}`];
  if (gate.vein_mm != null) parts.push(`vena ${gate.vein_mm}mm`);
  if (gate.bridge_mm != null) parts.push(`puente ${gate.bridge_mm}mm`);
  if (gate.bed_fit) parts.push(`tamaño ${gate.bed_fit.size_mm.join('×')}mm`);
  if (gate.reasons && gate.reasons.length) parts.push(gate.reasons.join(' · '));
  el.textContent = parts.join(' — ');
  applyGateToButtons();
}

// Avisos de ajustes silenciosos de cell_size/resolución/n_cells que el
// backend aplica cuando el bbox (p. ej. tras redimensionar el objeto) excede
// los topes de rendimiento de tpms/lattice/voronoi — ver
// engine/pipeline.py::get_last_pattern_warnings(). No bloquean nada (a
// diferencia del gate FDM), solo informan de que el patrón generado difiere
// de lo configurado.
function renderPatternWarnings(warnings) {
  const el = document.getElementById('pattern-warning-badge');
  if (!el) return;
  if (!warnings || !warnings.length) { el.textContent = ''; return; }
  el.textContent = '⚠ ' + warnings.join(' · ');
}

document.getElementById('force-unsafe').addEventListener('change', applyGateToButtons);

function _blockedByMissingUpload() {
  const baseType = document.getElementById('base-type').value;
  return !assemblyMode && baseType === 'upload' && !uploadedRef;
}

async function handleMainAction() {
  await generate();
}

// Vista previa rápida (resolución recortada, sin gate FDM ni reintentos, ver
// pipeline.preview_ops): pensada para iterar parámetros de ops sin esperar una
// generación completa. Nunca deja el resultado exportable — currentUuid queda
// a null y el badge de gate se limpia, así que Exportar/G-code/Moonraker
// siguen deshabilitados hasta pulsar GENERAR de verdad.
async function previewOps() {
  if (_blockedByMissingUpload()) {
    setStatus('Sube un STL antes de previsualizar.', 'err');
    return;
  }
  setStatus('Vista previa…', 'busy');
  document.getElementById('preview-ops').disabled = true;
  try {
    const r = await fetch('/api/preview_ops', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildSpec()),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'error de vista previa');
    showMesh(d.positions, d.indices);
    document.getElementById('stats').textContent =
      formatStats(d.stats) + '\n▸ vista previa (baja resolución, no exportable)';
    currentUuid = null;
    isGeneratedState = false;
    renderGateBadge(null);
    setStatus('Vista previa ✓ — pulsa ⚙ para el resultado final e imprimible.');
  } catch (e) {
    setStatus('Error: ' + e.message, 'err');
  } finally {
    document.getElementById('preview-ops').disabled = false;
  }
}

async function generate() {
  if (_blockedByMissingUpload()) {
    setStatus('Sube un STL antes de generar.', 'err');
    return;
  }
  if (opsInfeasibleReason) {
    setStatus(opsInfeasibleReason, 'err');
    return;
  }
  pushHistory();
  setStatus('Encolando…', 'busy');
  document.querySelectorAll('#generate, #generate-topbar').forEach(genBtn => {
    genBtn.disabled = true;
    genBtn.classList.add('working');
  });
  try {
    const r = await fetch('/api/generate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildSpec()),
    });
    const enq = await r.json();
    if (!enq.ok) throw new Error(enq.error || 'error');
    setStatus('Generando…', 'busy');
    const d = await pollJob(enq.job_id);
    if (!d.ok) throw new Error(d.error || 'error');
    currentUuid = d.uuid;
    isGeneratedState = true;
    try {
      showMesh(d.positions, d.indices);
    } catch (meshErr) {
      console.warn('Visor 3D showMesh warning:', meshErr);
    }
    document.getElementById('stats').textContent = formatStats(d.stats);
    renderGateBadge(d.gate);  // habilita/bloquea export y fabricación según el veredicto
    renderPatternWarnings(d.warnings);
    setStatus('Listo ✓');
    updateGcodePreview();
  } catch (e) {
    isGeneratedState = false;
    setStatus('Error: ' + e.message, 'err');
  } finally {
    applyGateToButtons();
  }
}

async function generateGcode() {
  if (!currentUuid) return;
  setStatus('Generando G-code…', 'busy');
  try {
    const r = await fetch('/api/gcode', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        uuid: currentUuid,
        force: isForced(),
        filename: document.getElementById('export-name').value,
        print_mode: document.getElementById('gcode-mode').value,
        pattern: document.getElementById('gcode-pattern').value,
        amplitude: parseFloat(document.getElementById('gcode-amp').value),
        frequency: parseFloat(document.getElementById('gcode-freq').value),
        print_speed: parseInt(document.getElementById('gcode-speed').value),
        layer_height: parseFloat(document.getElementById('gcode-lh').value),
        nozzle_diameter: parseFloat(document.getElementById('gcode-nozzle-dia').value),
        nozzle_style: document.getElementById('gcode-nozzle-style').value,
        artistic_amplitude: parseFloat(document.getElementById('gcode-art-amp').value),
        artistic_frequency: parseFloat(document.getElementById('gcode-art-freq').value),
        artistic_phase: parseFloat(document.getElementById('gcode-art-phase').value),
      }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'error');
    const a = document.createElement('a');
    a.href = d.download_url; a.download = '';
    document.body.appendChild(a); a.click(); a.remove();
    setStatus(`G-code ✓ (${d.size_kb} KB · ${d.lines} líneas)`);
    await loadToolpathPreview(d.download_url);
  } catch (e) {
    setStatus('Error: ' + e.message, 'err');
  }
}

async function sendMoonraker() {
  if (!currentUuid) return;
  const url = document.getElementById('moonraker-url').value.trim();
  if (!url) { setStatus('Introduce la URL de Moonraker', 'err'); return; }
  setStatus('Enviando a impresora…', 'busy');
  try {
    const r = await fetch('/api/send_moonraker', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ uuid: currentUuid, moonraker_url: url, force: isForced(),
        filename: document.getElementById('export-name').value }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'error');
    setStatus('Enviado ✓ a ' + url);
  } catch (e) {
    setStatus('Error: ' + e.message, 'err');
  }
}

async function exportStl() {
  if (!currentUuid) return;
  setStatus(`Exportando (${quality})…`, 'busy');
  const genBtn = document.getElementById('generate');
  if (genBtn) {
    genBtn.disabled = true;
    genBtn.innerHTML = '⬇ DESCARGANDO…';
  }
  try {
    const r = await fetch('/api/export_stl', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ uuid: currentUuid, quality, force: isForced(),
        filename: document.getElementById('export-name').value }),
    });
    const d = await r.json();
    if (!d.ok) throw new Error(d.error || 'error');
    const a = document.createElement('a');
    a.href = d.download_url; a.download = '';
    document.body.appendChild(a); a.click(); a.remove();
    setStatus(`Descargado ✓ (${d.size_kb} KB)`);
  } catch (e) {
    setStatus('Error: ' + e.message, 'err');
  } finally {
    applyGateToButtons();
  }
}

// ── Eventos ───────────────────────────────────────────────────────────────────
document.getElementById('base-type').addEventListener('change', () => {
  renderBaseParams();
  validateUIState();
  validateOpsPrintability();
});
document.getElementById('base-params').addEventListener('input', () => {
  validateUIState();
  validateGcodeParams();
  validateOpsPrintability();
});
document.getElementById('base-params').addEventListener('change', () => {
  validateUIState();
  validateGcodeParams();
  validateOpsPrintability();
});

// Eventos de G-code y previsualización
['gcode-mode', 'gcode-pattern', 'gcode-amp', 'gcode-freq', 'gcode-speed', 'gcode-lh', 'gcode-nozzle-dia', 'gcode-nozzle-style', 'gcode-art-amp', 'gcode-art-freq', 'gcode-art-phase', 'gcode-preview-toggle'].forEach(id => {
  const el = document.getElementById(id);
  if (el) {
    el.addEventListener('input', validateGcodeParams);
    el.addEventListener('change', validateGcodeParams);
  }
});
const modeEl = document.getElementById('gcode-mode');
if (modeEl) {
  modeEl.addEventListener('change', updateGcodeUIControls);
}
document.getElementById('add-op').addEventListener('click', () =>
  addOp(document.getElementById('add-op-type').value));
document.querySelectorAll('#generate, #generate-topbar').forEach(b => b.addEventListener('click', handleMainAction));
document.getElementById('preview-ops').addEventListener('click', previewOps);
const expElem = document.getElementById('export');
if (expElem) expElem.addEventListener('click', exportStl);
document.getElementById('btn-undo').addEventListener('click', undo);
document.getElementById('btn-redo').addEventListener('click', redo);
document.getElementById('gcode-gen').addEventListener('click', generateGcode);
document.getElementById('moonraker-send').addEventListener('click', sendMoonraker);
document.querySelectorAll('.preset').forEach(b =>
  b.addEventListener('click', () => applyPreset(+b.dataset.preset)));
document.querySelectorAll('#quality-toggle .q').forEach(b =>
  b.addEventListener('click', () => {
    quality = b.dataset.q;
    document.querySelectorAll('#quality-toggle .q').forEach(x => x.classList.toggle('active', x === b));
  }));
document.getElementById('project-save').addEventListener('click', saveProject);
document.getElementById('lamp-shadow-toggle').addEventListener('change', updateLampShadowSimulation);
document.getElementById('lamp-light-z').addEventListener('input', e => {
  const valSpan = document.getElementById('lamp-light-z-val');
  if (valSpan) valSpan.innerText = e.target.value;
  updateLampShadowSimulation();
});
document.getElementById('lamp-light-source').addEventListener('change', e => {
  document.getElementById('spindle-settings').style.display = e.target.value === 'spindle' ? 'block' : 'none';
  previewOps();
});
document.getElementById('lamp-spindle-radius').addEventListener('change', previewOps);
document.getElementById('lamp-spindle-turns').addEventListener('change', previewOps);
document.getElementById('lamp-connection').addEventListener('change', previewOps);
document.getElementById('lamp-export-part').addEventListener('change', previewOps);
document.getElementById('lamp-translucent-toggle').addEventListener('change', updateMaterialTranslucency);
document.getElementById('lamp-overhang-toggle').addEventListener('change', updateOverhangVisualization);
document.getElementById('lamp-clip-toggle').addEventListener('change', updateClippingPlane);
document.getElementById('lamp-clip-z').addEventListener('input', e => {
  const valSpan = document.getElementById('lamp-clip-z-val');
  if (valSpan) valSpan.innerText = e.target.value;
  updateClippingPlane();
});
document.getElementById('lamp-microtexture').addEventListener('change', () => {
  updateMaterialTranslucency();
  previewOps();
});
document.getElementById('base-auto-support').addEventListener('change', previewOps);
document.getElementById('base-clean-islands').addEventListener('change', previewOps);
document.getElementById('base-reinforce-edges').addEventListener('change', e => {
  document.getElementById('edge-radius-container').style.display = e.target.checked ? 'block' : 'none';
  previewOps();
});
document.getElementById('base-edge-radius').addEventListener('change', previewOps);


document.querySelectorAll('#base-mode-toggle .q').forEach(b =>
  b.addEventListener('click', () => {
    if (b.dataset.mode === (assemblyMode ? 'assembly' : 'simple')) return;
    pushHistory();
    setAssemblyMode(b.dataset.mode === 'assembly');
    if (assemblyMode && parts.length === 0) {
      // Semilla cómoda: arranca el ensamblaje con la forma simple actual.
      _pushPart(document.getElementById('base-type').value);
      syncAssemblyViewer();
    }
    renderParts();
  }));
document.getElementById('add-part').addEventListener('click', () =>
  addPart(document.getElementById('add-part-type').value));

// ── Pestañas de Navegación del Panel ─────────────────────────────────────────
document.querySelectorAll('.panel-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.panel-tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => {
      c.classList.remove('active');
      c.style.display = 'none';
    });
    tab.classList.add('active');
    const targetId = tab.dataset.tab;
    const targetEl = document.getElementById(targetId);
    if (targetEl) {
      targetEl.classList.add('active');
      targetEl.style.display = 'block';
    }
  });
});

// ── Sincronización de Bases Custom (4 Opciones) ─────────────────────────────
const customBaseModeEl = document.getElementById('custom-base-mode');
const lampConnectionEl = document.getElementById('lamp-connection');

const baseDescriptions = {
  none: "Figura limpia sin base extra. No se genera pedestal ni cavidades para la luz.",
  boolean_socket: "Crea una cavidad negativa de la propia figura en el pedestal para un encaje FDM suave y exacto sin holguras.",
  organic_footprint: "Calcula la huella 2D de la pantalla y extruye un pedestal orgánico con la misma silueta exterior.",
  magnetic_snap: "Combina el zócalo negativo FDM con alojamientos circulares para imanes de neodimio de fijación rápida.",
  glow_ring: "Eleva la figura sobre apoyos creando una ranura perimetral para difusión de luz ambiental inferior (efecto halo)."
};

function updateCustomBaseUI() {
  if (!customBaseModeEl || !lampConnectionEl) return;
  const customModes = ['boolean_socket', 'organic_footprint', 'magnetic_snap', 'glow_ring'];
  const connVal = lampConnectionEl.value;

  document.querySelectorAll('.custom-base-opt-block').forEach(b => b.style.display = 'none');

  let currentMode = customBaseModeEl.value;
  if (customModes.includes(connVal)) {
    currentMode = connVal;
    if (customBaseModeEl.value !== connVal) {
      customBaseModeEl.value = connVal;
    }
  } else {
    if (customBaseModeEl.value !== 'none' && !customModes.includes(customBaseModeEl.value)) {
      customBaseModeEl.value = 'none';
    }
    if (customBaseModeEl.value === 'none') {
      currentMode = 'none';
    }
  }

  const targetBlock = document.getElementById(`opt-block-${currentMode}`);
  if (targetBlock) targetBlock.style.display = 'block';

  const descEl = document.getElementById('custom-base-desc');
  if (descEl && baseDescriptions[currentMode]) {
    descEl.innerText = baseDescriptions[currentMode];
  }
}

if (customBaseModeEl) {
  customBaseModeEl.addEventListener('change', e => {
    const val = e.target.value;
    if (val === 'none') {
      if (lampConnectionEl) lampConnectionEl.value = 'solid';
    } else {
      if (lampConnectionEl) lampConnectionEl.value = val;
    }
    updateCustomBaseUI();
    previewOps();
  });
}

if (lampConnectionEl) {
  lampConnectionEl.addEventListener('change', e => {
    const val = e.target.value;
    if (['boolean_socket', 'organic_footprint', 'magnetic_snap', 'glow_ring'].includes(val)) {
      if (customBaseModeEl) customBaseModeEl.value = val;
    } else {
      if (customBaseModeEl) customBaseModeEl.value = 'none';
    }
    updateCustomBaseUI();
    previewOps();
  });
}

const genCustomBtn = document.getElementById('generate-custom-base-btn');
if (genCustomBtn) {
  genCustomBtn.addEventListener('click', handleMainAction);
}

// Inicializar estado de interfaz de Base Custom
updateCustomBaseUI();


// Init — defer al siguiente frame para que el layout esté calculated
requestAnimationFrame(() => {
  initViewer();
  renderBaseParams();
  document.getElementById('add-part-type').innerHTML =
    assemblySafeOptionsHtml(document.getElementById('base-type').innerHTML);
  addOp('tpms');
  loadProjects();
  updateGcodeUIControls();
  setStatus('Configura y pulsa GENERAR.');
});
