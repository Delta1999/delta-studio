# Análisis técnico de Delta Studio

Documento honesto sobre qué hay, qué se verificó y qué falta.

## Qué problema resuelve y cómo
Los patrones procedurales (TPMS, lattice, Voronoi) generan mallas con paredes finísimas o puentes largos que fallan al imprimir en FDM. La decisión central del proyecto fue **medir sobre la geometría final** y no sobre los parámetros de cada generador: así el mismo gate sirve para cualquier operación presente o futura.

## Decisiones de diseño
1. **Gate genérico sobre la malla resuelta** (`engine/printability.py`): vena mínima por *ray casting* desde puntos de la superficie hacia el interior; voladizo por ángulo de cara agrupado en regiones contiguas (se mide el mayor *span* horizontal); ajuste al volumen de impresión por *bounding box*. Voladizo y puente solo generan `WARN` (es una aproximación, no un laminador real); la vena y la cama pueden dar `FAIL`.
2. **Autocorrección acotada** (`resolve_safe`): reintenta engordando pared/strut hasta un techo por patrón. Un fallo corregido en esta fase fue que el autocorrector, al engordar sin límite, llegaba a volver macizo el patrón (una esfera lisa de 2.048 caras en lugar de ~610.000 con el gyroid conservado). Se arregló con un techo del ~40 % del tamaño de celda y una prueba de regresión.
3. **Bloqueo real, no aviso**: con veredicto `FAIL` el servidor rechaza exportar, generar G-code y enviar a impresora. Forzar es una acción explícita.
4. **Jobs asíncronos**: la generación pesada va a un `ThreadPoolExecutor` y el cliente hace *polling*; el servidor ya no se congela con TPMS grandes. La caché de malla por sesión usa *lock* porque los workers escriben en paralelo.
5. **Booleanos con `manifold3d`** en lugar de CSG de `trimesh`, por robustez con mallas de cientos de miles de caras.

## Verificación
- `159 passed` en `pytest` ejecutado sobre la copia limpia que se publica (motor + API: gate, jobs, proyectos, ensamblaje, `preview_part`).
- 11 especificaciones Playwright E2E (generar, el gate bloquea la exportación en FAIL, guardar/cargar, reordenar operaciones, validación en vivo, ensamblaje, arrastrar pieza, subir STL). **No se han vuelto a ejecutar en esta copia.**
- Verificación visual en Chromium de gyroid, Voronoi `frame_only` y `shell_open` durante el desarrollo (capturas no incluidas).

## Limitaciones conocidas
- El gate **aproxima** puentes y voladizos; no sustituye a un laminador. Por eso solo avisa.
- El volumen de cama por defecto (220×220×250) es heredado de otra máquina; para una Sidewinder X1 (300×300×400) hay que fijarlo en la UI. Debería ser un perfil seleccionable.
- La URL de Moonraker no se valida contra SSRF: pensado para uso local de un solo usuario. No exponer a Internet.
- Sin autenticación ni control de cuota de subida de STL.
- Sin integración de texto→3D: se aplazó por coste (≈25 s por pieza con un LLM local) frente a la RAM disponible (8 GB).
- Con Python 3.15 algunas dependencias fijadas no compilan; probado en 3.14.

## Qué demuestra
Ingeniería de verificación aplicada a fabricación aditiva: un criterio medible (vena, puente, cama) conectado al flujo completo, con pruebas automáticas que cubren tanto el motor como la API y la interfaz.

## Posibles siguientes pasos
Perfiles de máquina (cama, boquilla, material), gate basado en el laminador real (OrcaSlicer en modo CLI) como segunda opinión, y capturas/GIF en el README.
