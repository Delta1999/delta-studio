#!/usr/bin/env bash
# Delta Studio — arranque
#
# Usa SIEMPRE un venv local (.venv/), nunca "pip install --user": ese comando
# escribe en el Python global del sistema y afecta a otros proyectos.
set -e
cd "$(dirname "$0")"

if [ ! -d .venv ]; then
    echo "[Delta Studio] Creando entorno virtual .venv…"
    python3 -m venv .venv
fi

if ! .venv/bin/python -c "import flask, numpy, scipy, trimesh, manifold3d, skimage, fast_simplification, PIL" 2>/dev/null; then
    echo "[Delta Studio] Instalando dependencias en .venv (aislado del sistema)…"
    .venv/bin/pip install -q -r requirements.txt
fi

echo "[Delta Studio] http://localhost:7870"
exec .venv/bin/python app.py
