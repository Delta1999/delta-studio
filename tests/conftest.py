"""Aísla la sesión de pytest de la BD real de proyectos: cada corrida de tests
usa su propio projects.db temporal, nunca el de uso real del usuario.

Debe ejecutarse antes de que cualquier test module importe app/services.projects
(que crea la conexión con DB_PATH en tiempo de import) — pytest garantiza que
conftest.py se carga antes de recolectar los tests del directorio.
"""
import os
import tempfile

os.environ.setdefault(
    "DELTA_STUDIO_DB_PATH",
    os.path.join(tempfile.mkdtemp(prefix="delta_studio_test_"), "projects.db"),
)
