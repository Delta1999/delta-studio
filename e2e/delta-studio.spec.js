// @ts-check
const { test, expect } = require('@playwright/test');

// Flujo cubierto (Misión 5): generar -> gate bloquea export si FAIL ->
// guardar proyecto -> cargarlo -> reordenar ops. Evita esperas por timeout
// fijo: siempre se espera a un texto o estado concreto (ver web/testing.md).

test.beforeEach(async ({ page }) => {
  await page.goto('/');
  // El init hace requestAnimationFrame + carga async de la galería de proyectos.
  await expect(page.locator('#ops-list .op')).toHaveCount(1);
});

test('generar una pieza por defecto renderiza malla y habilita exportar', async ({ page }) => {
  await page.click('#generate');
  await expect(page.locator('#gate-badge')).not.toBeEmpty({ timeout: 180_000 });
  await expect(page.locator('#status')).toHaveText('Listo ✓');
  await expect(page.locator('#export')).toBeEnabled();
  await expect(page.locator('#stats')).toContainText('caras');
});

test('gate FAIL por no caber en la cama bloquea exportar hasta forzar', async ({ page }) => {
  // Esfera radio 20mm (Ø40mm) por defecto vs. cama de 5mm: no cabe, FAIL
  // garantizado y determinista (no depende de heurísticas de vena/puente).
  await page.fill('#bed-x', '5');
  await page.fill('#bed-y', '5');
  await page.fill('#bed-z', '5');
  await page.click('#generate');
  await expect(page.locator('#gate-badge')).toContainText('FAIL', { timeout: 180_000 });
  await expect(page.locator('#export')).toBeDisabled();
  await expect(page.locator('#gcode-gen')).toBeDisabled();
  await expect(page.locator('#moonraker-send')).toBeDisabled();

  await page.check('#force-unsafe');
  await expect(page.locator('#export')).toBeEnabled();
  await expect(page.locator('#gcode-gen')).toBeEnabled();
});

test('guardar proyecto lo añade a la galería y cargarlo restaura el spec', async ({ page }) => {
  await page.selectOption('#base-type', 'box');
  const name = `E2E ${Date.now()}`;
  await page.fill('#project-name', name);
  await page.click('#project-save');

  const item = page.locator('.gallery-item', { hasText: name });
  await expect(item).toBeVisible({ timeout: 10_000 });

  // Cambia el estado actual antes de cargar, para verificar que sí se restaura.
  await page.selectOption('#base-type', 'sphere');
  await item.click();
  await expect(page.locator('#status')).toContainText('Proyecto cargado');
  await expect(page.locator('#base-type')).toHaveValue('box');

  // Limpieza: no dejar proyectos de test acumulándose entre corridas.
  await item.hover();
  await item.locator('.gallery-del').click();
  await expect(item).toHaveCount(0);
});

test('reordenar operaciones cambia el orden mostrado en la lista', async ({ page }) => {
  await page.selectOption('#add-op-type', 'texture');
  await page.click('#add-op');
  await expect(page.locator('#ops-list .op')).toHaveCount(2);

  const titleOf = (i) => page.locator('#ops-list .op').nth(i).locator('.op-title').innerText();
  const firstBefore = await titleOf(0);
  const secondBefore = await titleOf(1);
  expect(firstBefore).not.toEqual(secondBefore);

  await page.locator('#ops-list .op').nth(1).locator('[data-up]').click();

  expect(await titleOf(0)).toEqual(secondBefore);
  expect(await titleOf(1)).toEqual(firstBefore);
});

// ── Validación en vivo de imprimibilidad (mirror JS del gate FDM) ────────────
// Op por defecto tras beforeEach es un TPMS (cell_size=6, wall_thickness=1.2).

test('espesor por debajo de la vena mínima muestra aviso sin bloquear', async ({ page }) => {
  const wt = page.locator('#ops-list input[data-i="0"][data-key="wall_thickness"]');
  const field = wt.locator('xpath=..');

  await wt.fill('0.5');
  await expect(field).toHaveClass(/field-warn/);
  await expect(field.locator('.field-hint')).toContainText('vena mínima imprimible');
  await expect(page.locator('#generate')).toBeEnabled();
});

test('espesor por encima del techo de celda avisa que el patrón se volverá macizo', async ({ page }) => {
  const wt = page.locator('#ops-list input[data-i="0"][data-key="wall_thickness"]');
  const field = wt.locator('xpath=..');

  // cell_size=6 (por defecto) -> techo 6*0.4=2.4mm
  await wt.fill('4');
  await expect(field).toHaveClass(/field-warn/);
  await expect(field.locator('.field-hint')).toContainText('tamaño de celda');
});

test('textura con amplitud excesiva sobre base hueca bloquea Generar antes de encolar', async ({ page }) => {
  await page.selectOption('#base-type', 'sphere');
  await page.check('#base-hollow');
  await page.fill('#base-wall_thickness', '2');

  await page.selectOption('#add-op-type', 'texture');
  await page.click('#add-op');
  await expect(page.locator('#ops-list .op')).toHaveCount(2);

  const amp = page.locator('#ops-list input[data-key="amplitude"]').last();
  const field = amp.locator('xpath=..');
  await amp.fill('3'); // wall(2) - 2*3 < vena mínima -> inviable, sin auto-corrección posible

  await expect(field).toHaveClass(/field-fail/);
  await page.click('#generate');
  await expect(page.locator('#status')).toContainText('Configuración no imprimible');
  await expect(page.locator('#gate-badge')).toBeEmpty(); // nunca llegó a encolarse un job

  // Bajar la amplitud a un valor viable limpia el aviso y desbloquea Generar.
  await amp.fill('0.2');
  await expect(field).not.toHaveClass(/field-fail/);
});

// ── Ensamblaje multi-pieza (base "assembly": piezas con transform + modo) ────

test('ensamblaje: cambiar a modo ensamblaje siembra una pieza y permite generar', async ({ page }) => {
  await page.click('#base-mode-toggle button[data-mode="assembly"]');
  await expect(page.locator('#parts-list .part')).toHaveCount(1);

  await page.click('#add-part');
  await expect(page.locator('#parts-list .part')).toHaveCount(2);
  await page.fill('#parts-list [data-p-i="1"][data-p-key="transform.x"]', '30');

  await page.click('#generate');
  await expect(page.locator('#gate-badge')).not.toBeEmpty({ timeout: 150_000 });
  await expect(page.locator('#status')).toHaveText('Listo ✓');
  await expect(page.locator('#export')).toBeEnabled();
});

test('ensamblaje: reordenar piezas cambia el orden mostrado', async ({ page }) => {
  await page.click('#base-mode-toggle button[data-mode="assembly"]');
  await expect(page.locator('#parts-list .part')).toHaveCount(1);
  await page.click('#add-part');
  await expect(page.locator('#parts-list .part')).toHaveCount(2);

  await page.selectOption('#parts-list [data-p-i="1"][data-p-key="type"]', 'box');
  await page.locator('#parts-list .part').nth(1).locator('[data-p-up]').click();

  await expect(page.locator('#parts-list [data-p-i="0"][data-p-key="type"]')).toHaveValue('box');
});

test('ensamblaje: arrastrar una pieza en el visor actualiza su transform.x', async ({ page }) => {
  // syncAssemblyViewer() hace fetch a /api/preview_part y luego pinta con
  // Three.js — el listener de waitForResponse debe registrarse ANTES del
  // clic (Promise.all), si no la respuesta puede llegar antes de escuchar.
  await Promise.all([
    page.waitForResponse(r => r.url().includes('/api/preview_part')),
    page.click('#base-mode-toggle button[data-mode="assembly"]'),
  ]);
  await expect(page.locator('#parts-list .part')).toHaveCount(1);
  await page.waitForTimeout(300);

  const xBefore = await page.inputValue('#parts-list [data-p-i="0"][data-p-key="transform.x"]');
  expect(parseFloat(xBefore)).toBe(0);

  const box = await page.locator('#viewport').boundingBox();
  const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
  await page.mouse.move(cx, cy);
  await page.mouse.down();
  await page.mouse.move(cx + 80, cy, { steps: 10 });
  await page.mouse.up();

  const xAfter = await page.inputValue('#parts-list [data-p-i="0"][data-p-key="transform.x"]');
  expect(Math.abs(parseFloat(xAfter))).toBeGreaterThan(1);
});

test('subir STL + pulsar preset conserva la base subida (no la sustituye por la esfera del preset)', async ({ page }) => {
  // Bug real reportado: tras subir un STL y pulsar un preset (pensando en
  // "aplicarle" el patrón), Delta Studio sobrescribía en silencio la base
  // por la del preset (esfera/caja/cilindro) y descartaba el STL. Ver
  // applyPreset() — si hay un STL subido activo, el preset solo debe tocar
  // las ops, no la base.
  await page.selectOption('#base-type', 'upload');
  await expect(page.locator('#upload-file')).toBeVisible();
  await page.setInputFiles('#upload-file', 'e2e/fixtures/test_cylinder.stl');
  await expect(page.locator('#status')).toContainText('STL cargado', { timeout: 20_000 });

  await page.click('.preset[data-preset="0"]'); // preset Gyroid (base: sphere)
  await expect(page.locator('#base-type')).toHaveValue('upload');

  const [request] = await Promise.all([
    page.waitForRequest(r => r.url().includes('/api/generate')),
    page.click('#generate'),
  ]);
  const body = JSON.parse(request.postData());
  expect(body.base.type).toBe('upload');
  expect(body.base.ref).toBeTruthy();

  await expect(page.locator('#status')).toHaveText('Listo ✓', { timeout: 150_000 });
});
