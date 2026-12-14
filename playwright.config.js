// @ts-check
const { defineConfig, devices } = require('@playwright/test');

// Levanta el propio run.sh (venv aislado, ver README "Notas de entorno") como
// servidor de pruebas; Playwright espera a que el puerto responda y lo mata
// al terminar. No se reutiliza un servidor ya corriendo salvo en local, para
// no depender de que quede una instancia manual abierta en otra terminal.
module.exports = defineConfig({
  testDir: './e2e',
  timeout: 300_000,
  expect: { timeout: 180_000 },
  fullyParallel: false,
  workers: 1,
  reporter: 'list',
  use: {
    baseURL: 'http://localhost:7870',
    trace: 'retain-on-failure',
  },
  webServer: {
    command: './run.sh',
    url: 'http://localhost:7870',
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
  ],
});
