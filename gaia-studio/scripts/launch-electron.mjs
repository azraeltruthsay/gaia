#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const isDev = process.argv.includes('--dev');

const electronEntry = path.join(root, 'dist-electron', 'main.cjs');
if (!fs.existsSync(electronEntry)) {
  console.error('[gaia-studio] dist-electron/main.cjs not found. Run `npm run build:electron` first.');
  process.exit(1);
}

const args = [electronEntry];
if (isDev) args.push('--dev');

// The electron package exports the path to its real binary (electron.exe on
// Windows). Spawning node_modules/.bin/electron.cmd instead fails with EINVAL:
// Node refuses to run .cmd/.bat files without a shell (CVE-2024-27980).
const require = createRequire(import.meta.url);
let electronBin;
try {
  electronBin = require('electron');
} catch (err) {
  console.error('[gaia-studio] Electron binary not installed:', err.message);
  console.error('Run `node node_modules/electron/install.js` (npm may have skipped its install script).');
  process.exit(1);
}

const env = { ...process.env };
if (isDev) env.GAIA_STUDIO_DEV = '1';

const child = spawn(electronBin, args, {
  cwd: root,
  stdio: 'inherit',
  env,
});

child.on('exit', (code) => process.exit(code ?? 0));
