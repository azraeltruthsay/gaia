#!/usr/bin/env node
import { spawn } from 'node:child_process';
import fs from 'node:fs';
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

const electronBin = path.join(
  root,
  'node_modules',
  '.bin',
  process.platform === 'win32' ? 'electron.cmd' : 'electron',
);

const env = { ...process.env };
if (isDev) env.GAIA_STUDIO_DEV = '1';

const child = spawn(electronBin, args, {
  cwd: root,
  stdio: 'inherit',
  env,
});

child.on('exit', (code) => process.exit(code ?? 0));
