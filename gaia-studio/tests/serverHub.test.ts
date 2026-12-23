// @vitest-environment node
import http from 'node:http';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import WebSocket from 'ws';
import { startStudioServer, type StudioServerHandle } from '../server/index';

describe('GAIA Studio Server & Multiplexed Telemetry Hub', () => {
  let mockWeb: http.Server;
  let mockWebPort = 0;
  let studio: StudioServerHandle;
  let sseRes: http.ServerResponse | null = null;

  beforeAll(async () => {
    mockWeb = http.createServer((req, res) => {
      if (req.url === '/api/system/lifecycle/state') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ state: 'focusing', vram_total_mb: 16384, vram_actual_used_mb: 13500 }));
        return;
      }
      if (req.url === '/api/system/consciousness') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ prime: { tier: 'prime', target: 'conscious', actual: 'conscious', ok: true } }));
        return;
      }
      if (req.url === '/api/activations/stream') {
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
        sseRes = res;
        res.write(
          `data: ${JSON.stringify({ ts: '2026-12-19T00:00:00Z', tier: 'prime', features: [{ idx: 42, layer: 35, strength: 14.5, label: 'deliberation' }] })}\n\n`,
        );
        return;
      }
      if (req.url === '/api/generation/stream' || req.url === '/api/autonomous/stream') {
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache' });
        res.write(':keepalive\n\n');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true, proxied: req.url }));
    });

    await new Promise<void>((resolve) => {
      mockWeb.listen(0, '127.0.0.1', () => {
        const addr = mockWeb.address();
        mockWebPort = typeof addr === 'object' && addr ? addr.port : 0;
        resolve();
      });
    });

    studio = await startStudioServer({
      port: 0,
      host: '127.0.0.1',
      gaiaWebUrl: `http://127.0.0.1:${mockWebPort}`,
      gaiaAudioUrl: 'http://127.0.0.1:1', // unreachable audio port — must degrade gracefully
    });
  });

  afterAll(async () => {
    sseRes?.end();
    await studio.close();
    await new Promise<void>((resolve) => mockWeb.close(() => resolve()));
  });

  it('serves /studio/health and proxies /api/* to upstream gaia-web', async () => {
    const health = await fetch(`http://127.0.0.1:${studio.port}/studio/health`).then((r) => r.json());
    expect(health.ok).toBe(true);
    expect(health.service).toBe('gaia-studio');

    const proxied = await fetch(`http://127.0.0.1:${studio.port}/api/palace/overview`).then((r) => r.json());
    expect(proxied.proxied).toBe('/api/palace/overview');
  });

  it('hydrates new WebSocket clients with snapshot and multiplexes live SSE activations', async () => {
    const received: Array<{ type: string; data?: unknown }> = [];

    await new Promise<void>((resolve, reject) => {
      const ws = new WebSocket(`ws://127.0.0.1:${studio.port}/ws/telemetry`);
      const timer = setTimeout(() => {
        ws.close();
        reject(new Error('Timed out waiting for telemetry messages'));
      }, 4000);

      ws.on('message', (raw) => {
        const msg = JSON.parse(raw.toString()) as { type: string; data?: unknown };
        received.push(msg);

        if (msg.type === 'snapshot' && sseRes) {
          sseRes.write(
            `data: ${JSON.stringify({ ts: '2026-12-19T00:00:01Z', tier: 'core', features: [{ idx: 7, layer: 12, strength: 9.2, label: 'curiosity' }] })}\n\n`,
          );
        }

        if (received.some((m) => m.type === 'snapshot') && received.some((m) => m.type === 'activation')) {
          clearTimeout(timer);
          ws.close();
          resolve();
        }
      });

      ws.on('error', (err) => {
        clearTimeout(timer);
        reject(err);
      });
    });

    const snap = received.find((m) => m.type === 'snapshot');
    const act = received.find((m) => m.type === 'activation');
    expect(snap).toBeDefined();
    expect(act).toBeDefined();
  });

  it('refuses cross-site writes and WebSocket upgrades, allows same-origin and originless', async () => {
    const base = `http://127.0.0.1:${studio.port}`;
    const evil = await fetch(`${base}/api/files/write/project/x.txt`, {
      method: 'PUT',
      headers: { Origin: 'https://evil.example', 'Content-Type': 'application/json' },
      body: '{"content":"x"}',
    });
    expect(evil.status).toBe(403);

    const same = await fetch(`${base}/api/chaos/inject`, { method: 'POST', headers: { Origin: base } });
    expect(same.status).toBe(200);
    const originless = await fetch(`${base}/api/chaos/inject`, { method: 'POST' });
    expect(originless.status).toBe(200);
    const crossGet = await fetch(`${base}/api/palace/overview`, { headers: { Origin: 'https://evil.example' } });
    expect(crossGet.status).toBe(200); // reads stay open; browsers block cross-site reads without CORS

    const refused = await new Promise<boolean>((resolve) => {
      const ws = new WebSocket(`ws://127.0.0.1:${studio.port}/api/terminal/ws`, { origin: 'https://evil.example' });
      ws.on('unexpected-response', (_req, res) => resolve(res.statusCode === 403));
      ws.on('open', () => {
        ws.close();
        resolve(false);
      });
      ws.on('error', () => {});
    });
    expect(refused).toBe(true);
  });
});
