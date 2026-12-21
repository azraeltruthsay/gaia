import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { WebSocketServer } from 'ws';
import { TelemetryHub } from './telemetryHub.js';
import { bridgeTerminalWebSocket, proxyHttpRequest, rejectUpgrade } from './proxy.js';

const MIME_TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.ico': 'image/x-icon',
  '.woff2': 'font/woff2',
  '.woff': 'font/woff',
};

export interface StudioServerOptions {
  port?: number;
  host?: string;
  gaiaWebUrl?: string;
  gaiaAudioUrl?: string;
  staticDistDir?: string;
}

export interface StudioServerHandle {
  port: number;
  hub: TelemetryHub;
  close: () => Promise<void>;
}

function resolveDefaultDistDir(): string {
  try {
    const here = path.dirname(fileURLToPath(import.meta.url));
    return path.resolve(here, '..', 'dist');
  } catch {
    return path.resolve(process.cwd(), 'dist');
  }
}

export async function startStudioServer(opts: StudioServerOptions = {}): Promise<StudioServerHandle> {
  const port = opts.port ?? Number(process.env.GAIA_STUDIO_PORT || 6416);
  const host = opts.host ?? process.env.GAIA_STUDIO_HOST ?? '0.0.0.0';
  const gaiaWebUrl = opts.gaiaWebUrl ?? process.env.GAIA_WEB_URL ?? 'http://127.0.0.1:6414';
  const gaiaAudioUrl = opts.gaiaAudioUrl ?? process.env.GAIA_AUDIO_URL ?? 'http://127.0.0.1:8081';
  const distDir = opts.staticDistDir ?? resolveDefaultDistDir();

  const hub = new TelemetryHub({ gaiaWebUrl, gaiaAudioUrl });
  hub.start();

  const telemetryWss = new WebSocketServer({ noServer: true });
  const terminalWss = new WebSocketServer({ noServer: true });

  telemetryWss.on('connection', (ws) => {
    hub.addClient(ws);
  });

  terminalWss.on('connection', (ws, req) => {
    bridgeTerminalWebSocket(ws, req, gaiaWebUrl);
  });

  const server = http.createServer((req, res) => {
    const urlPath = (req.url || '/').split('?')[0];

    // Studio health endpoint
    if (urlPath === '/studio/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          ok: true,
          service: 'gaia-studio',
          gaiaWebUrl,
          gaiaAudioUrl,
          clients: hub.getClientCount(),
          connected: hub.getSnapshot().connected,
        }),
      );
      return;
    }

    // Proxy GAIA Web API, chat streams, and static brain assets
    if (
      urlPath.startsWith('/api/') ||
      urlPath === '/process_user_input' ||
      urlPath === '/process_user_input_multipart' ||
      urlPath.startsWith('/static/') ||
      urlPath === '/health'
    ) {
      proxyHttpRequest(req, res, gaiaWebUrl);
      return;
    }

    // Proxy GAIA Audio HTTP controls (/audio-api/mute, /audio-api/unmute, /audio-api/status)
    if (urlPath.startsWith('/audio-api/')) {
      proxyHttpRequest(req, res, gaiaAudioUrl, (p) => p.replace(/^\/audio-api/, ''));
      return;
    }

    // Serve built React frontend in production mode
    if (fs.existsSync(distDir)) {
      const safeRel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
      const candidate = path.resolve(distDir, safeRel);
      const fileToServe =
        candidate.startsWith(distDir) && fs.existsSync(candidate) && fs.statSync(candidate).isFile()
          ? candidate
          : path.join(distDir, 'index.html');

      if (fs.existsSync(fileToServe)) {
        const ext = path.extname(fileToServe);
        res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
        fs.createReadStream(fileToServe).pipe(res);
        return;
      }
    }

    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(
      JSON.stringify({
        service: 'gaia-studio-hub',
        message: 'Telemetry hub & proxy running. Use Vite dev UI on :6417 or run `npm run build` to serve UI here.',
      }),
    );
  });

  server.on('upgrade', (req, socket, head) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/ws/telemetry') {
      telemetryWss.handleUpgrade(req, socket, head, (ws) => {
        telemetryWss.emit('connection', ws, req);
      });
      return;
    }
    if (urlPath === '/api/terminal/ws') {
      terminalWss.handleUpgrade(req, socket, head, (ws) => {
        terminalWss.emit('connection', ws, req);
      });
      return;
    }
    rejectUpgrade(socket, 404);
  });

  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, host, () => resolve());
  });

  const addr = server.address();
  const actualPort = typeof addr === 'object' && addr ? addr.port : port;
  console.log(`[gaia-studio] Hub & proxy listening on http://${host}:${actualPort} → web=${gaiaWebUrl} audio=${gaiaAudioUrl}`);

  return {
    port: actualPort,
    hub,
    close: async () => {
      hub.stop();
      telemetryWss.close();
      terminalWss.close();
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

// Run directly when executed as entry point
const isMain = (() => {
  try {
    return path.resolve(process.argv[1] || '') === path.resolve(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
})();

if (isMain) {
  startStudioServer().catch((err) => {
    console.error('[gaia-studio] Failed to start server:', err);
    process.exit(1);
  });
}
