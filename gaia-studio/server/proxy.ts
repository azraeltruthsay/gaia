import http from 'node:http';
import type { IncomingMessage, ServerResponse } from 'node:http';
import type { Duplex } from 'node:stream';
import WebSocket from 'ws';

export interface ProxyTargets {
  gaiaWebUrl: string;
  gaiaAudioUrl: string;
}

export function proxyHttpRequest(
  req: IncomingMessage,
  res: ServerResponse,
  targetBaseUrl: string,
  rewritePath?: (path: string) => string,
): void {
  const target = new URL(targetBaseUrl);
  const rawPath = req.url || '/';
  const finalPath = rewritePath ? rewritePath(rawPath) : rawPath;

  const headers: http.OutgoingHttpHeaders = { ...req.headers };
  headers.host = target.host;
  delete headers.origin;
  delete headers.referer;

  const proxyReq = http.request(
    {
      protocol: target.protocol,
      hostname: target.hostname,
      port: target.port || (target.protocol === 'https:' ? 443 : 80),
      method: req.method,
      path: finalPath,
      headers,
    },
    (proxyRes) => {
      const resHeaders: http.OutgoingHttpHeaders = { ...proxyRes.headers };
      // Prevent buffering for NDJSON / SSE streams
      if (
        String(resHeaders['content-type'] || '').includes('event-stream') ||
        String(resHeaders['content-type'] || '').includes('ndjson')
      ) {
        resHeaders['x-accel-buffering'] = 'no';
        resHeaders['cache-control'] = 'no-cache';
      }
      res.writeHead(proxyRes.statusCode || 502, resHeaders);
      proxyRes.pipe(res);
    },
  );

  proxyReq.on('error', (err) => {
    if (!res.headersSent) {
      res.writeHead(502, { 'Content-Type': 'application/json' });
    }
    res.end(JSON.stringify({ error: `Upstream unreachable (${targetBaseUrl}): ${err.message}` }));
  });

  res.on('close', () => {
    if (!res.writableEnded && !proxyReq.destroyed) proxyReq.destroy();
  });

  req.pipe(proxyReq);
}

/**
 * Bidirectional WebSocket bridge for /api/terminal/ws -> gaia-web:6414/api/terminal/ws
 */
export function bridgeTerminalWebSocket(
  clientWs: WebSocket,
  req: IncomingMessage,
  gaiaWebUrl: string,
): void {
  const upstreamBase = gaiaWebUrl.replace(/^http/, 'ws').replace(/\/$/, '');
  const upstreamUrl = `${upstreamBase}${req.url || '/api/terminal/ws'}`;

  const upstream = new WebSocket(upstreamUrl);
  const pendingFromClient: Array<{ data: WebSocket.RawData; isBinary: boolean }> = [];

  upstream.on('open', () => {
    for (const item of pendingFromClient) {
      upstream.send(item.data, { binary: item.isBinary });
    }
    pendingFromClient.length = 0;
  });

  upstream.on('message', (data, isBinary) => {
    if (clientWs.readyState === WebSocket.OPEN) {
      clientWs.send(data, { binary: isBinary });
    }
  });

  upstream.on('close', (code) => {
    if (clientWs.readyState === WebSocket.OPEN) {
      clientWs.close(code >= 1000 && code < 5000 ? code : 1000);
    }
  });

  upstream.on('error', (err) => {
    if (clientWs.readyState === WebSocket.OPEN) {
      clientWs.send(JSON.stringify({ error: `Terminal upstream error: ${err.message}` }));
      clientWs.close(1011);
    }
  });

  clientWs.on('message', (data, isBinary) => {
    if (upstream.readyState === WebSocket.OPEN) {
      upstream.send(data, { binary: isBinary });
    } else if (upstream.readyState === WebSocket.CONNECTING) {
      pendingFromClient.push({ data, isBinary });
    }
  });

  clientWs.on('close', () => {
    if (upstream.readyState === WebSocket.OPEN || upstream.readyState === WebSocket.CONNECTING) {
      upstream.close();
    }
  });
}

export function rejectUpgrade(socket: Duplex, statusCode = 404): void {
  const reason = statusCode === 403 ? 'Forbidden' : 'Not Found';
  socket.write(`HTTP/1.1 ${statusCode} ${reason}\r\nConnection: close\r\n\r\n`);
  socket.destroy();
}
