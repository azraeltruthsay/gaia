import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import path from 'node:path';

const HUB_PORT = Number(process.env.GAIA_STUDIO_PORT || 6430);

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, 'src'),
    },
  },
  server: {
    port: 6431,
    strictPort: true,
    proxy: {
      '/api': {
        target: `http://127.0.0.1:${HUB_PORT}`,
        changeOrigin: true,
        ws: true,
      },
      '/process_user_input': {
        target: `http://127.0.0.1:${HUB_PORT}`,
        changeOrigin: true,
      },
      '/static': {
        target: `http://127.0.0.1:${HUB_PORT}`,
        changeOrigin: true,
      },
      '/audio-api': {
        target: `http://127.0.0.1:${HUB_PORT}`,
        changeOrigin: true,
      },
      '/ws': {
        target: `ws://127.0.0.1:${HUB_PORT}`,
        ws: true,
      },
    },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
    target: 'es2022',
  },
  test: {
    environment: 'jsdom',
    globals: true,
    include: ['tests/**/*.test.ts', 'tests/**/*.test.tsx'],
  },
});
