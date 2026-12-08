import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig(({ command }) => ({
  base: process.env.VITE_BASE_PATH ?? (command === 'build' ? '/ai-visualizer/' : '/'),
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: false,
  },
}));
