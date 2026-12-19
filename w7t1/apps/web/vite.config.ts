import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

// В разработке страница и API на разных портах, поэтому /api проксируется к локальному бэкенду.
// В бою веб и API раздаёт один сервер — путь остаётся относительным.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: { '/api': 'http://127.0.0.1:8080' },
  },
  // Локальная проверка собранного веба против локального бэкенда — тот же прокси, что в разработке.
  preview: {
    proxy: { '/api': 'http://127.0.0.1:8080' },
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
});
