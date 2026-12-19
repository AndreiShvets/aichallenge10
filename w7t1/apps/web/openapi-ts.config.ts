import { defineConfig } from '@hey-api/openapi-ts';

// Контракт — единый источник истины для веба, мобилки и бэкенда. Клиент не пишется руками:
// он перегенерируется перед каждой сборкой, поэтому рассинхрон с контрактом невозможен.
export default defineConfig({
  input: '../../openapi/openapi.yaml',
  output: 'src/api/generated',
  plugins: [
    '@hey-api/typescript',
    '@hey-api/sdk',
    {
      name: '@hey-api/client-fetch',
      // Адрес сервера клиент получает при создании из нашей функции, а не из поля servers спецификации.
      runtimeConfigPath: './src/api/runtime.ts',
    },
  ],
});
