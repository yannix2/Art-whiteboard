import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const api = 'http://127.0.0.1:8000'

export default defineConfig({
  plugins: [react(), tailwindcss()],
  worker: { format: 'es' },
  server: {
    proxy: {
      '/predict': api,
      '/rooms': api,
      '/recordings': api,
      '/model': api,
      '/health': api,
      '/ws': { target: api, ws: true },
    },
  },
})
