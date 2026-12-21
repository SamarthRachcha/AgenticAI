import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    // In dev, forward API calls to the Flask backend (python app.py on :5000)
    // so the UI can simply fetch('/ask') without CORS or hardcoded hosts.
    proxy: {
      '/ask': 'http://127.0.0.1:5000',
    },
  },
})
