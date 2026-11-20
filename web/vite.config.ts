import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev server proxies the API (./start.sh on :8610). Production build is served by FastAPI.
const api = process.env.API_URL ?? "http://localhost:8610";
export default defineConfig({
  plugins: [react()],
  server: {
    host: true,
    proxy: {
      "/api": api,
      "/health": api,
      "/ws": { target: api.replace("http", "ws"), ws: true },
    },
  },
  build: { outDir: "dist", chunkSizeWarningLimit: 1500 },
});
