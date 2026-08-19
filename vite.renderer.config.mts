import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": path.resolve(__dirname, "./src") },
  },
  // Windows: with the default host Vite binds only to [::1], and the renderer
  // dies with ERR_CONNECTION_REFUSED. Forge hardcodes `http://localhost:${port}`
  // in the dev-server URL it hands the main process (plugin-vite's
  // pluginExposeRenderer reads only the port off the live listener), and
  // Chromium resolves that "localhost" to 127.0.0.1 without falling back to the
  // IPv6 loopback. Pinning Vite to the IPv4 literal makes both sides agree while
  // staying loopback-only. Only affects `vite dev`; `vite build` ignores this.
  server: {
    host: "127.0.0.1",
  },
});
