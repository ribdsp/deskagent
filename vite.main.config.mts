import { builtinModules } from "node:module";
import path from "node:path";
import { defineConfig } from "vite";

const nodeBuiltins = builtinModules.flatMap((name) => [name, `node:${name}`]);

export default defineConfig({
  resolve: {
    alias: { "@": path.resolve(__dirname, "./src") },
  },
  build: {
    rollupOptions: {
      // Native modules load from disk at runtime; bundling them breaks the
      // binding lookup -- rollup would inline the JS wrapper and leave
      // `better_sqlite3.node` behind. Add each one here as it arrives.
      external: [...nodeBuiltins, "better-sqlite3"],
    },
  },
  plugins: [
    {
      name: "restart",
      closeBundle() {
        process.stdin.emit("data", "rs");
      },
    },
  ],
});
