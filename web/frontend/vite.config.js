import { wgslVitePlugin } from "@vgpu/wgsl/loader-vite";

export default {
  plugins: [wgslVitePlugin({ minify: true })],
  build: { outDir: "../static", emptyOutDir: true, assetsDir: "assets", target: "es2022" },
  server: { proxy: { "/api": "http://127.0.0.1:7860" } },
};
