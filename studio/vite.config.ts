import { defineConfig } from "vite";
import vue from "@vitejs/plugin-vue";
export default defineConfig({
  base: "/static/",
  plugins: [vue()],
  build: {
    outDir: "../scripts/openisac_studio/static",
    emptyOutDir: true,
    cssCodeSplit: false,
    rollupOptions: {
      input: "main.ts",
      output: {
        manualChunks(id) {
          if (id.includes("/zrender/")) return "renderer";
        },
        entryFileNames: "studio.mjs",
        chunkFileNames: "[name].mjs",
        assetFileNames: "studio.[ext]",
      },
    },
  },
});
