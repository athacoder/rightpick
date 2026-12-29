import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./", // relative paths, so the built site works from any folder
  plugins: [react()],
  server: { fs: { allow: [".."] } }, // the results lie beside this folder
});
