import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// On GitHub Pages the site lives under /<repo-name>/. The deploy workflow sets BASE_PATH;
// locally it is "/".
export default defineConfig({
  base: process.env.BASE_PATH || "/",
  plugins: [react()],
});
