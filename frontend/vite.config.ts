import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const API_TARGET = "http://127.0.0.1:8000";
const PROXY_PATHS = [
  "/analyze",
  "/series",
  "/chart",
  "/replay",
  "/strategies",
  "/backtest",
  "/finder",
  "/paper-bot",
  "/research",
  "/health",
];

const proxy = Object.fromEntries(
  PROXY_PATHS.map((p) => [p, { target: API_TARGET, changeOrigin: true }])
);

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy,
  },
});
