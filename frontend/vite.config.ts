import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  // In development the API is proxied, so no CORS setup is needed.
  server: { proxy: { "/api": process.env.API_PROXY ?? "http://localhost:8000" } },
});
