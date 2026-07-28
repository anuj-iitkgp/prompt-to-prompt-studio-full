/** @type {import('next').NextConfig} */
const BACKEND_URL = process.env.BACKEND_URL || "http://localhost:8000";

const nextConfig = {
  reactStrictMode: true,
  output: "standalone",
  async rewrites() {
    return [
      // Proxies browser calls to /api/backend/* -> FastAPI, and
      // /static/* -> FastAPI's image storage mount, so the frontend only
      // ever talks to its own origin (simpler CORS, works the same in
      // Docker where the backend has a different hostname).
      { source: "/api/backend/:path*", destination: `${BACKEND_URL}/:path*` },
      { source: "/static/:path*", destination: `${BACKEND_URL}/static/:path*` },
    ];
  },
};

export default nextConfig;
