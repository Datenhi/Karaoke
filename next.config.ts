import type { NextConfig } from "next";

const nextConfig: NextConfig = {
    serverExternalPackages: ["@prisma/client"],
    output: "standalone",
    outputFileTracingExcludes: {
        "*": [
            "./desktop-resources/**",
            "./storage/**",
            "./python/**",
            "./src/**",
            "./desktop/**",
            "./.venv/**",
            "./python/.venv/**",
            "./node_modules/.cache/**",
        ],
      },
};

export default nextConfig;