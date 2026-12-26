# Stage 1: Build frontend (WASM and neural_teacher_v3_s2.bin are committed under code/frontend/src/)
# NOTE: the frontend lives at code/frontend/ since the repo restructure (c426825);
# the build context is the repo root (see deploy/docker-compose.yml).
FROM oven/bun:1-alpine AS builder

WORKDIR /build
COPY code/frontend/ frontend/
RUN cd frontend && bun install --frozen-lockfile && bun run build

# Stage 2: Serve static files
FROM nginx:1-alpine

COPY --from=builder /build/frontend/dist /usr/share/nginx/html
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
COPY deploy/nginx-security-headers.conf /etc/nginx/snippets/security-headers.conf

EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
