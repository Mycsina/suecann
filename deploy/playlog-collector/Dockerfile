FROM oven/bun:1-alpine

WORKDIR /app
RUN mkdir -p /data && chown bun:bun /data && chmod 0700 /data
COPY deploy/playlog-collector/server.ts /app/server.ts
USER bun

EXPOSE 3001
CMD ["bun", "run", "/app/server.ts"]
