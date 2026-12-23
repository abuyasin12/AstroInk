# AsterInk recognition API. Build from the repository root:
#   docker build -f service/Dockerfile -t asterink-api .
# Models are not in the image: mount the release directory at /models (read-only).
FROM node:24-bookworm-slim
ENV NODE_ENV=production
WORKDIR /app
COPY package.json ./
COPY LICENSE NOTICE ./
COPY LICENSES ./LICENSES
COPY src ./src
COPY service/package.json service/package-lock.json ./service/
RUN cd service && npm ci --omit=dev --ignore-scripts && npm cache clean --force
COPY service/src ./service/src
COPY service/public ./service/public
USER node
WORKDIR /app/service
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD node -e "fetch('http://127.0.0.1:8080/healthz').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "src/server.ts"]
