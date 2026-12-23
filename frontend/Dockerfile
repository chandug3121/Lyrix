# syntax=docker/dockerfile:1
#
# The LyriX web page, served by nginx, which also forwards /api to the API
# server so the browser sees a single site. Used by ../docker-compose.yml.

FROM node:22-alpine AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
RUN npm run build

FROM nginx:1.29-alpine
# Filled in at startup by the nginx image (only LYRIX_API_UPSTREAM is replaced).
ENV LYRIX_API_UPSTREAM=api:8000 \
    NGINX_ENVSUBST_FILTER=^LYRIX_
COPY nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1/"]
