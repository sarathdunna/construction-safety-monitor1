# Builds the React frontend and serves it (plus reverse-proxies the API)
# through NGINX. Build context must be the repository root, e.g.:
#   docker build -f deploy/nginx/Dockerfile -t safety-frontend .

FROM node:20-slim AS build
WORKDIR /build
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}
RUN npm run build

FROM nginx:1.27-alpine
COPY deploy/nginx/nginx.conf /etc/nginx/nginx.conf
COPY --from=build /build/dist /usr/share/nginx/html
EXPOSE 80
