import type { AlertList, DetectionSnapshot, HealthStatus, WsMessage } from "../types";

// Falls back to the page's own origin (useful when NGINX reverse-proxies
// the API from the same host the frontend is served from).
const API_BASE_URL: string = import.meta.env.VITE_API_BASE_URL || window.location.origin;

function wsBaseUrl(): string {
  const url = new URL(API_BASE_URL);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString().replace(/\/$/, "");
}

async function getJson<T>(path: string): Promise<T> {
  const resp = await fetch(`${API_BASE_URL}${path}`);
  if (!resp.ok) {
    throw new Error(`${path} failed: ${resp.status} ${resp.statusText}`);
  }
  return (await resp.json()) as T;
}

export const api = {
  baseUrl: API_BASE_URL,
  videoFeedUrl: `${API_BASE_URL}/video_feed`,
  wsStreamUrl: `${wsBaseUrl()}/ws/stream`,

  getHealth: (): Promise<HealthStatus> => getJson<HealthStatus>("/health"),
  getDetections: (): Promise<DetectionSnapshot> => getJson<DetectionSnapshot>("/detections"),
  getAlerts: (limit = 50): Promise<AlertList> => getJson<AlertList>(`/alerts?limit=${limit}`),
};

export type StreamHandlers = {
  onFrame: (blobUrl: string) => void;
  onDetections: (snapshot: DetectionSnapshot) => void;
  onStateChange: (state: "connecting" | "open" | "closed" | "reconnecting") => void;
};

/**
 * Opens the WS video/detection stream with automatic reconnect
 * (exponential backoff capped at 10s). Returns a cleanup function.
 */
export function connectStream(handlers: StreamHandlers): () => void {
  let socket: WebSocket | null = null;
  let closedByCaller = false;
  let retryDelayMs = 1000;
  let lastBlobUrl: string | null = null;
  let retryTimer: ReturnType<typeof setTimeout> | null = null;

  const connect = () => {
    retryTimer = null;
    if (closedByCaller) return;
    handlers.onStateChange("connecting");
    socket = new WebSocket(api.wsStreamUrl);
    socket.binaryType = "blob";

    socket.onopen = () => {
      retryDelayMs = 1000;
      handlers.onStateChange("open");
    };

    socket.onmessage = (event: MessageEvent) => {
      if (typeof event.data === "string") {
        try {
          const message = JSON.parse(event.data) as WsMessage;
          if (message.type === "detections") {
            handlers.onDetections(message.data);
          }
        } catch {
          // ignore malformed JSON frame
        }
        return;
      }
      const blob = event.data as Blob;
      const url = URL.createObjectURL(blob);
      handlers.onFrame(url);
      if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
      lastBlobUrl = url;
    };

    socket.onclose = () => {
      if (closedByCaller) {
        handlers.onStateChange("closed");
        return;
      }
      handlers.onStateChange("reconnecting");
      retryTimer = setTimeout(connect, retryDelayMs);
      retryDelayMs = Math.min(retryDelayMs * 2, 10000);
    };

    socket.onerror = () => {
      socket?.close();
    };
  };

  connect();

  return () => {
    closedByCaller = true;
    if (retryTimer) clearTimeout(retryTimer);
    socket?.close();
    if (lastBlobUrl) URL.revokeObjectURL(lastBlobUrl);
  };
}
