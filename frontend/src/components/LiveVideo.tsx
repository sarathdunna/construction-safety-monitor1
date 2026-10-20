import type { ConnectionState } from "../types";

interface LiveVideoProps {
  frameUrl: string | null;
  connectionState: ConnectionState;
  fallbackUrl: string;
  sourceConnected: boolean;
}

const STATE_LABEL: Record<ConnectionState, string> = {
  connecting: "Connecting…",
  open: "Live",
  reconnecting: "Reconnecting…",
  closed: "Disconnected",
};

export function LiveVideo({ frameUrl, connectionState, fallbackUrl, sourceConnected }: LiveVideoProps) {
  const showFallback = connectionState === "closed" && !frameUrl;

  return (
    <div className="panel live-video">
      <div className="panel-header">
        <h2>Live Feed</h2>
        <span className={`status-badge status-${connectionState}`}>{STATE_LABEL[connectionState]}</span>
      </div>

      <div className="video-frame">
        {frameUrl ? (
          <img src={frameUrl} alt="Live camera feed" />
        ) : showFallback ? (
          <img src={fallbackUrl} alt="Live camera feed (MJPEG fallback)" />
        ) : (
          <div className="video-placeholder">
            <span>{connectionState === "connecting" ? "Connecting to camera stream…" : "Waiting for frames…"}</span>
          </div>
        )}
      </div>

      {!sourceConnected && (
        <div className="banner banner-warning">
          Camera/RTSP/file source is not currently connected. The backend will retry automatically.
        </div>
      )}
    </div>
  );
}
