import { useEffect, useState } from "react";
import { AlertPanel } from "./components/AlertPanel";
import { DetectionPanel } from "./components/DetectionPanel";
import { ExplainabilityPanel } from "./components/ExplainabilityPanel";
import { LiveVideo } from "./components/LiveVideo";
import { api, connectStream } from "./services/api";
import type { Alert, ConnectionState, DetectionSnapshot, HealthStatus } from "./types";

const ALERTS_POLL_MS = 5000;
const HEALTH_POLL_MS = 5000;

export default function App() {
  const [frameUrl, setFrameUrl] = useState<string | null>(null);
  const [snapshot, setSnapshot] = useState<DetectionSnapshot | null>(null);
  const [connectionState, setConnectionState] = useState<ConnectionState>("connecting");
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [alertsLoading, setAlertsLoading] = useState(true);
  const [alertsError, setAlertsError] = useState<string | null>(null);

  useEffect(() => {
    const cleanup = connectStream({
      onFrame: setFrameUrl,
      onDetections: setSnapshot,
      onStateChange: setConnectionState,
    });
    return cleanup;
  }, []);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const h = await api.getHealth();
        if (!cancelled) setHealth(h);
      } catch {
        if (!cancelled) setHealth(null);
      }
    };
    poll();
    const id = setInterval(poll, HEALTH_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    const poll = async () => {
      try {
        const result = await api.getAlerts(100);
        if (!cancelled) {
          setAlerts(result.alerts);
          setAlertsError(null);
        }
      } catch (err) {
        if (!cancelled) setAlertsError(err instanceof Error ? err.message : "unknown error");
      } finally {
        if (!cancelled) setAlertsLoading(false);
      }
    };
    poll();
    const id = setInterval(poll, ALERTS_POLL_MS);
    return () => {
      cancelled = true;
      clearInterval(id);
    };
  }, []);

  const ppeEnabled = snapshot?.ppe_enabled ?? health?.ppe_model_loaded ?? false;

  return (
    <div className="app">
      <header className="app-header">
        <div className="app-title">
          <span className="app-title-icon" aria-hidden>
            🦺
          </span>
          <div>
            <h1>Construction Safety Monitor</h1>
            <p className="app-subtitle">
              Camera <strong>{health?.camera_id ?? snapshot?.camera_id ?? "—"}</strong> · Device{" "}
              <strong>{health?.device ?? snapshot?.device ?? "—"}</strong>
            </p>
          </div>
        </div>
        <div className="app-header-status">
          <span className={`status-dot ${health?.status === "healthy" ? "status-dot-ok" : "status-dot-bad"}`} />
          {health?.status === "healthy" ? "Backend healthy" : "Backend unreachable"}
        </div>
      </header>

      <div className="disclaimer-banner">
        Decision-support only. This system requires site-specific model validation and must not be used as the
        sole safety control.
      </div>

      <main className="app-grid">
        <div className="app-col-main">
          <LiveVideo
            frameUrl={frameUrl}
            connectionState={connectionState}
            fallbackUrl={api.videoFeedUrl}
            sourceConnected={health?.video_source_connected ?? false}
          />
          <DetectionPanel snapshot={snapshot} />
        </div>
        <div className="app-col-side">
          <AlertPanel alerts={alerts} ppeEnabled={ppeEnabled} loading={alertsLoading} error={alertsError} />
          <ExplainabilityPanel snapshot={snapshot} />
        </div>
      </main>
    </div>
  );
}
