import type { Alert } from "../types";

interface AlertPanelProps {
  alerts: Alert[];
  ppeEnabled: boolean;
  loading: boolean;
  error: string | null;
}

const SEVERITY_CLASS: Record<Alert["severity"], string> = {
  high: "severity-high",
  medium: "severity-medium",
  low: "severity-low",
};

export function AlertPanel({ alerts, ppeEnabled, loading, error }: AlertPanelProps) {
  return (
    <div className="panel">
      <div className="panel-header">
        <h2>Alerts</h2>
        <span className="badge">{alerts.length}</span>
      </div>

      {error && <div className="banner banner-error">Failed to load alerts: {error}</div>}

      {!ppeEnabled && !error && (
        <div className="banner banner-info">
          No PPE model is configured, so violation alerts cannot be generated yet. This panel will populate
          automatically once <code>PPE_MODEL_PATH</code> is set (Phase 2).
        </div>
      )}

      {loading && <div className="empty-state">Loading alerts…</div>}

      {!loading && alerts.length === 0 && !error && (
        <div className="empty-state">No alerts recorded.</div>
      )}

      <ul className="alert-list">
        {alerts.map((alert) => (
          <li key={alert.id} className={`alert-item ${SEVERITY_CLASS[alert.severity]}`}>
            <div className="alert-item-header">
              <span className="alert-type">{alert.violation_type.replace(/_/g, " ")}</span>
              <span className="alert-severity">{alert.severity}</span>
            </div>
            <div className="alert-meta">
              {alert.camera_id} · {new Date(alert.timestamp).toLocaleString()}
            </div>
            <div className="alert-description">{alert.rule_description}</div>
          </li>
        ))}
      </ul>
    </div>
  );
}
