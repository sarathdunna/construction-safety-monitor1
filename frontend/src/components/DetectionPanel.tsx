import type { DetectionSnapshot } from "../types";

interface DetectionPanelProps {
  snapshot: DetectionSnapshot | null;
}

export function DetectionPanel({ snapshot }: DetectionPanelProps) {
  return (
    <div className="panel">
      <div className="panel-header">
        <h2>Detections</h2>
      </div>

      {!snapshot ? (
        <div className="empty-state">No detections yet — waiting for the first processed frame.</div>
      ) : (
        <>
          <div className="stat-row">
            <div className="stat">
              <span className="stat-value">{snapshot.fps.toFixed(1)}</span>
              <span className="stat-label">FPS</span>
            </div>
            <div className="stat">
              <span className="stat-value">{snapshot.person_count}</span>
              <span className="stat-label">Persons</span>
            </div>
            <div className="stat">
              <span className="stat-value">{snapshot.inference_ms.toFixed(0)}ms</span>
              <span className="stat-label">Inference</span>
            </div>
          </div>

          {!snapshot.ppe_enabled && (
            <div className="banner banner-info">
              PPE detection is inactive — running <code>{snapshot.model_path}</code> (person detection only, COCO
              classes). Configure <code>PPE_MODEL_PATH</code> to enable helmet/vest compliance checks.
            </div>
          )}

          <table className="detection-table">
            <thead>
              <tr>
                <th>Class</th>
                <th>Confidence</th>
                <th>Box (x1, y1, x2, y2)</th>
              </tr>
            </thead>
            <tbody>
              {snapshot.detections.length === 0 ? (
                <tr>
                  <td colSpan={3} className="empty-cell">
                    No objects detected in the current frame.
                  </td>
                </tr>
              ) : (
                snapshot.detections.map((d, i) => (
                  <tr key={`${d.class_name}-${i}`}>
                    <td>{d.class_name}</td>
                    <td>{(d.confidence * 100).toFixed(1)}%</td>
                    <td className="mono">
                      {d.bbox.x1}, {d.bbox.y1}, {d.bbox.x2}, {d.bbox.y2}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </>
      )}
    </div>
  );
}
