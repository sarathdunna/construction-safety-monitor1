import type { DetectionSnapshot, PPEState } from "../types";

interface ExplainabilityPanelProps {
  snapshot: DetectionSnapshot | null;
}

const STATE_LABEL: Record<PPEState, string> = {
  W: "No confirmed PPE",
  WH: "Helmet only",
  WV: "Vest only",
  WHV: "Helmet + Vest",
};

const STATE_CLASS: Record<PPEState, string> = {
  W: "ppe-state-violation",
  WH: "ppe-state-partial",
  WV: "ppe-state-partial",
  WHV: "ppe-state-compliant",
};

export function ExplainabilityPanel({ snapshot }: ExplainabilityPanelProps) {
  return (
    <div className="panel">
      <div className="panel-header">
        <h2>Explainability</h2>
      </div>

      {!snapshot || !snapshot.ppe_enabled ? (
        <div className="empty-state">
          Per-person PPE reasoning (associated helmet/vest detections, confidence, and violated rule) will appear
          here once a PPE model is configured via <code>PPE_MODEL_PATH</code>.
        </div>
      ) : snapshot.persons.length === 0 ? (
        <div className="empty-state">No persons currently in frame.</div>
      ) : (
        <ul className="explain-list">
          {snapshot.persons.map((p, i) => (
            <li key={i} className={`explain-item ${STATE_CLASS[p.ppe_state]}`}>
              <div className="explain-header">
                <span>Person {i + 1}</span>
                <span className="ppe-state-badge">{STATE_LABEL[p.ppe_state]}</span>
              </div>
              <div className="explain-row">
                <span>Person confidence</span>
                <span>{(p.confidence * 100).toFixed(1)}%</span>
              </div>
              <div className="explain-row">
                <span>Helmet</span>
                <span>
                  {p.has_helmet
                    ? `associated (${((p.helmet_confidence ?? 0) * 100).toFixed(0)}%)`
                    : "not detected above threshold"}
                </span>
              </div>
              <div className="explain-row">
                <span>Vest</span>
                <span>
                  {p.has_vest
                    ? `associated (${((p.vest_confidence ?? 0) * 100).toFixed(0)}%)`
                    : "not detected above threshold"}
                </span>
              </div>
              {p.gloves_present !== null && (
                <div className="explain-row">
                  <span>Gloves</span>
                  <span>{p.gloves_present ? "associated" : "not detected"}</span>
                </div>
              )}
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
