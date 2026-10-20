// Mirrors backend/app/schemas.py — keep in sync manually until an OpenAPI
// codegen step is added.

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Detection {
  class_name: string;
  confidence: number;
  bbox: BoundingBox;
  timestamp: number;
  camera_id: string;
}

export type PPEState = "W" | "WH" | "WV" | "WHV";

export interface PersonStatus {
  person_id: string | null;
  bbox: BoundingBox;
  confidence: number;
  ppe_state: PPEState;
  has_helmet: boolean;
  has_vest: boolean;
  gloves_present: boolean | null;
  helmet_confidence: number | null;
  vest_confidence: number | null;
}

export interface DetectionSnapshot {
  camera_id: string;
  timestamp: number;
  fps: number;
  inference_ms: number;
  person_count: number;
  detections: Detection[];
  persons: PersonStatus[];
  ppe_enabled: boolean;
  model_path: string;
  ppe_model_path: string | null;
  device: string;
}

export interface HealthStatus {
  status: string;
  model_loaded: boolean;
  ppe_model_loaded: boolean;
  video_source_connected: boolean;
  camera_id: string;
  device: string;
  uptime_seconds: number;
}

export type Severity = "low" | "medium" | "high";

export interface Alert {
  id: string;
  timestamp: string;
  camera_id: string;
  person_id: string | null;
  violation_type: string;
  severity: Severity;
  rule_id: string;
  rule_description: string;
  confidence: number;
  snapshot_url: string | null;
  explanation: string;
}

export interface AlertList {
  count: number;
  alerts: Alert[];
}

export type WsMessage =
  | { type: "detections"; data: DetectionSnapshot }
  | { type: "status"; data: { connected: boolean } };

export type ConnectionState = "connecting" | "open" | "closed" | "reconnecting";
