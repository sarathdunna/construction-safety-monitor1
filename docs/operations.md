# Operations Guide

## Decision-support disclaimer

This system provides automated PPE compliance *signals*, not certified
safety enforcement. It requires site-specific model validation (see
`docs/model-training.md`) and must never be the sole safety control on a
site. Treat every alert as a prompt for human verification, not an
automatic finding.

## Health checks

`GET /health` returns:

```json
{
  "status": "healthy",
  "model_loaded": true,
  "ppe_model_loaded": false,
  "video_source_connected": true,
  "camera_id": "cam-01",
  "device": "cpu",
  "uptime_seconds": 812.4
}
```

- `video_source_connected: false` for more than a few reconnect cycles
  (`RECONNECT_DELAY_SECS` doubling up to `MAX_RECONNECT_DELAY_SECS`) means
  the camera/RTSP source is down or unreachable — check network path and
  camera power before assuming a software fault.
- `ppe_model_loaded: false` is expected and correct in Phase 1 (no
  `PPE_MODEL_PATH` configured) — this is not an error state.
- The Docker healthcheck (`backend/Dockerfile`) and Compose healthcheck
  poll this endpoint every 30s.

## Logs

Structured JSON logs are emitted to stdout (`app/main.py` configures a JSON
log format). Key events: `source_connected`, `source_connect_failed`,
`frame_read_failed`, `inference_failed`, and (once PPE is enabled)
`ppe_violation`. AWS credentials, access tokens, and full signed URLs are
never logged — only the resulting S3 key/path is recorded.

```bash
docker compose -f deploy/docker-compose.yml logs -f backend
```

## Metrics and alerting on the system itself

Beyond application-level PPE alerts, watch these Prometheus series
(`GET /metrics`, scraped per `deploy/prometheus/prometheus.yml`) for
operational health:

| Metric | What it tells you |
|---|---|
| `frame_processing_failures_total{reason}` | Sustained growth means the camera/RTSP link or the model itself is failing — page on-call |
| `processing_fps` | A sustained drop below your `TARGET_FPS` may indicate CPU/GPU contention |
| `inference_latency_ms` (histogram) | p95 growth over time suggests a resource or thermal issue on GPU hosts |

Suggested Grafana alert rule: `rate(frame_processing_failures_total[5m]) > 0`
sustained for 5 minutes.

## Scaling

- One `VideoProcessor` = one camera = one model instance = (on GPU) roughly
  one GPU's worth of headroom for a couple of concurrent nano/small models.
  For multiple cameras, run one backend container per camera (distinct
  `CAMERA_ID`/`VIDEO_SOURCE`) rather than adding capture loops to a single
  process — this keeps the "one GPU inference process per GPU" design from
  Phase 5 intact rather than introducing ad-hoc batching.
- Gunicorn is configured with a single Uvicorn worker
  (`backend/Dockerfile`) because the video/inference state lives in
  in-process shared memory (`VideoProcessor`); adding workers without a
  redesign would create N independent camera connections and N model
  copies, not more throughput.

## Backup and recovery

- **Alert database** (`SQLiteAlertRepository`, `DB_PATH`, Phase 2): back up
  the SQLite file on a schedule if alert history matters beyond S3
  snapshots; it is not replicated by this stack.
- **Grafana dashboards/config**: provisioned from
  `deploy/grafana/provisioning/` (version-controlled) — the running
  `grafana_data` volume only holds ad-hoc changes made in the UI, which are
  not backed up by default.
- **Models**: keep trained `.pt`/`.onnx`/`.engine` files outside the
  container image (mounted via `../models` in `deploy/docker-compose.yml`)
  and in your own artifact storage — engines in particular are
  hardware/version-specific and must be rebuilt, not just restored, if the
  GPU or TensorRT version changes.

## Incident response for a PPE violation alert

1. Pull the snapshot at `alert.snapshot_url` (S3 or local path) and the
   `explanation` field for the confidence/reasoning behind the alert.
2. Cross-check against the live feed or site presence — false positives are
   possible (occlusion, model error, lighting).
3. If confirmed, follow your organization's existing safety incident
   process; this system only surfaces the signal, it does not manage the
   response.
4. If you suspect a systematic false-positive/negative pattern, capture the
   footage and revisit the validation steps in `docs/model-training.md`
   rather than adjusting thresholds blindly in production.
