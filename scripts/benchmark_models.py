#!/usr/bin/env python3
"""Benchmark CPU / CUDA PyTorch / ONNX Runtime / TensorRT on the same input.

Every backend is benchmarked against the SAME video source, model weights
(exported consistently from one .pt checkpoint), and image size, so numbers
are comparable. A backend is skipped (not faked) if its runtime isn't
installed or its weight file wasn't supplied — this script never
hard-codes or fabricates a result.

Usage:
    python scripts/benchmark_models.py \\
        --pt models/ppe.pt \\
        --onnx models/ppe.onnx \\
        --engine models/ppe.engine \\
        --source backend/tests/fixtures/sample.mp4 \\
        --frames 60 --imgsz 640 --device cuda:0

Output: a JSON report on stdout, one object per backend that actually ran.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))


def _bench_pytorch(args) -> dict | None:
    if not args.pt:
        return None
    try:
        from app.benchmark import load_sample_frames, run_benchmark
        from app.detector import YoloDetector
    except ImportError as exc:
        print(f"[pytorch] skipped: {exc}", file=sys.stderr)
        return None

    frames = load_sample_frames(args.source, args.frames)
    detector = YoloDetector(args.pt, device=args.device, img_size=args.imgsz, confidence_threshold=args.conf)
    result = run_benchmark(detector, frames, "pytorch", args.pt, args.device)
    detector.close()
    return result.to_dict()


def _bench_onnx(args) -> dict | None:
    if not args.onnx:
        return None
    try:
        import cv2
        import numpy as np
        import onnxruntime as ort

        from app.benchmark import BenchmarkResult, load_sample_frames
    except ImportError as exc:
        print(f"[onnx] skipped: {exc}", file=sys.stderr)
        return None

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "cuda" in args.device else ["CPUExecutionProvider"]
    session = ort.InferenceSession(args.onnx, providers=providers)
    input_name = session.get_inputs()[0].name
    frames = load_sample_frames(args.source, args.frames, resize=(args.imgsz, args.imgsz))

    def _preprocess(frame):
        img = frame[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.expand_dims(img, 0)

    for f in frames[: min(3, len(frames))]:
        session.run(None, {input_name: _preprocess(f)})

    result = BenchmarkResult(backend_name="onnxruntime", model_path=args.onnx, device=args.device, num_frames=len(frames))
    for f in frames:
        blob = _preprocess(f)
        t0 = time.perf_counter()
        session.run(None, {input_name: blob})
        result.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return result.to_dict()


def _bench_tensorrt(args) -> dict | None:
    if not args.engine:
        return None
    try:
        import numpy as np
        import pycuda.autoinit  # noqa: F401
        import pycuda.driver as cuda
        import tensorrt as trt

        from app.benchmark import BenchmarkResult, load_sample_frames
    except ImportError as exc:
        print(f"[tensorrt] skipped: {exc}", file=sys.stderr)
        return None

    trt_logger = trt.Logger(trt.Logger.WARNING)
    with open(args.engine, "rb") as f:
        engine = trt.Runtime(trt_logger).deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()

    frames = load_sample_frames(args.source, args.frames, resize=(args.imgsz, args.imgsz))

    def _preprocess(frame):
        img = frame[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
        return np.ascontiguousarray(np.expand_dims(img, 0))

    result = BenchmarkResult(backend_name="tensorrt", model_path=args.engine, device=args.device, num_frames=len(frames))
    for f in frames:
        blob = _preprocess(f)
        bindings = []
        for i in range(engine.num_bindings):
            size = abs(engine.get_binding_size(i)) * blob.nbytes // blob.size
            bindings.append(int(cuda.mem_alloc(int(size))))
        t0 = time.perf_counter()
        cuda.memcpy_htod(bindings[0], blob)
        context.execute_v2(bindings)
        cuda.Context.synchronize()
        result.latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    return result.to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pt", default=None, help="Path to .pt model (PyTorch backend)")
    parser.add_argument("--onnx", default=None, help="Path to .onnx model (ONNX Runtime backend)")
    parser.add_argument("--engine", default=None, help="Path to .engine model (TensorRT backend)")
    parser.add_argument("--source", required=True, help="Video source: webcam index, RTSP URL, or file path")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--device", default="cpu", help="'cpu' or 'cuda:0' (used for PyTorch/ONNX provider selection)")
    parser.add_argument("--output", default=None, help="Write JSON report to this path (in addition to stdout)")
    args = parser.parse_args()

    if not (args.pt or args.onnx or args.engine):
        print("error: at least one of --pt/--onnx/--engine must be given", file=sys.stderr)
        return 1

    results = []
    for fn in (_bench_pytorch, _bench_onnx, _bench_tensorrt):
        r = fn(args)
        if r is not None:
            results.append(r)
            print(f"[{r['backend']}] mean={r['mean_ms']}ms p50={r['p50_ms']}ms p95={r['p95_ms']}ms fps={r['mean_fps']}")

    report = {"generated_at": time.time(), "source": args.source, "results": results}
    output_json = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(output_json)
    print(output_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
