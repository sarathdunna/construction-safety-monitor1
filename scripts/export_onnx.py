#!/usr/bin/env python3
"""Export a YOLOv8 (.pt) model to ONNX format (Phase 4 acceleration step 1/2).

Usage:
    python scripts/export_onnx.py --model backend/models/ppe.pt --imgsz 640 --simplify

Requires `ultralytics` and, for --simplify, `onnxsim` (see
backend/requirements-gpu.txt). The resulting .onnx file is written next to
the source model unless --output is given.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Path to source .pt model")
    parser.add_argument("--output", default=None, help="Output .onnx path (default: alongside source model)")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim after export")
    parser.add_argument("--dynamic", action="store_true", help="Export with dynamic input shapes")
    parser.add_argument("--half", action="store_true", help="Export FP16 weights (requires a CUDA device)")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"error: model not found: {model_path}", file=sys.stderr)
        return 1

    try:
        from ultralytics import YOLO
    except ImportError:
        print("error: ultralytics is not installed. pip install -r backend/requirements.txt", file=sys.stderr)
        return 1

    model = YOLO(str(model_path))
    exported_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        simplify=args.simplify,
        dynamic=args.dynamic,
        half=args.half,
    )

    final_path = Path(exported_path)
    if args.output:
        dest = Path(args.output)
        dest.parent.mkdir(parents=True, exist_ok=True)
        final_path.replace(dest)
        final_path = dest

    print(f"ONNX model written to: {final_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
