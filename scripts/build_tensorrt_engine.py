#!/usr/bin/env python3
"""Build a TensorRT engine from an ONNX model (Phase 4 acceleration step 2/2).

This must be run on a machine with a matching NVIDIA driver, CUDA, and
TensorRT installation (typically the target deployment host — TensorRT
engines are not portable across GPU architectures/TensorRT versions). See
docs/aws-deployment.md for the EC2 g4dn.xlarge + Deep Learning AMI setup
where this script is expected to run.

Usage:
    python scripts/build_tensorrt_engine.py --onnx models/ppe.onnx --engine models/ppe.engine --fp16
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True, help="Path to source .onnx model")
    parser.add_argument("--engine", required=True, help="Output .engine path")
    parser.add_argument("--fp16", action="store_true", help="Build with FP16 precision")
    parser.add_argument("--int8", action="store_true", help="Build with INT8 precision (requires a calibrator)")
    parser.add_argument("--workspace-mb", type=int, default=4096)
    parser.add_argument("--max-batch-size", type=int, default=1)
    args = parser.parse_args()

    onnx_path = Path(args.onnx)
    if not onnx_path.exists():
        print(f"error: ONNX model not found: {onnx_path}", file=sys.stderr)
        return 1

    try:
        import tensorrt as trt
    except ImportError:
        print(
            "error: tensorrt is not installed. This script must run on a host with the "
            "TensorRT SDK matching its CUDA driver — see docs/aws-deployment.md.",
            file=sys.stderr,
        )
        return 1

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser_trt = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser_trt.parse(f.read()):
            for i in range(parser_trt.num_errors):
                print(parser_trt.get_error(i), file=sys.stderr)
            return 1

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, args.workspace_mb * 1024 * 1024)
    if args.fp16:
        if not builder.platform_has_fast_fp16:
            print("warning: platform reports no fast FP16 support; continuing anyway", file=sys.stderr)
        config.set_flag(trt.BuilderFlag.FP16)
    if args.int8:
        print(
            "error: --int8 requires a calibration dataset/IInt8Calibrator implementation, "
            "which is project-specific. Extend this script with your calibrator before use.",
            file=sys.stderr,
        )
        return 1

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        print("error: engine build failed", file=sys.stderr)
        return 1

    engine_path = Path(args.engine)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(engine_bytes)
    print(f"TensorRT engine written to: {engine_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
