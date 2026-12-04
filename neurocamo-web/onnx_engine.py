"""
NeuroCamo Edge Acceleration Engine (TensorRT / ONNX Runtime / PyTorch)
=====================================================================
Uses `neurocamo/neurocamo_edge.onnx` with TensorRT or CUDA ExecutionProvider
when `onnxruntime` is available (ideal for Jetson Xavier NX live camera FPS),
and falls back transparently to PyTorch CUDA/CPU `ModelBundle`.
"""

from __future__ import annotations

import os
import numpy as np

try:
    import onnxruntime as ort  # type: ignore
except ImportError:
    ort = None


class ONNXSNNRunner:
    def __init__(self, onnx_path: str) -> None:
        if ort is None:
            raise RuntimeError("onnxruntime is not installed")
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        available = ort.get_available_providers()
        preferred = [
            p
            for p in (
                "TensorrtExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            )
            if p in available
        ]
        if not preferred:
            preferred = available

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, sess_options=opts, providers=preferred)
        self.active_provider = self.session.get_providers()[0]
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

    @property
    def engine_label(self) -> str:
        if "Tensorrt" in self.active_provider:
            return "TensorRT (ONNX)"
        if "CUDA" in self.active_provider:
            return "ONNX CUDA"
        return "ONNX CPU"

    def run_spikes(self, spikes_np: np.ndarray) -> dict[str, np.ndarray]:
        outs = self.session.run(None, {self.input_name: spikes_np.astype(np.float32, copy=False)})
        names = [o.name for o in self.session.get_outputs()]
        return dict(zip(names, outs))


def try_init_onnx_runner(onnx_path: str) -> ONNXSNNRunner | None:
    mode = os.environ.get("NEUROCAMO_ENGINE", "auto").strip().lower()
    if mode == "pytorch":
        return None
    try:
        runner = ONNXSNNRunner(onnx_path)
        print(f"  [ACCEL] Edge Engine Ready: {runner.engine_label} ({os.path.basename(onnx_path)})")
        return runner
    except Exception as e:
        if mode == "onnx":
            print(f"  [WARN] Forced ONNX engine failed ({e}); falling back to PyTorch.")
        return None
