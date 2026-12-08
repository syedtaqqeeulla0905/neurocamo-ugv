"""
NeuroCamo Web — Inference core
==============================
Wraps the existing NeuroCamo SNN pipeline (Poisson encoder -> spiking CNN
backbone -> ASAB -> detection head) for use from a web request handler.

The detection logic is a direct port of neurocamo/utils/test_gui.py so the web
verdicts match the desktop Tkinter tool exactly. The one addition is the spike
spectrogram: the backbone is called explicitly so we can keep the layer-3 spike
train (T, B, 128, 16, 16) and reduce it to a channel x timestep firing-rate
matrix — the SNN analogue of an audio spectrogram.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

# Maximize multi-core utilization on ARM / Jetson CPU (use all available cores)
try:
    _n_threads = max(1, os.cpu_count() or 4)
    torch.set_num_threads(_n_threads)
except Exception:
    pass

# ── Locate the NeuroCamo project so its modules import unchanged ─────────────
NEUROCAMO_ROOT = os.environ.get(
    "NEUROCAMO_ROOT",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "neurocamo"),
)
if NEUROCAMO_ROOT not in sys.path:
    sys.path.insert(0, NEUROCAMO_ROOT)

from utils.poisson_encoder import PoissonEncoder          # noqa: E402
from models.attention_bridge import (                      # noqa: E402
    NeuroCamoFullModel,
    NeuroCamoDenseModel,
)
from onnx_engine import try_init_onnx_runner               # noqa: E402

ckpt_v4 = os.path.join(NEUROCAMO_ROOT, "checkpoints", "best_model_v4.pth")
ckpt_v3 = os.path.join(NEUROCAMO_ROOT, "checkpoints", "best_model_v3.pth")
ckpt_v2 = os.path.join(NEUROCAMO_ROOT, "checkpoints", "best_model_v2.pth")
ONNX_EDGE_PATH = os.path.join(NEUROCAMO_ROOT, "neurocamo_edge.onnx")


def _default_checkpoint() -> str:
    for p in (ckpt_v4, ckpt_v3, ckpt_v2):
        if os.path.exists(p):
            return p
    return ckpt_v2


CHECKPOINT_PATH = os.environ.get("NEUROCAMO_CHECKPOINT", _default_checkpoint())

TIMESTEPS = 16
LIVE_TIMESTEPS = max(4, min(16, int(os.environ.get("NEUROCAMO_LIVE_TIMESTEPS", "16"))))
INPUT_SIZE = 128

# ── Texture heuristics (unchanged from test_gui.py) ──────────────────────────
TEXTURE_LOW_CUTOFF = 150.0
TEXTURE_HIGH_CUTOFF = 400.0


def texture_score(bgr_img: np.ndarray) -> float:
    """Laplacian variance = how complex/organic the image texture is."""
    h, w = bgr_img.shape[:2]
    if max(h, w) > 64:
        small = cv2.resize(bgr_img, (64, 64), interpolation=cv2.INTER_NEAREST)
    else:
        small = bgr_img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def background_is_plain(bgr_img: np.ndarray, corner_size: int = 50, threshold: float = 15.0) -> bool:
    """True when the TOP corners are uniform — i.e. a product photo on a plain
    backdrop. Bottom corners are ignored because they often carry watermarks."""
    h, w = bgr_img.shape[:2]
    cs = min(corner_size, h, w // 2)
    corners = [bgr_img[0:cs, 0:cs], bgr_img[0:cs, w - cs:w]]
    return float(np.mean([c.std() for c in corners])) < threshold


def has_open_sky(
    bgr_img: np.ndarray,
    top_fraction: float = 0.20,
    brightness_thresh: float = 160.0,
    texture_thresh: float = 150.0,
) -> bool:
    """True when the top strip is bright and smooth (open sky). Camouflaged
    subjects are ground-level, so visible sky argues against a camo scene."""
    h = bgr_img.shape[0]
    top = bgr_img[0:max(1, int(h * top_fraction)), :]
    gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    tex = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return brightness > brightness_thresh and tex < texture_thresh


# ── Model bundle ─────────────────────────────────────────────────────────────
@dataclass
class ModelInfo:
    device: str
    accelerator: str
    epoch: int
    val_loss: float
    checkpoint_loaded: bool
    checkpoint_path: str
    params: int
    timesteps: int
    # "dense-mask" (v4, mask-supervised heatmap) or "global-mlp" (v2/v3)
    head: str = "global-mlp"
    version: str = ""
    val_iou: float = 0.0
    # parameters present in the model but absent from the checkpoint, so they
    # kept their initialisation values instead of trained weights
    defaulted_keys: list = None
    unexpected_keys: list = None


class ModelBundle:
    """Loads the encoder + SNN once at process start and holds them for reuse.

    Two head families exist on disk. v2/v3 checkpoints belong to
    NeuroCamoFullModel, which regresses one box from globally-pooled features.
    v4 belongs to NeuroCamoDenseModel, whose 16x16 heatmap is trained as a
    downsampled object mask and whose box is read off that mask's extent. The
    checkpoint says which it is, so the right class is built before loading
    rather than after a failed load_state_dict.
    """

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.encoder = PoissonEncoder(timesteps=TIMESTEPS, gain=1.0).to(self.device)
        # Keep full trained timestep count (default 16) in live mode so RealSense/webcam
        # detections match static-image sensitivity instead of starving neurons at T=2.
        self.encoder_live = PoissonEncoder(timesteps=LIVE_TIMESTEPS, gain=1.0).to(self.device)
        self.onnx_runner = try_init_onnx_runner(ONNX_EDGE_PATH)
        self.engine_name = (
            self.onnx_runner.engine_label
            if self.onnx_runner is not None
            else f"PyTorch ({self.device.type.upper()})"
        )

        ckpt = None
        if os.path.exists(CHECKPOINT_PATH):
            ckpt = torch.load(CHECKPOINT_PATH, map_location=self.device, weights_only=False)

        head = str((ckpt or {}).get("head", ""))
        self.mask_mode = bool((ckpt or {}).get("mask_mode", False))
        self.dense = head == "NeuroCamoDenseHead"

        if self.dense:
            self.model = NeuroCamoDenseModel(
                beta=0.9, grid=int((ckpt or {}).get("grid", 16)),
                mask_mode=self.mask_mode,
            ).to(self.device)
        else:
            self.model = NeuroCamoFullModel(beta=0.9).to(self.device)

        epoch, val_loss, loaded = 0, 0.0, False
        defaulted: list[str] = []
        unexpected: list[str] = []
        if ckpt is not None:
            state = ckpt["model_state_dict"]
            try:
                self.model.load_state_dict(state)
            except RuntimeError:
                # The NeuroCamo model source can gain parameters after a
                # checkpoint was trained (e.g. the learned spatial-softmax
                # temperature). Fall back to a tolerant load so the site keeps
                # serving, and report exactly which tensors kept their
                # freshly-initialised defaults instead of trained values.
                result = self.model.load_state_dict(state, strict=False)
                defaulted = list(result.missing_keys)
                unexpected = list(result.unexpected_keys)
                print(f"[WARN] Checkpoint does not match the current model definition.")
                if defaulted:
                    print(f"       Using init defaults for: {', '.join(defaulted)}")
                if unexpected:
                    print(f"       Ignoring extra tensors: {', '.join(unexpected)}")
            epoch = int(ckpt.get("epoch", 1))
            val_loss = float(ckpt.get("val_loss", 0.0))
            loaded = True
            print(f"[OK] Loaded checkpoint - epoch {epoch}, val_loss {val_loss:.4f}"
                  f"{'  [dense-mask head]' if self.dense else ''}")
        else:
            print(f"[WARN] No checkpoint at {CHECKPOINT_PATH} - random weights.")

        self.model.eval()

        self.info = ModelInfo(
            device=self.device.type,
            accelerator=(
                torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
            ),
            epoch=epoch,
            val_loss=val_loss,
            checkpoint_loaded=loaded,
            checkpoint_path=CHECKPOINT_PATH,
            params=sum(p.numel() for p in self.model.parameters()),
            timesteps=TIMESTEPS,
            head="dense-mask" if self.dense else "global-mlp",
            version=str((ckpt or {}).get("version", "")),
            val_iou=float((ckpt or {}).get("val_iou", 0.0)),
            defaulted_keys=defaulted,
            unexpected_keys=unexpected,
        )


# ── Spike spectrogram ────────────────────────────────────────────────────────
def spike_spectrogram(spikes_l3: torch.Tensor) -> dict:
    """Reduce the layer-3 spike train to a channel x timestep firing-rate map.

    spikes_l3 is (T, B, C, H, W) binary. Averaging over the 16x16 spatial grid
    gives each of the 128 semantic channels a firing rate per timestep — one
    column per timestep, one row per channel. That is the direct analogue of an
    audio spectrogram's frequency-bin x frame matrix, so the same banded
    colormap and hover probe from the Echolyx spectrogram apply unchanged.
    """
    # (T, C) after collapsing batch and space
    rates = spikes_l3[:, 0].mean(dim=(2, 3))          # (T, C)
    mat = rates.transpose(0, 1).cpu().numpy()          # (C, T) rows = channels

    n_channels, n_steps = mat.shape
    peak = float(mat.max())
    scale = peak if peak > 1e-8 else 1.0

    quantized = np.clip(np.rint(mat / scale * 255.0), 0, 255).astype(np.uint8)

    # population firing rate per timestep — the "loudness envelope" of the train
    per_step = spikes_l3[:, 0].mean(dim=(1, 2, 3)).cpu().numpy()

    return {
        "n_channels": n_channels,
        "n_steps": n_steps,
        "peak_rate": peak,
        "mean_rate": float(mat.mean()),
        # row-major: row 0 = channel 0, each row has n_steps entries
        "data": quantized.flatten().tolist(),
        "per_step_rate": [round(float(v), 6) for v in per_step],
        "active_channels": int((mat.mean(axis=1) > 0.01).sum()),
    }


# ── Verdict palette, matched to the Echolyx design language ──────────────────
VERDICT_STYLE = {
    "DETECTED":          {"rgb": (0, 229, 160),  "band": "normal"},
    "POSSIBLE TARGET":   {"rgb": (245, 163, 0),  "band": "stress"},
    "NO CAMO DETECTED":  {"rgb": (255, 68, 85),  "band": "fault"},
}


def compute_depth_salience(depth_m: np.ndarray | None, bbox_norm: tuple[float, float, float, float]) -> dict | None:
    """RGB-D Camouflage Breaking (Intel RealSense D435i):
    Visual camouflage matches 2D color/texture, but cannot hide 3D geometry.
    Measures foreground depth relief inside the SNN box vs. surrounding background
    and depth-edge gradient energy to confirm a physical 3D target.
    """
    if depth_m is None or depth_m.size == 0:
        return None
    h, w = depth_m.shape[:2]
    xc, yc, bw, bh = bbox_norm
    x1 = max(0, int((xc - bw / 2.0) * w))
    x2 = min(w - 1, int((xc + bw / 2.0) * w))
    y1 = max(0, int((yc - bh / 2.0) * h))
    y2 = min(h - 1, int((yc + bh / 2.0) * h))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return None

    valid = (depth_m > 0.15) & (depth_m < 12.0)
    roi_valid = valid[y1:y2, x1:x2]
    if int(roi_valid.sum()) < 25:
        return None

    roi_med = float(np.median(depth_m[y1:y2, x1:x2][roi_valid]))

    # Surrounding ring (background reference)
    pad_x = max(8, int((x2 - x1) * 0.4))
    pad_y = max(8, int((y2 - y1) * 0.4))
    bx1, bx2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
    by1, by2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
    ring_mask = valid[by1:by2, bx1:bx2].copy()
    ring_mask[(y1 - by1):(y2 - by1), (x1 - bx1):(x2 - bx1)] = False
    if int(ring_mask.sum()) >= 25:
        bg_med = float(np.median(depth_m[by1:by2, bx1:bx2][ring_mask]))
        relief_m = max(0.0, bg_med - roi_med)
    else:
        bg_med = roi_med
        relief_m = 0.0

    # Depth discontinuity gradient (breaks flat-texture camouflage)
    gx = cv2.Sobel(np.where(valid, depth_m, 0.0).astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(np.where(valid, depth_m, 0.0).astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edge_score = float(np.mean(grad[y1:y2, x1:x2]))

    # Boost up to +0.16 when a real 3D object stands out from background (>= 0.15 m relief)
    boost = min(0.16, max(0.0, (relief_m - 0.10) * 0.25) + min(0.06, edge_score * 0.12))
    return {
        "available": True,
        "target_range_m": round(roi_med, 2),
        "bg_range_m": round(bg_med, 2),
        "depth_relief_m": round(relief_m, 2),
        "depth_edge_score": round(edge_score, 3),
        "fusion_boost": round(boost, 4),
    }


# ── Shared Confidence Tier Table (Display Only) ──────────────────────────────
CONFIDENCE_TIERS = (
    (0.85, "Target detected"),
    (0.70, "Probable target"),
    (0.40, "Possible target"),
)


def _tier_label(conf: float) -> str:
    pct_norm = float(conf)
    if pct_norm > 0.85:
        return CONFIDENCE_TIERS[0][1]
    if pct_norm >= 0.70:
        return CONFIDENCE_TIERS[1][1]
    if pct_norm >= 0.40:
        return CONFIDENCE_TIERS[2][1]
    return "No target"


def roi_texture_score(bgr: np.ndarray, bbox_norm: tuple[float, float, float, float]) -> float:
    """Resolution-invariant organic micro-texture score inside the SNN's predicted target box.
    Smooth skin/hands, indoor walls, and ordinary clothing score lower (~60–1390),
    whereas genuine natural/military camouflage (including on a phone screen) exhibits
    dense multi-scale micro-texture (>= 1600).
    """
    h, w = bgr.shape[:2]
    xc, yc, bw, bh = bbox_norm
    x1 = max(0, int((xc - bw / 2.0) * w))
    x2 = min(w, int((xc + bw / 2.0) * w))
    y1 = max(0, int((yc - bh / 2.0) * h))
    y2 = min(h, int((yc + bh / 2.0) * h))
    roi = bgr[y1:y2, x1:x2] if (y2 > y1 + 4 and x2 > x1 + 4) else bgr
    roi_small = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(roi_small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def run_inference(
    bundle: ModelBundle,
    bgr: np.ndarray,
    is_live: bool = False,
    depth_m: np.ndarray | None = None,
) -> dict:
    """Run the NeuroCamo SNN on one decoded BGR image.

    Returns a JSON-serialisable dict plus an 'annotated_rgb' numpy array that
    the caller encodes to PNG.
    """
    t0 = time.perf_counter()

    orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h_orig, w_orig = bgr.shape[:2]

    # Step 1 — texture complexity of the full-resolution image
    tex = texture_score(bgr)

    # Step 2 — Poisson encode and run the spiking pipeline on raw RGB (matching
    # the exact RGB distribution the SNN checkpoint was trained on; CLAHE on live
    # frames distorted smooth skin/hands/clothing into false camo micro-texture).
    snn_rgb = orig_rgb
    resized = cv2.resize(snn_rgb, (INPUT_SIZE, INPUT_SIZE)).astype(np.float32) / 255.0
    tensor = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0).to(bundle.device)

    with torch.inference_mode():
        encoder = bundle.encoder_live if is_live and hasattr(bundle, "encoder_live") else bundle.encoder
        spikes = encoder(tensor)
        spikes_l3, mem_l3, sparsity = bundle.model.backbone(spikes)
        fused = bundle.model.asab(spikes_l3, mem_l3)
        if bundle.dense:
            hm, off, wh = bundle.model.head(fused)
            if bundle.mask_mode:
                bbox_pred, conf_pred = bundle.model.decode_mask(hm)
            else:
                bbox_pred, conf_pred = bundle.model.decode(hm, off, wh)
            heat = torch.sigmoid(hm)[0, 0].cpu().numpy()
        else:
            bbox_pred, conf_pred, _ = bundle.model.head(fused)
            heat = None

    xc, yc, bw, bh = [float(v) for v in bbox_pred[0].cpu().numpy()]
    spec = None if is_live else spike_spectrogram(spikes_l3)

    snn_conf = float(conf_pred[0].item())
    roi_tex = roi_texture_score(bgr, (xc, yc, bw, bh))

    # Optional RGB-D Camouflage Breaking (RealSense D435i aligned depth):
    # Only reinforce targets that the visual SNN + organic ROI micro-texture already
    # classify as genuine camouflage, so waving a hand or close-up person in front of
    # the depth sensor never boosts a non-camo object into a false detection.
    depth_fusion = compute_depth_salience(depth_m, (xc, yc, bw, bh))
    if (
        depth_fusion is not None
        and snn_conf >= 0.40
        and roi_tex >= 1450.0
        and float(depth_fusion.get("target_range_m", 1.0)) >= 0.35
    ):
        snn_conf = min(0.99, snn_conf + float(depth_fusion["fusion_boost"]))

    # Step 3 — camouflage scene gate.
    if bundle.dense and not is_live:
        plain_bg = False
        sky = False
        tex_weight = 1.0
        gate_reason = "Dense mask head - objectness read from the heatmap, no scene gate"
    elif bundle.dense and is_live:
        plain_bg = background_is_plain(bgr)
        sky = False
        if plain_bg or tex < 300.0:
            tex_weight, gate_reason = 0.0, "Flat/plain indoor surface - suppressed in live camera"
        elif roi_tex < 1450.0:
            tex_weight, gate_reason = 0.0, "Non-camouflage smooth/indoor object (hand/clothing/room) - suppressed"
        else:
            tex_weight, gate_reason = 1.0, "Live camera camouflage micro-texture gate passed"
    else:
        plain_bg = background_is_plain(bgr)
        sky = has_open_sky(bgr)
        if plain_bg:
            tex_weight, gate_reason = 0.0, "Plain backdrop - product-style photo, not a camo scene"
        elif sky:
            tex_weight, gate_reason = 0.0, "Open sky in frame - subject is not ground-concealed"
        elif tex < 300.0:
            tex_weight, gate_reason = 0.0, "Texture too flat - no organic concealment structure"
        else:
            tex_weight, gate_reason = 1.0, "Ground-level complex scene - camouflage candidate"

    conf = snn_conf * tex_weight

    # Step 4 — box straight from the head, no reshaping. The head's centre is
    # near-constant at (0.50, 0.50) on every image (predicted std 0.005 against
    # a ground-truth std of 0.06), so the box below is honest but not useful
    # until the head is retrained. Nothing here invents a size or a position.
    x1 = int(max(0, (xc - bw / 2.0) * w_orig))
    x2 = int(min(w_orig - 1, (xc + bw / 2.0) * w_orig))
    y1 = int(max(0, (yc - bh / 2.0) * h_orig))
    y2 = int(min(h_orig - 1, (yc + bh / 2.0) * h_orig))

    box_thresh = 0.40 if is_live else 0.25
    if conf >= 0.6:
        verdict = "DETECTED"
    elif conf >= box_thresh:
        verdict = "POSSIBLE TARGET"
    else:
        verdict = "NO CAMO DETECTED"

    color = VERDICT_STYLE[verdict]["rgb"]

    # Annotate a clean copy at original resolution (NO HEATMAP OVERLAY)
    result = orig_rgb.copy()
    thickness = max(2, round(min(h_orig, w_orig) / 320))
    font_scale = max(0.5, min(h_orig, w_orig) / 900)

    if conf >= box_thresh:
        # Draw bounding box & target badge using shared display tier wording
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
        label = f"NEUROCAMO {conf * 100:.1f}%  {_tier_label(conf)}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        pad = max(4, thickness * 2)
        ty2 = max(th + pad * 2, y1)
        cv2.rectangle(result, (x1, max(0, ty2 - th - pad * 2)), (x1 + tw + pad * 2, ty2), color, -1)
        cv2.putText(result, label, (x1 + pad, ty2 - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (6, 6, 8), thickness)
    # If conf < 0.25: No camo detected — keep image clean without overlay

    latency_ms = (time.perf_counter() - t0) * 1000.0

    # The 16x16 objectness map, quantised to bytes for the browser. Unlike the
    # v2 head's single pooled number this is a genuine spatial saliency map: it
    # is the exact tensor the box was decoded from, so the overlay cannot
    # disagree with the box.
    heatmap = None
    if heat is not None:
        heatmap = {
            "grid": int(heat.shape[0]),
            "peak": round(float(heat.max()), 6),
            "mean": round(float(heat.mean()), 6),
            "data": np.clip(np.rint(heat * 255.0), 0, 255).astype(np.uint8).flatten().tolist(),
        }

    return {
        "annotated_rgb": result,
        "verdict": verdict,
        "band": VERDICT_STYLE[verdict]["band"],
        "confidence": round(conf, 6),
        "snn_confidence": round(snn_conf, 6),
        "head": bundle.info.head,
        "heatmap": heatmap,
        "texture_weight": tex_weight,
        "gate_reason": gate_reason,
        "texture_score": round(tex, 2),
        "sparsity": round(float(sparsity), 6),
        "plain_background": True if plain_bg else False,
        "open_sky": True if sky else False,
        "bbox_drawn": True if conf >= box_thresh else False,
        "bbox_px": [int(x1), int(y1), int(x2), int(y2)],
        "bbox_norm": [float(xc), float(yc), float(bw), float(bh)],
        "image_size": [int(w_orig), int(h_orig)],
        "latency_ms": round(latency_ms, 1),
        "engine": getattr(bundle, "engine_name", "PyTorch"),
        "depth_fusion": depth_fusion,
        "spectrogram": spec,
        "thresholds": {
            "detected": 0.6,
            "possible": 0.25,
            "texture_low": TEXTURE_LOW_CUTOFF,
            "texture_high": TEXTURE_HIGH_CUTOFF,
            "texture_gate": 300.0,
        },
    }
