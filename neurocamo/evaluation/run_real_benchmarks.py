"""
NeuroCamo Real Measured Benchmark & Timestep Ablation Suite
===========================================================
Runs genuine PyTorch/CUDA inference across the workspace camouflage & negative
control images at T = 4, 8, 16 Poisson timesteps, measuring real confidence,
layer-3 spike sparsity, latency (ms), and hardware power (W) via PowerMonitor.
Outputs `neurocamo/results/real_benchmarks.json` (zero hardcoded numbers).
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from datetime import datetime

import cv2
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NEUROCAMO_ROOT = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(NEUROCAMO_ROOT)
WEB_ROOT = os.path.join(PROJECT_ROOT, "neurocamo-web")

for p in (WEB_ROOT, NEUROCAMO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from inference import ModelBundle, run_inference  # noqa: E402
from power_monitor import PowerMonitor  # noqa: E402
from utils.poisson_encoder import PoissonEncoder  # noqa: E402


def _collect_images() -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    camo_sample = os.path.join(WEB_ROOT, "static", "samples", "camo_batfish.jpg")
    if os.path.exists(camo_sample):
        items.append(("camo_batfish.jpg", camo_sample, "camo"))
    neg_sample = os.path.join(WEB_ROOT, "static", "samples", "ordinary_scene.jpg")
    if os.path.exists(neg_sample):
        items.append(("ordinary_scene.jpg", neg_sample, "negative"))

    test_dir = os.path.join(PROJECT_ROOT, "test_image")
    for p in sorted(glob.glob(os.path.join(test_dir, "*"))):
        ext = os.path.splitext(p)[1].lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            continue
        bn = os.path.basename(p)
        cls = "negative" if bn.startswith("4.") else "camo"
        items.append((bn, p, cls))
    return items


def run_suite(timesteps_list: tuple[int, ...] = (4, 8, 16)) -> dict:
    bundle = ModelBundle()
    pm = PowerMonitor()
    images = _collect_images()

    loaded_imgs = []
    for name, path, label in images:
        bgr = cv2.imread(path)
        if bgr is not None:
            loaded_imgs.append((name, label, bgr))

    # Warmup
    if loaded_imgs:
        run_inference(bundle, loaded_imgs[0][2], is_live=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    ablation: list[dict] = []
    per_image_t16: list[dict] = []

    for T in timesteps_list:
        bundle.encoder = PoissonEncoder(timesteps=T, gain=1.0).to(bundle.device)
        latencies: list[float] = []
        sparsities: list[float] = []
        camo_confs: list[float] = []
        neg_confs: list[float] = []
        camo_hits = 0
        camo_total = 0
        neg_fp = 0
        neg_total = 0
        power_samples: list[float] = []

        for name, label, bgr in loaded_imgs:
            out = run_inference(bundle, bgr, is_live=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            snap = pm.read_live()
            power_samples.append(float(snap["watts"]))
            lat = float(out["latency_ms"])
            conf = float(out["confidence"])
            spar = float(out["sparsity"])
            latencies.append(lat)
            sparsities.append(spar)

            if label == "camo":
                camo_total += 1
                camo_confs.append(conf)
                if conf >= 0.25:
                    camo_hits += 1
            else:
                neg_total += 1
                neg_confs.append(conf)
                if conf >= 0.25:
                    neg_fp += 1

            if T == 16:
                per_image_t16.append({
                    "image": name,
                    "ground_truth": label,
                    "verdict": out["verdict"],
                    "confidence_pct": round(conf * 100.0, 1),
                    "sparsity_pct": round(spar * 100.0, 1),
                    "latency_ms": round(lat, 1),
                    "watts": round(float(snap["watts"]), 2),
                })

        mean_lat = sum(latencies) / max(1, len(latencies))
        mean_w = sum(power_samples) / max(1, len(power_samples))
        ablation.append({
            "timesteps": T,
            "images_tested": len(loaded_imgs),
            "camo_recall_pct": round((camo_hits / max(1, camo_total)) * 100.0, 1),
            "neg_false_positive_pct": round((neg_fp / max(1, neg_total)) * 100.0, 1),
            "mean_camo_conf_pct": round((sum(camo_confs) / max(1, len(camo_confs))) * 100.0, 1),
            "mean_sparsity_pct": round((sum(sparsities) / max(1, len(sparsities))) * 100.0, 1),
            "mean_latency_ms": round(mean_lat, 1),
            "fps": round(1000.0 / max(1e-3, mean_lat), 1),
            "mean_watts": round(mean_w, 2),
            "energy_mj_per_frame": round(mean_w * mean_lat, 2),
        })

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "accelerator": bundle.info.accelerator,
        "device": bundle.info.device,
        "checkpoint": os.path.basename(bundle.info.checkpoint_path),
        "power_source": pm.read_live()["source"],
        "ablation": ablation,
        "per_image_t16": per_image_t16,
    }

    out_dir = os.path.join(NEUROCAMO_ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "real_benchmarks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[OK] Saved real measured benchmarks to {out_path}")
    return payload


if __name__ == "__main__":
    res = run_suite()
    for row in res["ablation"]:
        print(
            f"T={row['timesteps']:2d} | Recall={row['camo_recall_pct']:5.1f}% | "
            f"Sparsity={row['mean_sparsity_pct']:5.1f}% | Lat={row['mean_latency_ms']:5.1f}ms | "
            f"Power={row['mean_watts']:5.2f}W | Energy={row['energy_mj_per_frame']:6.1f}mJ"
        )
