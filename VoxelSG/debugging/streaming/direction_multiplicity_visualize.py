import argparse
import os

import numpy as np
import matplotlib.pyplot as plt


def parse_direction_multiplicity_log(path: str):
    """
    direction_multiplicity_log.txt 형식(탭 구분):
    Frame	ActiveSlots	SpatialBlocks	AvgDirs	Hist1	Hist2	Hist3	Hist4	Hist5	Hist6
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    frames = []
    active_slots = []
    spatial_blocks = []
    avg_dirs = []
    hist = {1: [], 2: [], 3: [], 4: [], 5: [], 6: []}

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # skip empty lines
    lines = [ln for ln in lines if ln.strip()]
    if len(lines) <= 1:
        raise ValueError(f"Log looks empty: {path}")

    # header skip
    for ln in lines[1:]:
        parts = ln.strip().split("\t")
        if len(parts) < 10:
            continue
        frame = int(parts[0])
        frames.append(frame)
        active_slots.append(int(parts[1]))
        spatial_blocks.append(int(parts[2]))
        avg_dirs.append(float(parts[3]))

        # Hist1..Hist6
        for k in range(1, 7):
            v = int(parts[3 + k])  # idx: 4..9
            hist[k].append(v)

    frames = np.array(frames, dtype=np.int64)
    active_slots = np.array(active_slots, dtype=np.float64)
    spatial_blocks = np.array(spatial_blocks, dtype=np.float64)
    avg_dirs = np.array(avg_dirs, dtype=np.float64)
    for k in hist:
        hist[k] = np.array(hist[k], dtype=np.float64)

    return frames, active_slots, spatial_blocks, avg_dirs, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, help="path/to/direction_multiplicity_log.txt")
    ap.add_argument("--out", default=None, help="output png path (optional)")
    args = ap.parse_args()

    frames, active_slots, spatial_blocks, avg_dirs, hist = parse_direction_multiplicity_log(args.log)

    if args.out is None:
        base = os.path.splitext(os.path.basename(args.log))[0]
        out_dir = os.path.dirname(args.log)
        args.out = os.path.join(out_dir, base + "_viz.png")

    # --- Plot: AvgDirs over time ---
    plt.figure(figsize=(16, 10))

    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(frames, avg_dirs, linewidth=2)
    ax1.set_title("AvgDirs per spatial (ActiveSlots / SpatialBlocks)")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("AvgDirs")
    ax1.grid(True, alpha=0.3)

    # --- Plot: ActiveSlots and SpatialBlocks over time ---
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(frames, active_slots, label="ActiveSlots (x,y,z,dir)", linewidth=2)
    ax2.plot(frames, spatial_blocks, label="SpatialBlocks (x,y,z)", linewidth=2)
    ax2.set_title("ActiveSlots vs SpatialBlocks")
    ax2.set_xlabel("Frame")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # --- Plot: Histogram heatmap (k=1..6) ---
    ax3 = plt.subplot(2, 2, 3)
    k_values = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    H = np.stack([hist[k] for k in k_values], axis=0)  # shape (6, T)
    im = ax3.imshow(H, aspect="auto", origin="lower")
    ax3.set_title("Dir multiplicity histogram heatmap (#dirs per (x,y,z))")
    ax3.set_xlabel("Frame index (sorted)")
    ax3.set_ylabel("k (#dirs)")
    ax3.set_yticks(range(6))
    ax3.set_yticklabels([str(k) for k in k_values])
    plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)

    # --- Plot: Normalized stacked bars (optional quick read) ---
    ax4 = plt.subplot(2, 2, 4)
    total = np.maximum(1.0, (H.sum(axis=0)))  # avoid div by 0
    frac = H / total
    bottom = np.zeros(frac.shape[1], dtype=np.float64)
    for i, k in enumerate(k_values):
        ax4.bar(np.arange(frac.shape[1]), frac[i], bottom=bottom, label=f"k={k}", width=0.9)
        bottom += frac[i]
    ax4.set_title("Dir multiplicity fraction by k")
    ax4.set_xlabel("Frame index (sorted)")
    ax4.set_ylabel("Fraction of spatial keys")
    ax4.legend(ncol=3)
    ax4.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"[OK] Saved: {args.out}")


if __name__ == "__main__":
    main()

