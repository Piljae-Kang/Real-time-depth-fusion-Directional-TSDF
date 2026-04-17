import argparse
import os

import numpy as np
import matplotlib.pyplot as plt


def parse_heap_block_log(filepath: str):
    """
    heap_block_log.txt 형식(탭 구분):
    Frame\tPhase\tHeapCounter\tInitialCounter\tTotalAllocated\tActiveBlocks\tNewlyAllocated\tFreeBlocks

    COMPACTIFY phase만 사용해서 (frame -> ActiveBlocks) 매핑을 반환.
    """
    if not os.path.isfile(filepath):
        raise FileNotFoundError(filepath)

    frames = []
    active = []

    with open(filepath, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]

    if len(lines) <= 1:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) < 8:
            continue
        frame = int(parts[0])
        phase = parts[1]
        if phase != "COMPACTIFY":
            continue
        # ActiveBlocks is index 5
        active_blocks = int(parts[5])
        frames.append(frame)
        active.append(active_blocks)

    frames = np.array(frames, dtype=np.int64)
    active = np.array(active, dtype=np.float64)

    # frame 중복이 있으면 마지막 값을 사용
    if frames.size > 1:
        order = np.argsort(frames)
        frames = frames[order]
        active = active[order]

        uniq_frames, idx = np.unique(frames, return_index=True)
        # idx points to first occurrence; since we sorted, last occurrence is harder to get.
        # We'll keep the first for determinism (COMPACTIFY는 보통 1회/프레임).
        frames = uniq_frames
        active = active[idx]

    return frames, active


def parse_direction_multiplicity_log(path: str):
    """
    direction_multiplicity_log.txt 형식(탭 구분):
    Frame\tActiveSlots\tSpatialBlocks\tAvgDirs\tHist1\t... \tHist6
    """
    if path is None:
        return None
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    frames = []
    avg_dirs = []
    with open(path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    if len(lines) <= 1:
        return None

    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) < 10:
            continue
        frames.append(int(parts[0]))
        avg_dirs.append(float(parts[3]))

    return np.array(frames, dtype=np.int64), np.array(avg_dirs, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heap3d", required=True, help="path/to/heap_block_log_3D.txt")
    ap.add_argument("--heap4d", required=True, help="path/to/heap_block_log_4D.txt")
    ap.add_argument("--dirLog4d", default=None, help="path/to/direction_multiplicity_log.txt (optional; AvgDirs plot)")
    ap.add_argument("--out", default=None, help="output image path (optional)")
    args = ap.parse_args()

    f3, a3 = parse_heap_block_log(args.heap3d)
    f4, a4 = parse_heap_block_log(args.heap4d)

    if a3.size == 0 or a4.size == 0:
        raise RuntimeError("COMPACTIFY entries are empty in one of the heap logs.")

    # 공통 프레임으로 맞추기
    common = np.intersect1d(f3, f4)
    if common.size > 0:
        a3c = np.array([a3[np.where(f3 == fr)[0][0]] for fr in common], dtype=np.float64)
        a4c = np.array([a4[np.where(f4 == fr)[0][0]] for fr in common], dtype=np.float64)
        frames = common
    else:
        frames = f4
        # a3는 nearest frame 대응(단순화)
        a3c = np.array([a3[np.argmin(np.abs(f3 - fr))] for fr in frames], dtype=np.float64)
        a4c = a4

    dir_data = parse_direction_multiplicity_log(args.dirLog4d)

    if args.out is None:
        base3 = os.path.splitext(os.path.basename(args.heap3d))[0]
        base4 = os.path.splitext(os.path.basename(args.heap4d))[0]
        out_dir = os.path.dirname(args.heap4d)
        args.out = os.path.join(out_dir, f"memory_usage_compare_{base3}_vs_{base4}.png")

    plt.figure(figsize=(16, 8))

    # 1) ActiveBlocks 비교 (memory proxy)
    ax1 = plt.subplot(1, 2, 1)
    ax1.plot(frames, a3c, label="Original TSDF", linewidth=2)
    ax1.plot(frames, a4c, label="Directional TSDF", linewidth=2)
    ax1.set_title("ActiveBlocks over Frames (proxy for memory usage)")
    ax1.set_xlabel("Frame")
    ax1.set_ylabel("ActiveBlocks")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 2) AvgDirs only (optional)
    ax2 = plt.subplot(1, 2, 2)
    if dir_data is not None:
        fD, avgDirs = dir_data
        ax2.plot(fD, avgDirs, linewidth=2, color="green")
        ax2.set_title("Directional TSDF : average direction per block")
        ax2.set_xlabel("Frame")
        ax2.set_ylabel("AvgDirs (avg dir-count)")
        ax2.grid(True, alpha=0.3)
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "direction log not provided\n(AvgDirs plot skipped)", ha="center", va="center")

    plt.tight_layout()
    plt.savefig(args.out, dpi=200)
    print(f"[OK] Saved: {args.out}")


if __name__ == "__main__":
    main()

