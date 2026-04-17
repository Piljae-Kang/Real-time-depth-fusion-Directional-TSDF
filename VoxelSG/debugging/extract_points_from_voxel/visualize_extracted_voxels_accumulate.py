#!/usr/bin/env python3
"""
Open3D: Hubitz 등에서 내보낸 숫자 파일명 PLY(예: 000050.ply)를 정렬 순서대로 누적합니다.
(surface 누적 스크립트와 비슷한 조작)

예시 폴더:
  .../scan_20260413_180409.648/extracted_voxels/

사용:
  python visualize_extracted_voxels_accumulate.py --dir "C:\\Users\\...\\extracted_voxels"

키: N 다음, P 한 단계 되돌리기, R 초기화, A 자동 재생, +/- 포인트 크기, B 배경,
Space 카메라·렌더 저장, S 전체 PLY 저장, Esc 종료
PNG: <scan 상위>/extracted_voxels_accum_renders/video_frames/0.png, 1, ...
종료 시 MP4 (ffmpeg). pip install open3d numpy
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d

PLY_NUMERIC = re.compile(r"^(\d+)\.ply$", re.IGNORECASE)


def discover_numeric_plys(folder: Path) -> list[tuple[int, Path]]:
    items: list[tuple[int, Path]] = []
    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() != ".ply":
            continue
        m = PLY_NUMERIC.match(p.name)
        if not m:
            continue
        items.append((int(m.group(1)), p))
    items.sort(key=lambda x: x[0])
    return items


def clear_video_frame_pngs(video_frames_dir: Path) -> None:
    if not video_frames_dir.is_dir():
        return
    for fp in video_frames_dir.glob("*.png"):
        try:
            fp.unlink()
        except OSError:
            pass


def encode_png_sequence_to_mp4(
    video_frames_dir: Path,
    out_mp4: Path,
    fps: float,
) -> bool:
    if shutil.which("ffmpeg") is None:
        print("[VIDEO] ffmpeg not in PATH. Example:")
        print(
            f'  cd /d "{video_frames_dir}" && ffmpeg -y -framerate {fps} '
            f'-start_number 0 -i "%d.png" -c:v libx264 -pix_fmt yuv420p -crf 20 "{out_mp4}"'
        )
        return False
    pngs = sorted(
        (x for x in video_frames_dir.glob("*.png") if x.stem.isdigit()),
        key=lambda x: int(x.stem),
    )
    if not pngs:
        print("[VIDEO] no numeric .png in video_frames")
        return False
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        "0",
        "-i",
        "%d.png",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "20",
        str(out_mp4.resolve()),
    ]
    r = subprocess.run(cmd, cwd=str(video_frames_dir.resolve()))
    if r.returncode != 0:
        print(f"[VIDEO] ffmpeg failed (exit {r.returncode})")
        return False
    print(f"[VIDEO] wrote {out_mp4}  ({len(pngs)} frames, {fps} fps)")
    return True


def save_viewport_png(vis: o3d.visualization.Visualizer, path: Path) -> None:
    vis.poll_events()
    vis.update_renderer()
    buf = vis.capture_screen_float_buffer(do_render=True)
    arr = np.asarray(buf)
    arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    o3d.io.write_image(str(path), o3d.geometry.Image(arr))


def load_one_cloud(
    path: Path,
    *,
    remove_outliers: bool,
    outlier_nb_neighbors: int,
    outlier_std_ratio: float,
) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(str(path))
    if pcd is None or len(pcd.points) == 0:
        return o3d.geometry.PointCloud()
    if not pcd.has_colors():
        pcd.paint_uniform_color([0.65, 0.65, 0.65])
    n = len(pcd.points)
    if (
        remove_outliers
        and n > outlier_nb_neighbors
        and outlier_nb_neighbors >= 4
    ):
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=outlier_nb_neighbors,
            std_ratio=outlier_std_ratio,
        )
    return pcd


def rebuild_combined(
    path_by_id: dict[int, Path],
    included_ids: list[int],
    *,
    remove_outliers: bool,
    outlier_nb_neighbors: int,
    outlier_std_ratio: float,
) -> o3d.geometry.PointCloud:
    combined = o3d.geometry.PointCloud()
    for fid in included_ids:
        p = path_by_id[fid]
        batch = load_one_cloud(
            p,
            remove_outliers=remove_outliers,
            outlier_nb_neighbors=outlier_nb_neighbors,
            outlier_std_ratio=outlier_std_ratio,
        )
        if len(batch.points) == 0:
            continue
        combined += batch
    return combined


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Hubitz extracted_voxels PLY sequence accumulate (Open3D)"
    )
    ap.add_argument(
        "--dir",
        type=Path,
        required=True,
        help="Folder with 000050.ply style files (digits only stem)",
    )
    ap.add_argument(
        "--every",
        type=int,
        default=1,
        help="Use every N-th file after sort (default 1 = all)",
    )
    ap.add_argument("--delay", type=float, default=0.6, help="자동 재생 간격(초)")
    ap.add_argument("--point-size", type=float, default=2.0)
    ap.add_argument("--no-save-screenshots", action="store_true")
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--no-encode-video", action="store_true")
    ap.add_argument("--video-name", type=str, default="extracted_voxels_accumulation.mp4")
    ap.add_argument("--no-outlier-filter", action="store_true")
    ap.add_argument("--outlier-neighbors", type=int, default=20)
    ap.add_argument("--outlier-std-ratio", type=float, default=2.0)
    args = ap.parse_args()

    ply_dir: Path = args.dir.resolve()
    if not ply_dir.is_dir():
        print(f"[ERROR] 디렉터리가 아님: {ply_dir}")
        return 1

    discovered = discover_numeric_plys(ply_dir)
    if not discovered:
        print(f"[ERROR] no numeric-stem .ply in: {ply_dir}")
        return 1

    if args.every < 1:
        print("[ERROR] --every >= 1")
        return 1

    sequence = discovered[:: args.every]
    path_by_id = {fid: p for fid, p in sequence}
    ordered_ids = [fid for fid, _ in sequence]

    scan_parent = ply_dir.parent
    renders_dir = scan_parent / "extracted_voxels_accum_renders"
    video_frames_dir = renders_dir / "video_frames"

    if not args.no_save_screenshots:
        renders_dir.mkdir(parents=True, exist_ok=True)
        video_frames_dir.mkdir(parents=True, exist_ok=True)
        clear_video_frame_pngs(video_frames_dir)

    use_outlier = not args.no_outlier_filter

    print(f"[DIR] {ply_dir}")
    print(f"[SCAN] {scan_parent}")
    print(f"[PLY] {len(ordered_ids)} files (every={args.every}), ids: {ordered_ids[:5]}{'...' if len(ordered_ids) > 5 else ''}")
    if not args.no_save_screenshots:
        print(f"[SAVE] {video_frames_dir}")
        if not args.no_encode_video:
            print(f"[VIDEO] exit -> {renders_dir / args.video_name}")

    script_dir = Path(__file__).resolve().parent
    camera_json = script_dir / "camera_params_extracted_voxels.json"

    background_colors = [
        [1, 1, 1],
        [0, 0, 0],
        [0.1, 0.1, 0.1],
        [0.9, 0.9, 0.9],
    ]

    state: dict = {
        "combined": o3d.geometry.PointCloud(),
        "included": [],
        "ordered_ids": ordered_ids,
        "path_by_id": path_by_id,
        "in_vis": False,
        "auto": False,
        "last_anim": time.perf_counter(),
        "point_size": float(args.point_size),
        "bg_idx": 0,
        "delay": float(args.delay),
        "renders_dir": renders_dir,
        "video_frames_dir": video_frames_dir,
        "save_png": not args.no_save_screenshots,
        "png_index": -1,
        "remove_outliers": use_outlier,
        "outlier_nb_neighbors": int(args.outlier_neighbors),
        "outlier_std_ratio": float(args.outlier_std_ratio),
    }

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window("extracted_voxels accumulate", 1600, 900)
    opt = vis.get_render_option()
    opt.background_color = np.array(background_colors[state["bg_idx"]])
    opt.point_size = state["point_size"]

    def refresh_geometry(vis_):
        g = state["combined"]
        if len(g.points) == 0:
            return
        if not state["in_vis"]:
            vis_.add_geometry(g)
            state["in_vis"] = True
        else:
            vis_.update_geometry(g)
        vis_.poll_events()
        vis_.update_renderer()

    def push_next(vis_) -> bool:
        ids = state["ordered_ids"]
        inc = state["included"]
        k = len(inc)
        if k >= len(ids):
            print("[end] no more PLY")
            state["auto"] = False
            return False
        fid = ids[k]
        batch = load_one_cloud(
            state["path_by_id"][fid],
            remove_outliers=state["remove_outliers"],
            outlier_nb_neighbors=state["outlier_nb_neighbors"],
            outlier_std_ratio=state["outlier_std_ratio"],
        )
        if len(batch.points) == 0:
            print(f"[SKIP] {fid} 비어 있음")
            state["included"].append(fid)
            return False
        state["combined"] += batch
        state["included"].append(fid)
        print(
            f"[+] id={fid}  ({k + 1}/{len(ids)})  points={len(state['combined'].points)}"
        )
        refresh_geometry(vis_)
        if state["save_png"]:
            state["png_index"] += 1
            out = state["video_frames_dir"] / f"{state['png_index']}.png"
            try:
                save_viewport_png(vis_, out)
                print(f"    -> video_frames/{out.name}")
            except OSError as e:
                print(f"    -> PNG fail: {e}")
        return False

    def pop_last(vis_) -> None:
        inc = state["included"]
        if not inc:
            print("[P] 없음")
            return
        inc.pop()
        state["combined"] = rebuild_combined(
            state["path_by_id"],
            inc,
            remove_outliers=state["remove_outliers"],
            outlier_nb_neighbors=state["outlier_nb_neighbors"],
            outlier_std_ratio=state["outlier_std_ratio"],
        )
        state["in_vis"] = False
        vis_.clear_geometries()
        if len(state["combined"].points) > 0:
            vis_.add_geometry(state["combined"])
            state["in_vis"] = True
        print(f"[P] 한 단계 제거, points={len(state['combined'].points)}")
        vis_.poll_events()
        vis_.update_renderer()

    def reset_all(vis_) -> None:
        state["included"].clear()
        state["combined"] = o3d.geometry.PointCloud()
        state["in_vis"] = False
        state["auto"] = False
        if state["save_png"]:
            clear_video_frame_pngs(state["video_frames_dir"])
            state["png_index"] = -1
        vis_.clear_geometries()
        print("[R] reset")
        vis_.poll_events()
        vis_.update_renderer()

    def toggle_auto(vis_) -> None:
        state["auto"] = not state["auto"]
        state["last_anim"] = time.perf_counter()
        print(f"[A] auto={state['auto']}")

    def save_cam(vis_) -> bool:
        ctr = vis_.get_view_control()
        cam = ctr.convert_to_pinhole_camera_parameters()
        o3d.io.write_pinhole_camera_parameters(str(camera_json), cam)
        rp = {"point_size": state["point_size"], "bg_idx": state["bg_idx"]}
        with open(script_dir / "render_params_extracted_voxels.json", "w", encoding="utf-8") as fp:
            json.dump(rp, fp, indent=2)
        print(f"[Space] camera -> {camera_json}")
        return False

    def load_cam_if_any(vis_) -> None:
        if camera_json.is_file():
            try:
                cam = o3d.io.read_pinhole_camera_parameters(str(camera_json))
                vis_.get_view_control().convert_from_pinhole_camera_parameters(
                    cam, allow_arbitrary=True
                )
                print(f"[LOAD] {camera_json}")
            except OSError as e:
                print(f"[WARN] camera load: {e}")

    def save_total_ply(vis_) -> bool:
        g = state["combined"]
        inc = state["included"]
        if len(g.points) == 0:
            print("[S] empty")
            return False
        rd = state["renders_dir"]
        rd.mkdir(parents=True, exist_ok=True)
        mx = max(inc)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = rd / f"total_upto_id_{mx:06d}_{stamp}.ply"
        ok = o3d.io.write_point_cloud(str(out), g, write_ascii=False)
        if ok:
            print(f"[S] {out}  (pts={len(g.points)}, n={len(inc)})")
        else:
            print(f"[S] fail {out}")
        return False

    def on_esc(v):
        v.close()
        return False

    vis.register_key_callback(ord("N"), lambda v: (push_next(v), False)[1])
    vis.register_key_callback(ord("n"), lambda v: (push_next(v), False)[1])
    vis.register_key_callback(ord("P"), lambda v: (pop_last(v), False)[1])
    vis.register_key_callback(ord("p"), lambda v: (pop_last(v), False)[1])
    vis.register_key_callback(ord("R"), lambda v: (reset_all(v), False)[1])
    vis.register_key_callback(ord("r"), lambda v: (reset_all(v), False)[1])
    vis.register_key_callback(ord("A"), lambda v: (toggle_auto(v), False)[1])
    vis.register_key_callback(ord("a"), lambda v: (toggle_auto(v), False)[1])
    vis.register_key_callback(256, on_esc)
    vis.register_key_callback(32, save_cam)

    def inc_pt(vis_):
        state["point_size"] = min(state["point_size"] + 0.15, 20.0)
        vis_.get_render_option().point_size = state["point_size"]
        return False

    def dec_pt(vis_):
        state["point_size"] = max(state["point_size"] - 0.15, 0.05)
        vis_.get_render_option().point_size = state["point_size"]
        return False

    def on_bg(vis_):
        state["bg_idx"] = (state["bg_idx"] + 1) % len(background_colors)
        vis_.get_render_option().background_color = np.array(background_colors[state["bg_idx"]])
        return False

    vis.register_key_callback(ord("B"), on_bg)
    vis.register_key_callback(ord("b"), on_bg)
    vis.register_key_callback(61, inc_pt)
    vis.register_key_callback(43, inc_pt)
    vis.register_key_callback(45, dec_pt)
    vis.register_key_callback(ord("S"), save_total_ply)
    vis.register_key_callback(ord("s"), save_total_ply)

    def anim_cb(vis_):
        if not state["auto"]:
            return False
        now = time.perf_counter()
        if now - state["last_anim"] < state["delay"]:
            return False
        state["last_anim"] = now
        push_next(vis_)
        return False

    vis.register_animation_callback(anim_cb)

    rp_path = script_dir / "render_params_extracted_voxels.json"
    if rp_path.is_file():
        try:
            with open(rp_path, encoding="utf-8") as fp:
                rp = json.load(fp)
            state["point_size"] = float(rp.get("point_size", state["point_size"]))
            state["bg_idx"] = int(rp.get("bg_idx", 0)) % len(background_colors)
            opt.point_size = state["point_size"]
            opt.background_color = np.array(background_colors[state["bg_idx"]])
        except (OSError, json.JSONDecodeError, ValueError):
            pass

    load_cam_if_any(vis)

    print("\n[keys] N next P undo  R reset  A auto  S save PLY  Esc quit\n")

    vis.run()
    vis.destroy_window()

    if (
        not args.no_save_screenshots
        and not args.no_encode_video
        and state["png_index"] >= 0
    ):
        encode_png_sequence_to_mp4(
            video_frames_dir,
            renders_dir / args.video_name,
            args.fps,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
