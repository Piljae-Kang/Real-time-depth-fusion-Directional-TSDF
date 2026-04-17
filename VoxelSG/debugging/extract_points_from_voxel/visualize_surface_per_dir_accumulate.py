#!/usr/bin/env python3
"""
Open3D: surface_per_dir 의 frame_*_dir*.ply 를 프레임 단위로 누적해 보여줍니다.

기본 규칙: frame_10_dir0.ply ~ frame_N_dir5.ply, 프레임은 10,30,50,... (step=20).

사용 예:
  python visualize_surface_per_dir_accumulate.py
  python visualize_surface_per_dir_accumulate.py --dir "D:\\VScode\\VoxelSG\\VoxelSG\\output\\20260413_181626\\extract_points_from_voxel\\surface_per_dir"

키:
  N       다음 프레임 묶음(dir 0~max) 누적 + 뷰포트 PNG 저장 (케이스 폴더 아래 video_frames/0.png, 1.png, ...; on exit -> MP4 via ffmpeg)
  P       이전 단계로 되돌리기(마지막에 넣은 프레임 묶음 제거, 단순 재구성)
  R       전체 초기화 + video_frames PNG 비우기
  A       자동 재생 on/off
  +/-     점 크기
  B       배경색 순환
  Space   (선택) 고정 카메라 저장 — 스크립트 옆 camera_params_surface_per_dir.json
  S       지금까지 누적한 전체 포인트를 PLY로 저장 (surface_per_dir_accum_renders/total_upto_frame_*_*.ply)
  Esc     종료

색: PLY에 포함된 vertex 색 그대로 사용 (없으면 회색).
날아다니는 점: 프레임(dir 합친) 단위로 statistical outlier 제거 (기본 on).

의존성: pip install open3d numpy  |  MP4: ffmpeg (PATH)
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

PLY_NAME = re.compile(r"^frame_(\d+)_dir(\d+)\.ply$", re.IGNORECASE)


def discover_frames_and_dirs(folder: Path) -> tuple[list[int], int]:
    """폴더에서 존재하는 frame 번호(오름차순)와 dir 최댓값을 추정합니다."""
    frame_to_dirs: dict[int, set[int]] = {}
    max_dir = -1
    for p in folder.iterdir():
        if not p.is_file() or p.suffix.lower() != ".ply":
            continue
        m = PLY_NAME.match(p.name)
        if not m:
            continue
        fno = int(m.group(1))
        dno = int(m.group(2))
        frame_to_dirs.setdefault(fno, set()).add(dno)
        max_dir = max(max_dir, dno)
    frames = sorted(frame_to_dirs.keys())
    num_dirs = max_dir + 1 if max_dir >= 0 else 0
    return frames, num_dirs


def filter_frames_by_step(frames: list[int], start: int, step: int) -> list[int]:
    return [f for f in frames if f >= start and (f - start) % step == 0]


def load_frame_batch(
    folder: Path,
    frame: int,
    num_dirs: int,
    *,
    remove_outliers: bool,
    outlier_nb_neighbors: int,
    outlier_std_ratio: float,
) -> o3d.geometry.PointCloud:
    batch = o3d.geometry.PointCloud()
    for d in range(num_dirs):
        path = folder / f"frame_{frame}_dir{d}.ply"
        if not path.is_file():
            continue
        pcd = o3d.io.read_point_cloud(str(path))
        if pcd is None or len(pcd.points) == 0:
            continue
        if not pcd.has_colors():
            pcd.paint_uniform_color([0.65, 0.65, 0.65])
        batch += pcd

    n = len(batch.points)
    if (
        remove_outliers
        and n > outlier_nb_neighbors
        and outlier_nb_neighbors >= 4
    ):
        batch, _ = batch.remove_statistical_outlier(
            nb_neighbors=outlier_nb_neighbors,
            std_ratio=outlier_std_ratio,
        )
    return batch


def case_output_root(surface_per_dir: Path) -> Path:
    """.../<case>/extract_points_from_voxel/surface_per_dir -> .../<case>/"""
    return surface_per_dir.parent.parent


def clear_video_frame_pngs(video_frames_dir: Path) -> None:
    """Remove 0.png, 1.png, ... in video_frames (clean sequence)."""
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
    """Encode 0.png, 1.png, ... to H.264 MP4. Requires ffmpeg in PATH."""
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


def rebuild_combined(
    folder: Path,
    frames_to_include: list[int],
    num_dirs: int,
    *,
    remove_outliers: bool,
    outlier_nb_neighbors: int,
    outlier_std_ratio: float,
) -> o3d.geometry.PointCloud:
    combined = o3d.geometry.PointCloud()
    for f in frames_to_include:
        batch = load_frame_batch(
            folder,
            f,
            num_dirs,
            remove_outliers=remove_outliers,
            outlier_nb_neighbors=outlier_nb_neighbors,
            outlier_std_ratio=outlier_std_ratio,
        )
        if len(batch.points) == 0:
            continue
        combined += batch
    return combined


def main() -> int:
    default_dir = (
        Path(__file__).resolve().parents[2]
        / "output"
        / "20260413_181626"
        / "extract_points_from_voxel"
        / "surface_per_dir"
    )

    ap = argparse.ArgumentParser(description="Open3D 누적: frame_*_dir*.ply")
    ap.add_argument(
        "--dir",
        type=Path,
        default=default_dir,
        help="surface_per_dir 폴더 경로",
    )
    ap.add_argument("--start", type=int, default=10, help="시작 프레임 번호")
    ap.add_argument("--step", type=int, default=20, help="프레임 간격 (기본 20 → 10,30,50,...)")
    ap.add_argument("--delay", type=float, default=0.6, help="자동 재생 시 프레임 간 대기(초)")
    ap.add_argument("--point-size", type=float, default=2.0, help="초기 점 크기")
    ap.add_argument(
        "--no-save-screenshots",
        action="store_true",
        help="N/자동 재생 시 PNG 저장 안 함",
    )
    ap.add_argument(
        "--fps",
        type=float,
        default=8.0,
        help="종료 시 MP4 프레임레이트 (기본 8)",
    )
    ap.add_argument(
        "--no-encode-video",
        action="store_true",
        help="종료 시 ffmpeg 로 MP4 만들지 않음",
    )
    ap.add_argument(
        "--video-name",
        type=str,
        default="surface_accumulation.mp4",
        help="surface_per_dir_accum_renders 아래 저장할 MP4 파일명",
    )
    ap.add_argument(
        "--no-outlier-filter",
        action="store_true",
        help="statistical outlier 제거 끄기",
    )
    ap.add_argument(
        "--outlier-neighbors",
        type=int,
        default=20,
        help="remove_statistical_outlier nb_neighbors (기본 20)",
    )
    ap.add_argument(
        "--outlier-std-ratio",
        type=float,
        default=2.0,
        help="remove_statistical_outlier std_ratio, 작을수록 공격적 제거 (기본 2.0)",
    )
    args = ap.parse_args()

    folder: Path = args.dir.resolve()
    if not folder.is_dir():
        print(f"[ERROR] 폴더 없음: {folder}")
        return 1

    all_frames, num_dirs = discover_frames_and_dirs(folder)
    if not all_frames or num_dirs <= 0:
        print(f"[ERROR] PLY 없음 또는 dir 파싱 실패: {folder}")
        return 1

    frames = filter_frames_by_step(all_frames, args.start, args.step)
    if not frames:
        print(
            f"[ERROR] start={args.start} step={args.step} 에 맞는 프레임이 없습니다. "
            f"(발견된 프레임 예: {all_frames[:8]}...)"
        )
        return 1

    case_root = case_output_root(folder)
    renders_dir = case_root / "surface_per_dir_accum_renders"
    video_frames_dir = renders_dir / "video_frames"
    if not args.no_save_screenshots:
        renders_dir.mkdir(parents=True, exist_ok=True)
        video_frames_dir.mkdir(parents=True, exist_ok=True)
        clear_video_frame_pngs(video_frames_dir)

    print(f"[DIR] {folder}")
    print(f"[CASE] {case_root}")
    if not args.no_save_screenshots:
        print(f"[SAVE PNG] {video_frames_dir}  (0.png, 1.png, …)")
        if not args.no_encode_video:
            print(
                f"[VIDEO] 종료 후 ffmpeg -> {renders_dir / args.video_name} ({args.fps} fps)"
            )
    print(f"[FRAMES] {len(frames)} steps: {frames[:6]}{'...' if len(frames) > 6 else ''}")
    print(f"[DIRS] 0 .. {num_dirs - 1} ({num_dirs}개 방향 슬롯)")
    use_outlier = not args.no_outlier_filter
    print(
        f"[OUTLIER] {'on' if use_outlier else 'off'}"
        + (
            f" (nb_neighbors={args.outlier_neighbors}, std_ratio={args.outlier_std_ratio})"
            if use_outlier
            else ""
        )
    )

    script_dir = Path(__file__).resolve().parent
    camera_json = script_dir / "camera_params_surface_per_dir.json"

    background_colors = [
        [1, 1, 1],
        [0, 0, 0],
        [0.1, 0.1, 0.1],
        [0.9, 0.9, 0.9],
    ]

    state: dict = {
        "combined": o3d.geometry.PointCloud(),
        "included": [],
        "frame_list": frames,
        "num_dirs": num_dirs,
        "folder": folder,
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
    vis.create_window("surface_per_dir accumulate", 1600, 900)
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
        fl = state["frame_list"]
        inc = state["included"]
        next_idx = len(inc)
        if next_idx >= len(fl):
            print("[끝] 더 넣을 프레임 없음")
            state["auto"] = False
            return False
        f = fl[next_idx]
        batch = load_frame_batch(
            state["folder"],
            f,
            state["num_dirs"],
            remove_outliers=state["remove_outliers"],
            outlier_nb_neighbors=state["outlier_nb_neighbors"],
            outlier_std_ratio=state["outlier_std_ratio"],
        )
        if len(batch.points) == 0:
            print(f"[SKIP] frame {f} — 비어 있음")
            state["included"].append(f)
            return False
        state["combined"] += batch
        state["included"].append(f)
        npts = len(state["combined"].points)
        print(f"[+] frame {f}  (step {next_idx + 1}/{len(fl)})  total points = {npts}")
        refresh_geometry(vis_)
        if state["save_png"]:
            state["png_index"] += 1
            out = state["video_frames_dir"] / f"{state['png_index']}.png"
            try:
                save_viewport_png(vis_, out)
                print(f"    -> saved video_frames/{out.name}")
            except OSError as e:
                print(f"    -> [WARN] PNG 저장 실패: {e}")
        return False

    def pop_last(vis_) -> None:
        inc = state["included"]
        if not inc:
            print("[P] 뺄 프레임 없음")
            return
        inc.pop()
        state["combined"] = rebuild_combined(
            state["folder"],
            inc,
            state["num_dirs"],
            remove_outliers=state["remove_outliers"],
            outlier_nb_neighbors=state["outlier_nb_neighbors"],
            outlier_std_ratio=state["outlier_std_ratio"],
        )
        state["in_vis"] = False
        vis_.clear_geometries()
        if len(state["combined"].points) > 0:
            vis_.add_geometry(state["combined"])
            state["in_vis"] = True
        npts = len(state["combined"].points)
        print(f"[P] 한 단계 되돌림, total points = {npts}")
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
        print("[R] reset (video_frames PNGs cleared)")
        vis_.poll_events()
        vis_.update_renderer()

    def toggle_auto(vis_) -> None:
        state["auto"] = not state["auto"]
        state["last_anim"] = time.perf_counter()
        print(f"[A] 자동 재생 = {state['auto']}")

    def save_cam(vis_) -> bool:
        ctr = vis_.get_view_control()
        cam = ctr.convert_to_pinhole_camera_parameters()
        o3d.io.write_pinhole_camera_parameters(str(camera_json), cam)
        rp = {"point_size": state["point_size"], "bg_idx": state["bg_idx"]}
        with open(script_dir / "render_params_surface_per_dir.json", "w", encoding="utf-8") as fp:
            json.dump(rp, fp, indent=2)
        print(f"[Space] 카메라 저장: {camera_json}")
        return False

    def load_cam_if_any(vis_) -> None:
        if camera_json.is_file():
            try:
                cam = o3d.io.read_pinhole_camera_parameters(str(camera_json))
                vis_.get_view_control().convert_from_pinhole_camera_parameters(
                    cam, allow_arbitrary=True
                )
                print(f"[LOAD] 카메라: {camera_json}")
            except OSError as e:
                print(f"[WARN] 카메라 로드 실패: {e}")

    def on_key_n(vis_):
        push_next(vis_)
        return False

    def on_key_p(vis_):
        pop_last(vis_)
        return False

    def on_key_r(vis_):
        reset_all(vis_)
        return False

    def on_key_a(vis_):
        toggle_auto(vis_)
        return False

    def inc_pt(vis_):
        state["point_size"] = min(state["point_size"] + 0.15, 20.0)
        vis_.get_render_option().point_size = state["point_size"]
        print(f"[+] point_size = {state['point_size']:.2f}")
        return False

    def dec_pt(vis_):
        state["point_size"] = max(state["point_size"] - 0.15, 0.05)
        vis_.get_render_option().point_size = state["point_size"]
        print(f"[-] point_size = {state['point_size']:.2f}")
        return False

    def on_bg(vis_):
        state["bg_idx"] = (state["bg_idx"] + 1) % len(background_colors)
        vis_.get_render_option().background_color = np.array(background_colors[state["bg_idx"]])
        return False

    def save_total_ply(vis_) -> bool:
        g = state["combined"]
        inc = state["included"]
        if len(g.points) == 0:
            print("[S] 누적 점이 없어 저장하지 않음")
            return False
        rd = state["renders_dir"]
        rd.mkdir(parents=True, exist_ok=True)
        mx = max(inc)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out = rd / f"total_upto_frame_{mx:06d}_{stamp}.ply"
        ok = o3d.io.write_point_cloud(str(out), g, write_ascii=False)
        if ok:
            print(
                f"[S] total PLY 저장: {out}  (points={len(g.points)}, frames_included={len(inc)})"
            )
        else:
            print(f"[S] PLY 저장 실패: {out}")
        return False

    # N=78, P=80, R=82, A=65, Esc=256, Space=32, B/b, +/-, S=83
    vis.register_key_callback(ord("N"), on_key_n)
    vis.register_key_callback(ord("n"), on_key_n)
    vis.register_key_callback(ord("P"), on_key_p)
    vis.register_key_callback(ord("p"), on_key_p)
    vis.register_key_callback(ord("R"), on_key_r)
    vis.register_key_callback(ord("r"), on_key_r)
    vis.register_key_callback(ord("A"), on_key_a)
    vis.register_key_callback(ord("a"), on_key_a)
    def on_esc(v):
        v.close()
        return False

    vis.register_key_callback(256, on_esc)
    vis.register_key_callback(32, save_cam)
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

    rp_path = script_dir / "render_params_surface_per_dir.json"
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

    print("\n[조작]")
    print("  N  video_frames/N.png, exit->MP4  |  P  |  R reset+del PNGs")
    print("  A  auto play")
    print("  +/- 점 크기  |  B 배경  |  Space 카메라+렌더 설정 저장")
    print("  S  save accumulated PLY")
    print("  Esc 종료\n")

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
