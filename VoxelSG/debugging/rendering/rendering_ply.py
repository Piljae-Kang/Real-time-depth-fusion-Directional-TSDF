import os
import glob
import json
import numpy as np
import open3d as o3d

case_name = "20251224_090604" # streaming
# case_name = "20251224_083548" # none streaming

# 누적 렌더링 플래그 (streaming은 True, none streaming은 False)
cumulative_render = (case_name == "20251224_090604")

ply_dir = f"D:\VScode\VoxelSG\VoxelSG\output\{case_name}\extract_points_from_voxel"
out_dir = os.path.join(f"result\{case_name}")
os.makedirs(out_dir, exist_ok=True)

# 파라미터 저장 경로
camera_params_path = "camera_params.json"
render_params_path = "render_params.json"

ply_paths = []
for k in range(0, 1000, 10):
    p = os.path.join(ply_dir, f"surface_points_frame_{k}.ply")
    if os.path.exists(p):
        ply_paths.append((k, p))

if len(ply_paths) == 0:
    raise RuntimeError("Error: ply file not found")

def load_pcd(path: str) -> o3d.geometry.PointCloud:
    pcd = o3d.io.read_point_cloud(path)
    if pcd is None or len(pcd.points) == 0:
        raise RuntimeError(f"빈/실패 PLY: {path}")
    return pcd

# 상태 초기화
state = {
    "started": False,
    "cam": None,
    "point_size": 2.0,
    "bg_idx": 0,
}

# 배경색 옵션들
background_colors = [
    [1, 1, 1],      # 흰색
    [0, 0, 0],      # 검정색
    [0.1, 0.1, 0.1], # 어두운 회색
    [0.9, 0.9, 0.9], # 밝은 회색
]

# ---- VisualizerWithKeyCallback 사용 ----
vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window("cum_render", 1920, 1080)

opt = vis.get_render_option()
opt.background_color = np.array(background_colors[state["bg_idx"]])
opt.point_size = state["point_size"]

# 현재 렌더링 모드 확인
print(f"[RENDER MODE] Point Cloud (점만 렌더링)")
print(f"  - Lighting: 사용 안 함")
print(f"  - Normal: 사용 안 함")
print(f"  - Point Size: {state['point_size']:.1f}")
print(f"  - Cumulative Render: {cumulative_render} ({'누적' if cumulative_render else '비누적'})")

# 첫 geometry 추가
k0, p0 = ply_paths[0]
g0 = load_pcd(p0)
vis.add_geometry(g0)

def save_render_params():
    """렌더링 파라미터 저장"""
    render_params = {
        "point_size": state["point_size"],
        "bg_idx": state["bg_idx"],
    }
    with open(render_params_path, 'w') as f:
        json.dump(render_params, f, indent=2)
    print(f"[SAVED] 렌더링 파라미터 저장: {render_params_path}")

def load_render_params():
    """렌더링 파라미터 로드"""
    if os.path.exists(render_params_path):
        try:
            with open(render_params_path, 'r') as f:
                render_params = json.load(f)
            state["point_size"] = render_params.get("point_size", 2.0)
            state["bg_idx"] = render_params.get("bg_idx", 0)
            
            # 렌더 옵션 적용
            opt = vis.get_render_option()
            opt.point_size = state["point_size"]
            opt.background_color = np.array(background_colors[state["bg_idx"]])
            
            print(f"[LOADED] 렌더링 파라미터 로드: {render_params_path}")
            print(f"  점 크기: {state['point_size']:.1f}")
            bg_names = ["흰색", "검정색", "어두운 회색", "밝은 회색"]
            print(f"  배경색: {bg_names[state['bg_idx']]}")
            return True
        except Exception as e:
            print(f"[WARNING] 렌더링 파라미터 로드 실패: {e}")
            return False
    return False

def start_capture(vis_):
    """Space 누르면 호출 - 카메라 파라미터 저장 및 캡처 시작"""
    if state["started"]:
        return False

    ctr = vis_.get_view_control()
    state["cam"] = ctr.convert_to_pinhole_camera_parameters()
    
    # 카메라 파라미터 저장
    o3d.io.write_pinhole_camera_parameters(camera_params_path, state["cam"])
    print(f"[SAVED] 카메라 파라미터 저장: {camera_params_path}")
    
    # 렌더링 파라미터 저장
    save_render_params()
    
    state["started"] = True
    print("[START] capture begins with fixed camera.")
    return False

def esc_exit(vis_):
    print("[EXIT]")
    vis_.close()
    return False

def increase_point_size(vis_):
    """[키] 점 크기 증가"""
    state["point_size"] = min(state["point_size"] + 0.1, 20.0)
    opt = vis_.get_render_option()
    opt.point_size = state["point_size"]
    save_render_params()  # 자동 저장
    print(f"[POINT SIZE] {state['point_size']:.1f}")
    return False

def decrease_point_size(vis_):
    """[키] 점 크기 감소"""
    state["point_size"] = max(state["point_size"] - 0.1, 0.05)
    opt = vis_.get_render_option()
    opt.point_size = state["point_size"]
    save_render_params()  # 자동 저장
    print(f"[POINT SIZE] {state['point_size']:.1f}")
    return False

def change_background(vis_):
    """[키] 배경색 변경"""
    state["bg_idx"] = (state["bg_idx"] + 1) % len(background_colors)
    opt = vis_.get_render_option()
    opt.background_color = np.array(background_colors[state["bg_idx"]])
    save_render_params()  # 자동 저장
    bg_names = ["흰색", "검정색", "어두운 회색", "밝은 회색"]
    print(f"[BACKGROUND] {bg_names[state['bg_idx']]}")
    return False

def toggle_point_color(vis_):
    """[키] 점 색상 모드 토글 (원본 색상 <-> 단색)"""
    opt = vis_.get_render_option()
    # PointCloud의 색상 정보를 기반으로 렌더링
    # 실제 구현은 geometry의 색상을 변경해야 함
    print("[POINT COLOR] 색상 모드 변경 (구현 필요)")
    return False

# 키보드 콜백 등록
# Space=32: 캡처 시작 및 카메라 저장
# Esc=256: 종료
# +/- 또는 =/-: 점 크기 조절 (ASCII: 61=+, 45=-, 또는 43=+, 95=_)
# B/b: 배경색 변경 (ASCII: 66=B, 98=b)
vis.register_key_callback(32, start_capture)   # Space
vis.register_key_callback(256, esc_exit)        # Esc
vis.register_key_callback(61, increase_point_size)   # = (점 크기 증가)
vis.register_key_callback(45, decrease_point_size)   # - (점 크기 감소)
vis.register_key_callback(43, increase_point_size)   # + (점 크기 증가)
vis.register_key_callback(66, change_background)     # B (배경색 변경)
vis.register_key_callback(98, change_background)     # b (배경색 변경)

# 저장된 렌더링 파라미터 로드 (카메라보다 먼저)
load_render_params()

# 저장된 카메라 파라미터가 있으면 로드
if os.path.exists(camera_params_path):
    try:
        loaded_cam = o3d.io.read_pinhole_camera_parameters(camera_params_path)
        state["cam"] = loaded_cam
        vis.get_view_control().convert_from_pinhole_camera_parameters(state["cam"], allow_arbitrary=True)
        state["started"] = True
        print(f"[LOADED] 저장된 카메라 파라미터 로드: {camera_params_path}")
        print("[AUTO-START] 자동으로 캡처 시작합니다.\n")
    except Exception as e:
        print(f"[WARNING] 카메라 파라미터 로드 실패: {e}")
        print("\n창에서 카메라 각도 맞추고 'Space' 누르면 캡처 시작.")
        print("종료는 'Esc'.\n")
else:
    print("\n창에서 카메라 각도 맞추고 'Space' 누르면 캡처 시작 및 파라미터 저장.")
    print("종료는 'Esc'.\n")
    print("[조절 키]")
    print("  +/- 또는 =/-: 점 크기 증가/감소 (자동 저장)")
    print("  B/b: 배경색 변경 (자동 저장)\n")

# 메인 루프
idx = 0
geoms = [g0]

while True:
    vis.poll_events()
    vis.update_renderer()

    if not state["started"]:
        continue

    # 시작한 순간부터: 누적 렌더 + 캡처 진행
    # (첫 프레임도 저장하고 싶으면 여기서 처리)
    if idx == 0:
        # 카메라 적용
        vis.get_view_control().convert_from_pinhole_camera_parameters(state["cam"], allow_arbitrary=True)
        out0 = os.path.join(out_dir, f"{idx}.png")
        vis.capture_screen_image(out0, do_render=True)
        print("saved:", out0)
        idx = 1
        continue

    if idx >= len(ply_paths):
        print("\nDone:", out_dir)
        break

    k, p = ply_paths[idx]
    g = load_pcd(p)
    
    if cumulative_render:
        # 누적 모드: 기존 geometry 유지하고 새로 추가
        vis.add_geometry(g)
        geoms.append(g)
    else:
        # 비누적 모드: 모든 기존 geometry 제거하고 현재 프레임만 추가
        for geom in geoms:
            vis.remove_geometry(geom, reset_bounding_box=False)
        geoms = []  # 모두 제거
        vis.add_geometry(g)
        geoms = [g]  # 현재 프레임만 추가

    # 카메라 고정
    vis.get_view_control().convert_from_pinhole_camera_parameters(state["cam"], allow_arbitrary=True)

    out = os.path.join(out_dir, f"{idx}.png")
    vis.capture_screen_image(out, do_render=True)
    print("saved:", out)

    idx += 1

vis.destroy_window()