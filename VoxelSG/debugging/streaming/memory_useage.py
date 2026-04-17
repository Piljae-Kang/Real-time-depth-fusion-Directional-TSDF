import matplotlib.pyplot as plt
import numpy as np

def parse_log_file(filepath):
    """로그 파일을 파싱하여 Frame, Phase, ActiveBlocks 추출"""
    frames = []
    active_blocks = []
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
        # 헤더 스킵 (첫 번째 줄)
        for line in lines[1:]:
            if not line.strip():
                continue
                
            parts = line.strip().split('\t')
            if len(parts) < 7:
                continue
                
            try:
                frame = int(parts[0])
                phase = parts[1]
                active = int(parts[5])  # ActiveBlocks는 6번째 컬럼 (인덱스 5)
                
                # COMPACTIFY 이후의 ActiveBlocks만 기록 (STREAM_OUT 제외)
                if phase == 'COMPACTIFY':
                    frames.append(frame)
                    active_blocks.append(active)
                # STREAM_OUT는 무시
                    
            except (ValueError, IndexError) as e:
                continue
    
    return frames, active_blocks

# 파일 경로
with_streaming_path = "with_streaming_log.txt"
without_streaming_path = "without_streaming_log.txt"

# 데이터 파싱
print("With streaming 로그 파싱 중...")
frames_with, active_with = parse_log_file(with_streaming_path)

print("Without streaming 로그 파싱 중...")
frames_without, active_without = parse_log_file(without_streaming_path)

print(f"With streaming: {len(frames_with)} 데이터 포인트")
print(f"Without streaming: {len(frames_without)} 데이터 포인트")

# 그래프 그리기
plt.figure(figsize=(14, 8))

# Without streaming 그래프 (파란색)
plt.plot(frames_without, active_without, label='Without Streaming', 
         color='blue', linewidth=1.5, alpha=0.7)

# With streaming 그래프 (빨간색)
plt.plot(frames_with, active_with, label='With Streaming', 
         color='red', linewidth=1.5, alpha=0.7)

plt.xlabel('Frame', fontsize=12)
plt.ylabel('ActiveBlocks', fontsize=12)
plt.title('ActiveBlocks Comparison: With vs Without Streaming', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# 통계 정보 표시
plt.text(0.02, 0.98, 
         f'With Streaming:\n  Max: {max(active_with)}\n  Min: {min(active_with)}\n  Avg: {np.mean(active_with):.1f}',
         transform=plt.gca().transAxes, fontsize=9,
         verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.text(0.98, 0.98,
         f'Without Streaming:\n  Max: {max(active_without)}\n  Min: {min(active_without)}\n  Avg: {np.mean(active_without):.1f}',
         transform=plt.gca().transAxes, fontsize=9,
         verticalalignment='top', horizontalalignment='right',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

# 저장
output_path = "memory_usage_comparison.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\n그래프 저장: {output_path}")

# 화면에도 표시
plt.show()

