import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patheffects as path_effects

# 1. 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 16,
    'axes.labelsize': 20,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.figsize': (10, 4)
})

# 2. 데이터 준비
models = ['GR00T N1.6', r'π$_{\mathbf{0.5}}$', 'Openvla\n-OFT', 'Cosmos-Policy']
x = np.arange(len(models))  # y -> x로 변경

# 세부 항목별 Speedup 수치
speedup_vlm = [1.00, 1.09, 1.42, 1.00]
speedup_action = [4.42, 7.44, 1.10, 0.97]
speedup_e2e = [2.00, 3.05, 1.42, 0.98]

# 3. 색상 설정
color_vlm = '#D4E4F7'     # 연한 파란색
color_action = '#7CB5EC'  # 중간 파란색 (하늘색)
color_e2e = '#2B64AB'     # 진한 파란색

fig, ax = plt.subplots()

# 4. 세로 막대(Vertical Bar) 그리기
width = 0.25  # height -> width로 변경

bar1 = ax.bar(x - width, speedup_vlm, width, label='VLM Backbone / VAE', 
              color=color_vlm, edgecolor='black', linewidth=1.2, zorder=3)
bar2 = ax.bar(x, speedup_action, width, label='Action Head / DiT', 
              color=color_action, edgecolor='black', linewidth=1.2, zorder=3)
bar3 = ax.bar(x + width, speedup_e2e, width, label='E2E', 
              color=color_e2e, edgecolor='black', linewidth=1.2, zorder=3)

# 5. Baseline (1.00x) 가로 기준선 추가
ax.axhline(1.0, color='gray', linestyle='--', linewidth=1.5, zorder=2, alpha=0.7)

# 6. 축 설정
ax.set_ylabel("Speedup (vs Eager)")
ax.set_xticks(x)
ax.set_xticklabels(models, fontweight='bold', fontsize=18)

# 위쪽으로 텍스트가 잘리지 않도록 y축 범위 넉넉하게 설정
ax.set_ylim(0, 8.5)

# 7. 막대 끝부분(위)에 수치 텍스트 추가
text_offset = 0.15          # 기본 간격
text_offset_high = 0.4      # Openvla-OFT용
text_offset_highest = 0.4  # Cosmos-Policy용

outline = [path_effects.withStroke(linewidth=2, foreground="white")]

for i in range(len(models)):
    current_model = models[i]
    
    # 기본 가로 보정값 (이미 0.04씩 적용 중이신 값)
    x_shift = 0.04
    
    if current_model == 'Cosmos-Policy':
        vlm_e2e_offset = text_offset_highest
        # Cosmos-Policy일 때만 글자를 양옆으로 더 벌림 (0.04 -> 0.12로 확장)
        x_shift = 0.08
    elif current_model == 'Openvla\n-OFT':
        vlm_e2e_offset = text_offset_high
    else:
        vlm_e2e_offset = text_offset
    
    # VLM 텍스트 (더 왼쪽으로: - x_shift)
    ax.text(x[i] - width - x_shift, speedup_vlm[i] + vlm_e2e_offset, f"{speedup_vlm[i]:.2f}x", 
            ha='center', va='bottom', color='black', fontweight='bold', fontsize=16, zorder=4, path_effects=outline)
    
    # Action 텍스트 (가운데 유지)
    ax.text(x[i], speedup_action[i] + text_offset, f"{speedup_action[i]:.2f}x", 
            ha='center', va='bottom', color='black', fontweight='bold', fontsize=16, zorder=4, path_effects=outline)
            
    # E2E 텍스트 (더 오른쪽으로: + x_shift)
    ax.text(x[i] + width + x_shift, speedup_e2e[i] + vlm_e2e_offset, f"{speedup_e2e[i]:.2f}x", 
            ha='center', va='bottom', color='black', fontweight='bold', fontsize=16, zorder=4, path_effects=outline)
#     # VLM 텍스트
#     ax.text(x[i] - width -0.03, speedup_vlm[i] + text_offset, f"{speedup_vlm[i]:.2f}x", 
#             ha='center', va='bottom', color='black', fontweight='bold', fontsize=14, zorder=4)
    
#     # Action 텍스트
#     ax.text(x[i], speedup_action[i] + text_offset, f"{speedup_action[i]:.2f}x", 
#             ha='center', va='bottom', color='black', fontweight='bold', fontsize=14, zorder=4)
            
#     # E2E 텍스트
#     ax.text(x[i] + width +0.03, speedup_e2e[i] + text_offset, f"{speedup_e2e[i]:.2f}x", 
#             ha='center', va='bottom', color='black', fontweight='bold', fontsize=14, zorder=4)

# 8. 테두리 및 그리드 정리
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 가로축이 아닌 세로축 기준(y)으로 그리드 표시
ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)

# 범례 표시 (오른쪽 위 빈 공간 활용)
ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.95), framealpha=0.9, edgecolor='gray')

# 9. 레이아웃 최적화 및 저장
fig.tight_layout()

plt.savefig('compilation_speedup_summary.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('compilation_speedup_summary.png', format='png', bbox_inches='tight', dpi=300)

# plt.show()