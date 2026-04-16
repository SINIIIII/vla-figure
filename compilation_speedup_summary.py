import matplotlib.pyplot as plt
import numpy as np

# 1. 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 16,
    'axes.labelsize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.figsize': (10, 6)
})

# 2. 데이터 준비
models = ['GR00T N1.6', r'π$_{\mathbf{0.5}}$', 'Openvla-OFT', 'Cosmos-Policy']
y = np.arange(len(models))

# 세부 항목별 Speedup 수치
speedup_vlm = [1.00, 1.09, 1.42, 1.00]
speedup_action = [4.42, 7.44, 1.10, 0.97]
speedup_e2e = [2.00, 3.05, 1.42, 0.98]

# 3. 색상 설정
color_vlm = '#D4E4F7'     # 연한 파란색
color_action = '#7CB5EC'  # 중간 파란색 (하늘색)
color_e2e = '#2B64AB'     # 진한 파란색

fig, ax = plt.subplots()

# 4. 가로 막대(Horizontal Bar) 그리기
height = 0.25

bar1 = ax.barh(y - height, speedup_vlm, height, label='VLM Backbone / VAE', 
               color=color_vlm, edgecolor='black', linewidth=1.2, zorder=3)
bar2 = ax.barh(y, speedup_action, height, label='Action Head / DiT', 
               color=color_action, edgecolor='black', linewidth=1.2, zorder=3)
bar3 = ax.barh(y + height, speedup_e2e, height, label='E2E', 
               color=color_e2e, edgecolor='black', linewidth=1.2, zorder=3)

# 5. Baseline (1.00x) 세로 기준선 추가
ax.axvline(1.0, color='gray', linestyle='--', linewidth=1.5, zorder=2, alpha=0.7)

# 6. 축 설정
ax.set_xlabel("Speedup (vs Eager)", fontweight='bold')
ax.set_yticks(y)
ax.set_yticklabels(models, rotation=20, fontweight='bold')

# 배열 순서가 위에서 아래로 출력되도록 y축 반전
ax.invert_yaxis()

# 오른쪽 끝 텍스트가 잘리지 않도록 x축 범위 넉넉하게 설정
ax.set_xlim(0, 8.5)

# 7. 막대 끝부분에 수치 텍스트 추가
text_offset = 0.08  # 막대와 글씨 사이의 기본 간격

for i in range(len(models)):
    # VLM 텍스트
    ax.text(speedup_vlm[i] + text_offset, y[i] - height, f"{speedup_vlm[i]:.2f}x", 
            va='center', color='black', fontweight='bold', fontsize=14, zorder=4)
    
    # Action 텍스트
    if speedup_action[i] == 4.41:
        # 💡 4.41x 예외 처리: 바 오른쪽 바로 위로 이동
        # y[i] - 0.15로 위치를 위로 올리고, 오른쪽 끝선에 맞추기 위해 ha='right', va='bottom' 적용
        ax.text(speedup_action[i], y[i] - 0.15, f"{speedup_action[i]:.2f}x", 
                ha='right', va='bottom', color='black', fontweight='bold', fontsize=14, zorder=4)
    else:
        ax.text(speedup_action[i] + text_offset, y[i], f"{speedup_action[i]:.2f}x", 
                va='center', color='black', fontweight='bold', fontsize=14, zorder=4)
                
    # E2E 텍스트
    ax.text(speedup_e2e[i] + text_offset, y[i] + height, f"{speedup_e2e[i]:.2f}x", 
            va='center', color='black', fontweight='bold', fontsize=14, zorder=4)

# 8. 테두리 및 그리드 정리
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

ax.grid(axis='x', linestyle='--', alpha=0.4, zorder=0)

# 범례 표시
ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')

# 9. 레이아웃 최적화 및 저장
fig.tight_layout()

plt.savefig('compilation_speedup_summary.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('compilation_speedup_summary.png', format='png', bbox_inches='tight', dpi=300)

# plt.show()