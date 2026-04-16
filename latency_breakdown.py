import matplotlib.pyplot as plt
import numpy as np

# 1. 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 16,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 11,
    'legend.fontsize': 12,
    'figure.figsize': (6.5, 3.6) 
})

# 2. 데이터 준비
labels = ['GR00T N1.6', r'π$_{\mathbf{0.5}}$', 'OpenVLA\n-OFT', 'Cosmos-Policy']
x = np.arange(len(labels))

# 모델별 지연 시간 데이터 (ms)
vlm_backbone_ms = np.array([42, 73, 117, 114])
action_head_ms = np.array([78, 221, 0, 282])

# 이미지에 적힌 퍼센티지 텍스트 
vlm_pct = ['(35%)', '(25%)', '(99%)', '(29%)']
action_pct = ['(65%)', '(75%)', '', '(71%)']

# E2E 총합 및 Hz 텍스트
e2e_total = vlm_backbone_ms + action_head_ms
e2e_hz = ['(8.3 Hz)', '(3.4 Hz)', '(8.5 Hz)', '(2.5 Hz)']

# 3. 색상 설정 
color_bottom = '#A1B1CE' 
color_top = '#D9E1FA'  
# color_bottom = '#A0A0A0'  
# color_top = '#B4CFFE'     

fig, ax = plt.subplots()

# 4. 누적 막대 그래프 그리기 (테두리 제거)
bar_width = 0.55

bar1 = ax.bar(x, vlm_backbone_ms, bar_width, label='VLM Backbone / VAE', 
              color=color_bottom, zorder=3)
bar2 = ax.bar(x, action_head_ms, bar_width, bottom=vlm_backbone_ms, label='Action Head / DiT', 
              color=color_top, zorder=3)

# 5. 막대 내부 및 상단 텍스트 추가
for i in range(len(x)):
    y_pos_bottom = vlm_backbone_ms[i] / 2
    ax.text(x[i], y_pos_bottom, f"{vlm_backbone_ms[i]} ms\n{vlm_pct[i]}", 
            ha='center', va='center', color='black', fontweight='bold', fontsize=9, zorder=4)

    if action_head_ms[i] > 0:
        y_pos_top = vlm_backbone_ms[i] + (action_head_ms[i] / 2)
        ax.text(x[i], y_pos_top, f"{action_head_ms[i]} ms\n{action_pct[i]}", 
                ha='center', va='center', color='black', fontweight='bold', fontsize=9, zorder=4)

    y_pos_total = e2e_total[i] + 12
    ax.text(x[i], y_pos_total, f"E2E: {e2e_total[i]} ms", 
            ha='center', va='bottom', color='black', fontweight='bold', fontsize=11)

# 6. 축 및 레이아웃 설정
ax.set_ylabel('Latency (ms)')

ax.set_xticks(x)
ax.set_xticklabels(labels, fontweight='bold')
ax.set_yticks([0, 100, 200, 300, 400])

# 💡 수정 1: 우측 끝 '396 ms' 텍스트가 범례와 부딪히지 않도록 공간을 520으로 충분히 확보
ax.set_ylim(0, 500)

ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# 💡 수정 2: 범례의 y축 시작점을 0.98로 잡고, 우측 텍스트는 내부 여백 차이만큼(0.04)을 빼서 0.94에 배치
# 이렇게 하면 "시각적인 글씨의 높이"가 완벽한 일직선상에 놓이게 됩니다.
ax.legend(loc='upper left', bbox_to_anchor=(0.02, 1.00), framealpha=0.9, edgecolor='gray')

ax.text(0.98, 0.95, '*E2E: End-to-end', transform=ax.transAxes, 
        ha='right', va='top', fontsize=11, color='black')

# 7. 여백 최적화 및 저장
fig.tight_layout()

plt.savefig('latency_breakdown.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('latency_breakdown.png', format='png', bbox_inches='tight', dpi=300)

plt.show()