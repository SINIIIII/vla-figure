import matplotlib.pyplot as plt
import numpy as np

# 1. 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 16,
    'axes.labelsize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'figure.figsize': (10, 5.5)
})

# 2. 데이터 준비
eager_counts = [3485, 11353]
trt_counts = [1477, 2923]

# 3. 색상 설정 
color_eager = "#E68A8A"
color_trt = "#EAD1DC"
#color_eager = "#EAD1DC"
#color_trt = "#FCE5CD"
color_arrow = '#C25450'

fig, (ax1, ax2) = plt.subplots(1, 2)

bar_width = 0.55
x = np.arange(2)
labels = ['Eager', 'TensorRT']

# 💡 피드백 반영: 숫자와 선 사이의 간격(gap)을 늘리고, 수직 선의 길이(tail)를 조절
# gap: 숫자 텍스트 끝에서 선이 시작되는 지점까지의 거리
# tail: 수직으로 올라가는 선의 총 길이
gap_groot = 300 
tail_groot = 300 

gap_pi = 1000
tail_pi = 1000 # pi0.5의 수직 선을 짧게 만들기 위해 조절

# ==========================================
# 왼쪽 서브플롯: GR00T N1.6
# ==========================================
ax1.bar(x[0], eager_counts[0], width=bar_width, color=color_eager, edgecolor='black', linewidth=1.0, zorder=3)
ax1.bar(x[1], trt_counts[0], width=bar_width, color=color_trt, edgecolor='black', linewidth=1.0, zorder=3)

ax1.set_title("GR00T N1.6", fontweight='bold', fontsize=16, pad=15)
ax1.set_ylabel("Kernel Count", fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontweight='bold')
ax1.set_ylim(0, 4500)
ax1.set_yticks([0, 1000, 2000, 3000, 4000])

# 숫자 표시
ax1.text(x[0], eager_counts[0] + 50, str(eager_counts[0]), ha='center', va='bottom', fontweight='bold', fontsize=14)
ax1.text(x[1], trt_counts[0] + 50, str(trt_counts[0]), ha='center', va='bottom', fontweight='bold', fontsize=14)

# 강조선 (여백 확보 및 수직 길이 조정)
y_start_c1 = eager_counts[0] + gap_groot
y_bracket1 = y_start_c1 + tail_groot

ax1.plot([x[0], x[0], x[1]], [y_start_c1, y_bracket1, y_bracket1], color=color_arrow, lw=1.5, zorder=5)
ax1.annotate('', xy=(x[1], trt_counts[0] + gap_groot), xytext=(x[1], y_bracket1),
             arrowprops=dict(arrowstyle="-|>", color=color_arrow, lw=1.5, mutation_scale=15, shrinkA=0, shrinkB=0))
ax1.text(0.5, y_bracket1 + 60, "2.4x fewer", ha='center', va='bottom', color=color_arrow, fontweight='bold', fontsize=16)


# ==========================================
# 오른쪽 서브플롯: π0.5 
# ==========================================
ax2.bar(x[0], eager_counts[1], width=bar_width, color=color_eager, edgecolor='black', linewidth=1.0, zorder=3)
ax2.bar(x[1], trt_counts[1], width=bar_width, color=color_trt, edgecolor='black', linewidth=1.0, zorder=3)

ax2.set_title(r"π$_{\mathbf{0.5}}$", fontweight='bold', fontsize=16, pad=15)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontweight='bold')
ax2.set_ylim(0, 16000)
ax2.set_yticks([0, 4000, 8000, 12000, 16000])

# 숫자 표시
ax2.text(x[0], eager_counts[1] + 150, str(eager_counts[1]), ha='center', va='bottom', fontweight='bold', fontsize=14)
ax2.text(x[1], trt_counts[1] + 150, str(trt_counts[1]), ha='center', va='bottom', fontweight='bold', fontsize=14)

# 💡 피드백 반영: 숫자(11353)와의 여유를 주고, 올라가는 선의 길이를 짧게 조절
y_start_c2 = eager_counts[1] + gap_pi
y_bracket2 = y_start_c2 + tail_pi # tail_pi 값을 조절하여 선의 길이를 결정

ax2.plot([x[0], x[0], x[1]], [y_start_c2, y_bracket2, y_bracket2], color=color_arrow, lw=1.5, zorder=5)
ax2.annotate('', xy=(x[1], trt_counts[1] + gap_pi), xytext=(x[1], y_bracket2),
             arrowprops=dict(arrowstyle="-|>", color=color_arrow, lw=1.5, mutation_scale=15, shrinkA=0, shrinkB=0))
ax2.text(0.5, y_bracket2 + 300, "3.9x fewer", ha='center', va='bottom', color=color_arrow, fontweight='bold', fontsize=16)


# ==========================================
# 공통 레이아웃 정리
# ==========================================
for ax in [ax1, ax2]:
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)

fig.tight_layout()

plt.savefig('kernel_count.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('kernel_count.png', format='png', bbox_inches='tight', dpi=300)

plt.show()