import matplotlib.pyplot as plt
import numpy as np

# 1. 2-column 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 16,
    'axes.labelsize': 18,
    'xtick.labelsize': 15,
    'ytick.labelsize': 15,
    'legend.fontsize': 13,    
    'figure.figsize': (6.5, 5.0) 
})

# 2. 데이터 준비
x_labels = ['10Hz\n(100ms)', '20Hz\n(50ms)', '50Hz\n(20ms)', '58.8Hz\n(17ms)', '100Hz\n(10ms)']
x = np.arange(len(x_labels))

success_rate = [94.0, 96.0, 95.8, 92.4, 87.6]
prefetch_hit_rate = [99.0, 99.0, 94.0, 9.0, 9.5]

# 3. 그래프 그리기
fig, ax1 = plt.subplots()
ax2 = ax1.twinx()

line1 = ax1.plot(x, success_rate, marker='o', linestyle='-', color='#1f77b4', 
                 linewidth=2.5, markersize=8, label='Success Rate (%)', zorder=3)
line2 = ax2.plot(x, prefetch_hit_rate, marker='s', linestyle='--', color='#ff7f0e', 
                 linewidth=2.5, markersize=8, label='Prefetch Hit Rate (%)', zorder=3)

# 4. 배경색 (안전 구역 / 실패 구역)
zone1 = ax1.axvspan(-0.5, 2.5, color='#2ca02c', alpha=0.1, label='Deadline-safe zone')
zone2 = ax1.axvspan(2.5, 4.5, color='#d62728', alpha=0.1, label='Deadline-miss zone')

# 5. 축 설정
# 💡 피드백 반영: labelpad=15 를 추가하여 x축 숫자와 라벨 사이의 간격을 넓힘
ax1.set_xlabel('Control Frequency (Hz)', fontweight='bold', labelpad=15)
ax1.set_ylabel('Success Rate (%)', color='#1f77b4', fontweight='bold')
ax2.set_ylabel('Prefetch Hit Rate (%)', color='#ff7f0e', fontweight='bold')

ax1.set_xticks(x)
ax1.set_xticklabels(x_labels)

# y축 범위 및 눈금 설정
ax1.set_ylim(80, 100)
ax1.set_yticks([80, 85, 90, 95, 100])

ax2.set_ylim(0, 110)
ax2.set_yticks([0, 20, 40, 60, 80, 100])

# 가로 그리드 추가 (왼쪽 y축 기준)
ax1.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
ax1.set_xlim(-0.5, 4.5)

# 6. 범례(Legend) 
handles = line1 + line2 + [zone1, zone2]
labels = [h.get_label() for h in handles]
ax1.legend(handles, labels, loc='lower left', framealpha=0.9, edgecolor='gray')

# 7. 레이아웃 조정 및 저장
fig.tight_layout()

plt.savefig('sweetspot.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('sweetspot.png', format='png', bbox_inches='tight', dpi=300)

plt.show()