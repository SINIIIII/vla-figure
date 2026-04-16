import matplotlib.pyplot as plt
import numpy as np

# 1. 논문용 전역 스타일 및 대형 폰트 설정
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 16,
    'axes.labelsize': 18,    
    'axes.titlesize': 22,    
    'xtick.labelsize': 18,   
    'ytick.labelsize': 18,   
    'legend.fontsize': 16,   
    'figure.figsize': (18, 10) 
    
})

# 2. 색상 설정 (기존 모델별 고유 색상 유지)
colors = {
    'GR00T N1.6': '#2563EB',    # 블루
    'Openvla-oft': '#DC2626',   # 레드
    'π$_{0.5}$': '#16A34A',      # 그린
    'Cosmos-policy': '#9333EA'  # 퍼플
}

# 3. 데이터 준비 (주파수 스윕)
cpu_freq = [2200, 1650, 1180, 720, 250]
gpu_freq = [1300, 1020, 715, 510, 310]
emc_freq = [3200, 2750, 2130, 1600, 670]

fig, axes = plt.subplots(2, 3, sharex=False, sharey=False)
# 서브플롯 간 간격 조정 (라벨을 가깝게 붙이기 위해 wspace 조절)
plt.subplots_adjust(hspace=0.25, wspace=0.3)

rows = ['Orin AGX', 'Thor']
cols = ['CPU Clock Sweep', 'GPU Clock Sweep', 'EMC Clock Sweep']

# 4. 그래프 그리기 (2x3 루프)
for r in range(2):
    for c in range(3):
        ax = axes[r, c]
        
        # 데이터 할당 (시뮬레이션 데이터)
        if c == 0: # CPU
            x = cpu_freq
            if r == 0: 
                y_data = {'GR00T N1.6': [1, 1.3, 1.75, 2.7, 2.55], 'Openvla-oft': [1, 1.05, 1.15, 1.3, 1.3],
                          'π$_{0.5}$': [1, 1.2, 1.6, 2.3, 2.3], 'Cosmos-policy': [1, 1, 1.01, 1.06, 1.07]}
            else: 
                y_data = {'GR00T N1.6': [1, 1, 1.3, 2.2, 24.2], 'Openvla-oft': [1, 1, 1.1, 1.2, 5.1],
                          'π$_{0.5}$': [1, 1, 1.4, 2.1, 23.1], 'Cosmos-policy': [1, 1, 1.1, 1.2, 7.2]}
            x_label = "CPU Frequency (MHz)"
            
        elif c == 1: # GPU
            x = gpu_freq
            if r == 0: 
                y_data = {'GR00T N1.6': [1, 1.05, 1.07, 1.2, 1.75], 'Openvla-oft': [1, 1.15, 1.55, 2.08, 3.4],
                          'π$_{0.5}$': [1, 1.05, 1.18, 1.35, 1.8], 'Cosmos-policy': [1, 1.2, 1.65, 2.25, 3.65]}
            else: 
                y_data = {'GR00T N1.6': [1, 1.02, 1.15, 1.1, 7.0], 'Openvla-oft': [1, 1.05, 1.25, 1.45, 8.2],
                          'π$_{0.5}$': [1, 1, 1.1, 1.2, 6.5], 'Cosmos-policy': [1, 1.1, 1.3, 2.1, 15.7]}
            x_label = "GPU Frequency (MHz)"
            
        else: # EMC
            x = emc_freq
            if r == 0: 
                y_data = {'GR00T N1.6': [1, 1.02, 1.05, 1.02, 1.75], 'Openvla-oft': [1, 1.01, 1.15, 1.18, 2.98],
                          'π$_{0.5}$': [1, 1, 1.02, 1.01, 1.5], 'Cosmos-policy': [1, 1, 1.12, 1.12, 2.68]}
            else: 
                y_data = {'GR00T N1.6': [1, 1.05, 1.1, 2, 3.2], 'Openvla-oft': [1, 1.25, 1.4, 3, 5.3],
                          'π$_{0.5}$': [1, 1, 1, 1.5, 2.6], 'Cosmos-policy': [1, 1.1, 1.15, 2.2, 3.6]}
            x_label = "EMC Frequency (MHz)"

        # 선 그래프 출력
        for label, y in y_data.items():
            ax.plot(x, y, label=label, color=colors[label], marker='o', markersize=6, linewidth=2, zorder=3)

        # X축 방향 반전 및 설정
        ax.set_xlim(max(x)*1.05, min(x)*0.95)
        
        # 💡 피드백 반영: x축 라벨은 맨 아래 행(Thor)에만 표시
        if r == 1:
            ax.set_xlabel(x_label, fontweight='bold', labelpad=10)
        
        # 서브플롯 제목 (상단 행에만)
        if r == 0:
            ax.set_title(cols[c], fontweight='bold', pad=15)
            
        # y축 이름 (맨 왼쪽 열에만)
        if c == 0:
            ax.set_ylabel("Normalized Latency\n(1.0 = max freq)", fontweight='bold', labelpad=10)
        
        # 💡 피드백 반영: Orin AGX / Thor 라벨을 그래프에 훨씬 가깝게 배치
        if c == 0:
            ax.annotate(rows[r], xy=(-0.35, 0.5), xycoords='axes fraction', 
                        rotation=90, va='center', ha='center', fontweight='bold', fontsize=22)

        # 💡 피드백 반영: 범례(Legend)를 맨 왼쪽 위 그래프(axes[0,0])의 내부 상단에 배치
        if r == 0 and c == 0:
            ax.legend(loc='upper left', framealpha=0.8, edgecolor='gray', fontsize=16)

        # 그리드 및 스타일
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(axis='both', linestyle='--', alpha=0.3, zorder=0)
        ax.axhline(1.0, color='black', linestyle=':', alpha=0.5, zorder=1)

# 레이아웃 최적화 및 저장
plt.tight_layout(rect=[0.05, 0, 1, 1]) # 왼쪽 여백 확보

# Save as high-resolution PDF for publication and PNG for web
plt.savefig('SoC_clock_freq.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('SoC_clock_freq.png', format='png', bbox_inches='tight', dpi=300)

plt.show()