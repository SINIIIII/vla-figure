import matplotlib.pyplot as plt
import numpy as np

# 1. 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 18,
    'axes.labelsize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 14,
    'figure.figsize': (20, 6)
})

# 2. 데이터 준비
data = [
    ("GR00T N1.6", ["VLM Backbone", "Action Head\n(DiT)"], 
     [42.3, 77.8], [42.4, 17.6], 115),
    (r"π$_{\mathbf{0.5}}$", ["VLM Backbone", "Action Head\n(Denoise)"], 
     [72.7, 221.1], [66.5, 29.7], 310),
    ("Openvla-oft", ["VLM Backbone", "Action Head\n(MLP)"], 
     [116.6, 0.59], [81.9, 0.54], 170),
    ("Cosmos-policy", ["VAE", "DiT"], 
     [114.2, 281.7], [114.5, 290.1], 400)
]

# 3. 색상 설정
color_eager = '#B4CFFE'    # 파스텔 파랑
color_compile = '#FCE8A1'  # 진한 노랑 (머스타드)
color_bracket = '#C25450'  # 빨간색 강조 

fig, axes = plt.subplots(1, 4)
bar_width = 0.35
x = np.arange(2)

# 4. 그래프 그리기
for i, (title, cats, eager, tcomp, ymax) in enumerate(data):
    ax = axes[i]
    
    # 막대 그래프
    bar1 = ax.bar(x - bar_width/2, eager, bar_width, label='eager', color=color_eager, zorder=3)
    bar2 = ax.bar(x + bar_width/2, tcomp, bar_width, label='torch.compile', color=color_compile, zorder=3)
    
    # 축 설정
    ax.set_title(title, fontweight='bold', fontsize=18, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=0, ha='center')
    ax.set_ylim(0, ymax)
    
    if i == 0:
        ax.set_ylabel("Latency (ms)", fontweight='bold')
    
    # 테두리 및 그리드 정리
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    ax.legend(loc='upper left', framealpha=0.9, edgecolor='gray')
    
    # 5. 막대 위 수치 텍스트 추가
    y_offset = ymax * 0.02
    for j, val in enumerate(eager):
        ax.text(x[j] - bar_width/2, val + y_offset, str(val),
                ha='center', va='bottom', color='black', fontweight='bold', fontsize=14, zorder=4)
                
    for j, val in enumerate(tcomp):
        ax.text(x[j] + bar_width/2, val + y_offset, str(val),
                ha='center', va='bottom', color='black', fontweight='bold', fontsize=14, zorder=4)

    # 6. 빨간색 괄호 및 화살표 추가
    if i == 0: # GR00T N1.6
        y_bracket = 95
        y_left_start = 86  
        y_right_end = 26   
        
        ax.plot([1-bar_width/2, 1-bar_width/2, 1+bar_width/2], 
                [y_left_start, y_bracket, y_bracket], color=color_bracket, lw=1.5)
        
        ax.annotate('', xy=(1+bar_width/2, y_right_end), xytext=(1+bar_width/2, y_bracket),
                    arrowprops=dict(arrowstyle="-|>", color=color_bracket, lw=1.5, mutation_scale=15))
        
        ax.text(1, y_bracket + 2, "4.4x \n lower latency", ha='center', va='bottom', 
                color=color_bracket, fontweight='bold', fontsize=14)
        
    elif i == 1: # pi0.5
        # 피드백 반영: 전체적으로 15~20 정도 높이를 올려 평행이동
        y_bracket = 275      # 260 -> 275로 상승
        y_left_start = 245   # 232 -> 245로 상승 (숫자 221.1과 간격 확보)
        y_right_end = 55     # 43 -> 55로 상승 (숫자 29.7과 간격 확보)
        
        # 왼쪽 세로선과 가로선 그리기
        ax.plot([1-bar_width/2, 1-bar_width/2, 1+bar_width/2], 
                [y_left_start, y_bracket, y_bracket], color=color_bracket, lw=1.5)
        
        # 오른쪽 화살표
        ax.annotate('', xy=(1+bar_width/2, y_right_end), xytext=(1+bar_width/2, y_bracket),
                    arrowprops=dict(arrowstyle="-|>", color=color_bracket, lw=1.5, mutation_scale=15))
        
        # 텍스트 배치
        ax.text(1, y_bracket + 5, "7.4x \n lower latency", ha='center', va='bottom', 
                color=color_bracket, fontweight='bold', fontsize=14)
        
    elif i == 2: # Openvla-oft
        # 👇 사용자의 요청에 따라 y 좌표를 10에서 60으로 수정
        ax.text(1, 15, "1.1x", ha='center', va='bottom', 
                color='gray', fontweight='bold', fontsize=14)

# 7. 레이아웃 조정 및 저장
fig.tight_layout()

# 파일 저장은 주석 처리 (원하는 경우 주석 해제)
plt.savefig('compilation_latency_comparison.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('compilation_latency_comparison.png', format='png', bbox_inches='tight', dpi=300)

plt.show()