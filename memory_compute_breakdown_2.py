import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# 1. 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 16,
    'axes.labelsize': 16,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 16,
    'figure.figsize': (14, 6.5) 
})

# 2. 데이터 준비
models = ['GR00T N1.6', r'π$_{\mathbf{0.5}}$', 'Openvla-oft', 'Cosmos-policy']
y_pos = [3, 2, 1, 0]

data = {
    'GR00T N1.6': [('ViT', 16.9, 3.8), ('LLM Prefill', 12.6, 8.3), ('Action Head', 8.2, 50.2)],
    r'π$_{\mathbf{0.5}}$': [('ViT', 10.0, 3.6), ('LLM Prefill', 29.9, 8.6), ('Action Head', 2.1, 45.8)],
    'Openvla-oft': [('ViT', 13.0, 4.5), ('LLM Prefill', 70.9, 11.6), ('Action Head', 0.0, 0.0)],
    'Cosmos-policy': [('VAE', 15.7, 10.6), ('DiT', 61.4, 12.3)]
}

# 3. 색상 설정 (💡 피드백 반영: Compute 그룹의 무게감 일치)
# 모든 진한 색상이 동일한 '무게감(명도/채도)'을 가지도록 톤을 일치시켜 완벽한 통일감 부여
dark_colors = {
    'ViT': '#8C3B3B',           # 묵직한 다크 레드
    'LLM Prefill': '#3B598C',   # 묵직한 다크 블루
    'Action Head': '#3B8C70',   # 묵직한 다크 청록
    'VAE': '#8C633B',           # 묵직한 다크 오렌지/브라운
    'DiT': '#4A5568'            # 묵직한 다크 슬레이트
}

# 모든 연한 색상이 공기처럼 가볍게 보이도록 파스텔 톤 일치
light_colors = {
    'ViT': '#F2D0D0',           # 아주 연한 핑크
    'LLM Prefill': '#D0DDF2',   # 아주 연한 하늘색
    'Action Head': '#D0F2E6',   # 아주 연한 민트
    'VAE': '#F2E1D0',           # 아주 연한 살구색
    'DiT': '#E2E8F0'            # 아주 연한 은회색
}

fig, ax = plt.subplots()

# 4. 막대 그래프 그리기
for i, model in enumerate(models):
    stages = data[model]
    
    # --- 1) Compute-Bound 그룹 (왼쪽, 묵직한 색상들) ---
    left_c = 0
    for stage, c_val, _ in stages:
        if c_val > 0:
            ax.barh(y_pos[i], c_val, left=left_c, height=0.6, 
                    color=dark_colors[stage], edgecolor='white', linewidth=1.0)
            left_c += c_val
            
    # --- 2) Memory-Bound 그룹 (오른쪽, 가벼운 색상들) ---
    left_m = left_c
    for stage, _, m_val in stages:
        if m_val > 0:
            ax.barh(y_pos[i], m_val, left=left_m, height=0.6, 
                    color=light_colors[stage], edgecolor='white', linewidth=1.0)
            left_m += m_val
            
    # --- 3) 두 그룹 사이의 굵은 경계선 추가 ---
    ax.plot([left_c, left_c], [y_pos[i]-0.35, y_pos[i]+0.35], color='#333333', linewidth=2.5, zorder=5)
    
    # 맨 위 막대(GR00T) 위에 직관적인 그룹 타이틀 추가
    if i == 0:
        ax.text(left_c / 2, y_pos[i] + 0.45, "Compute-Bound", ha='center', va='bottom', 
                fontweight='bold', color='#333333', fontsize=16)
        ax.text(left_c + (left_m - left_c) / 2, y_pos[i] + 0.45, "Memory-Bound", ha='center', va='bottom', 
                fontweight='bold', color='#333333', fontsize=16)

    # --- 4) 각 영역별 그룹화된 총합 퍼센티지 중앙에 텍스트로 표시 ---
    total_compute = left_c
    total_memory = left_m - left_c
    
    # 진한 영역 중앙에는 흰색 글씨로 눈에 띄게
    if total_compute > 0:
        ax.text(total_compute / 2, y_pos[i], f"{total_compute:.1f}%", 
                ha='center', va='center', color='white', fontweight='bold', fontsize=15, zorder=4)
        
    # 연한 영역 중앙에는 검은색 글씨로 선명하게
    if total_memory > 0:
        ax.text(total_compute + (total_memory / 2), y_pos[i], f"{total_memory:.1f}%", 
                ha='center', va='center', color='black', fontweight='bold', fontsize=15, zorder=4)

# 5. 축 및 레이아웃 설정
ax.set_yticks(y_pos)
ax.set_yticklabels(models, fontweight='bold')
ax.set_xlim(0, 100)
ax.set_xlabel("Fraction of Total GPU Time (%)", fontweight='bold')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle='--', alpha=0.4, zorder=0)

# 6. 범례 (Legend) 구성
legend_elements = [
    Patch(facecolor='none', edgecolor='none', label='[ Stages (Dark / Light) ]'),
    Patch(facecolor=dark_colors['ViT'], edgecolor=light_colors['ViT'], linewidth=3, label='ViT'),
    Patch(facecolor=dark_colors['LLM Prefill'], edgecolor=light_colors['LLM Prefill'], linewidth=3, label='LLM Prefill'),
    Patch(facecolor=dark_colors['Action Head'], edgecolor=light_colors['Action Head'], linewidth=3, label='Action Head'),
    Patch(facecolor=dark_colors['VAE'], edgecolor=light_colors['VAE'], linewidth=3, label='VAE'),
    Patch(facecolor=dark_colors['DiT'], edgecolor=light_colors['DiT'], linewidth=3, label='DiT'),
    Patch(facecolor='none', edgecolor='none', label=''), 
    Patch(facecolor='none', edgecolor='none', label='[ Bottleneck ]'),
    Patch(facecolor='#4A5568', label='Compute-Bound'),
    Patch(facecolor='#E2E8F0', edgecolor='gray', label='Memory-Bound')
]

ax.legend(handles=legend_elements, bbox_to_anchor=(1.02, 1), loc='upper left', 
          framealpha=0.9, edgecolor='gray')

# 7. 저장 및 출력
fig.tight_layout()
plt.savefig('memory_compute_breakdown_2.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('memory_compute_breakdown_2.png', format='png', bbox_inches='tight', dpi=300)

plt.show()