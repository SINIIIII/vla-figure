import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# 1. 논문용 전역 폰트 및 스타일 설정
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 18,
    'axes.labelsize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 18,
    'legend.fontsize': 16,
    'figure.figsize': (15, 8.5) 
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

# 3. 스테이지별 색상 설정 
dark_colors = {
    'ViT': '#DE545E',           
    'LLM Prefill': '#5E85A1',   
    'Action Head': '#9C81B8',   
    'VAE': '#E48268',           
    'DiT': '#BAA25A'            
}

light_colors = {
    'ViT': '#F0AAB0',           
    'LLM Prefill': '#B2C6D5',   
    'Action Head': '#DACEE6',   
    'VAE': '#F3C5B5',           
    'DiT': '#F2ECD5'            
}

fig, ax = plt.subplots()
y_labels_hidden = [] 

# 4. 막대 그래프 그리기
for i, model in enumerate(models):
    stages = data[model]
    
    # --- 1) Compute-Bound 그룹 ---
    left_c = 0
    for stage, c_val, _ in stages:
        if c_val > 0:
            ax.barh(y_pos[i], c_val, left=left_c, height=0.6, 
                    color=dark_colors[stage], edgecolor='white', linewidth=1.0)
            if c_val >= 5.0:
                ax.text(left_c + c_val/2, y_pos[i], f"{c_val:.1f}", 
                        ha='center', va='center', color='white', fontweight='bold', fontsize=17)
            left_c += c_val
            
    # --- 2) Memory-Bound 그룹 ---
    left_m = left_c
    for stage, _, m_val in stages:
        if m_val > 0:
            ax.barh(y_pos[i], m_val, left=left_m, height=0.6, 
                    color=light_colors[stage], edgecolor='white', linewidth=1.0)
            if m_val >= 5.0:
                ax.text(left_m + m_val/2, y_pos[i], f"{m_val:.1f}", 
                        ha='center', va='center', color='black', fontweight='bold', fontsize=17)
            left_m += m_val
            
    # --- 3) 경계선 및 그룹 타이틀 ---
    ax.plot([left_c, left_c], [y_pos[i]-0.35, y_pos[i]+0.35], color='#333333', linewidth=2.5, zorder=5)
    
    if i == 0:
        ax.text(left_c / 2, y_pos[i] + 0.45, "Compute-Bound (C)", ha='center', va='bottom', 
                fontweight='bold', color='#333333', fontsize=18)
        ax.text(left_c + (left_m - left_c) / 2, y_pos[i] + 0.45, "Memory-Bound (M)", ha='center', va='bottom', 
                fontweight='bold', color='#333333', fontsize=18)

    # --- 4) Y축 라벨 커스텀 ---
    total_c = left_c
    total_m = left_m - left_c
    y_labels_hidden.append(f"{model}\n(C: {total_c:.1f}% | M: {total_m:.1f}%)")
    
    ax.text(-0.015, y_pos[i] + 0.15, model, 
            ha='right', va='center', fontweight='bold', fontsize=18, 
            transform=ax.get_yaxis_transform())
    
    ax.text(-0.015, y_pos[i] - 0.17, f"(C: {total_c:.1f}% | M: {total_m:.1f}%)", 
            ha='right', va='center', fontweight='bold', fontsize=17, 
            transform=ax.get_yaxis_transform())

# 5. 축 및 레이아웃 설정
ax.set_yticks(y_pos)
ax.set_yticklabels(y_labels_hidden, color='none') 
ax.set_xlim(0, 100)
ax.set_xlabel("Fraction of Total GPU Time (%)", fontweight='bold', labelpad=10)

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(axis='x', linestyle='--', alpha=0.4, zorder=0)

# 6. 범례 (Legend) 행(Row) 단위 배열
empty = Patch(facecolor='none', edgecolor='none', label='')

legend_elements = [
    # 💡 1열 헤더 (반드시 라벨 텍스트가 있어야 정상적인 공간이 확보됩니다!)
    Patch(facecolor='none', edgecolor='none', label='[ Stage ]'),
    Patch(facecolor=dark_colors['ViT'], label='ViT'),
    Patch(facecolor=dark_colors['LLM Prefill'], label='LLM Prefill'),
    Patch(facecolor=dark_colors['Action Head'], label='Action Head'),
    Patch(facecolor=dark_colors['VAE'], label='VAE'),
    Patch(facecolor=dark_colors['DiT'], label='DiT'),
    
    # 💡 2열 헤더
    Patch(facecolor='none', edgecolor='none', label='[ Bottleneck ]'),
    empty, 
    Patch(facecolor='#CCCCCC', label='Memory-Bound (Light)'), 
    Patch(facecolor='#666666', label='Compute-Bound (Dark)'), 
    empty, empty  
]

leg = ax.legend(handles=legend_elements, loc='upper center', 
                bbox_to_anchor=(0.5, -0.16), ncol=6, 
                framealpha=0.9, edgecolor='gray', columnspacing=1.5)


# 💡 핵심 해결책: 텍스트 상자 꼼수 없이, 범례 내부를 직접 조작합니다.
for handle, text in zip(leg.legend_handles, leg.get_texts()):
    if text.get_text() in ['[ Stage ]']:
        handle.set_visible(False)            # 1. 앞에 있는 투명 색상 네모 박스를 렌더링에서 제외합니다.
        text.set_position((-170, 0))          # 2. 비어버린 네모 박스 공간(-42pt)만큼 글자를 왼쪽으로 쭉 당깁니다.
        text.set_fontweight('bold')          # 3. 글자를 굵게
        text.set_color('black')              # 4. 흐려지지 않게 선명한 검은색 고정
    elif text.get_text() in ['[ Bottleneck ]']:
        handle.set_visible(False)            # 1. 앞에 있는 투명 색상 네모 박스를 렌더링에서 제외합니다.
        #text.set_position((-42, 0))          # 2. 비어버린 네모 박스 공간(-42pt)만큼 글자를 왼쪽으로 쭉 당깁니다.
        text.set_fontweight('bold')          # 3. 글자를 굵게
        text.set_color('black')  

# 7. 저장 및 출력
fig.tight_layout()
plt.savefig('memory_compute_breakdown_refined.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('memory_compute_breakdown_refined.png', format='png', bbox_inches='tight', dpi=300)

plt.show()