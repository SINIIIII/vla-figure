import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# 1. 데이터 준비
data = {
    'platform': ['Orin', 'Orin', 'Orin', 'Orin', 'Orin', 'Orin', 'Orin',
                 'Thor', 'Thor', 'Thor', 'Thor', 'Thor', 'Thor', 'Thor'],
    'model': ['GR00T N1.6', 'GR00T N1.6', 'pi0.5', 'pi0.5', 'OpenVLA-OFT', 'Cosmos-Policy', 'Cosmos-Policy',
              'GR00T N1.6', 'GR00T N1.6', 'pi0.5', 'pi0.5', 'OpenVLA-OFT', 'Cosmos-Policy', 'Cosmos-Policy'],
    'stage_label': ['Backbone', 'Action Head', 'Backbone', 'Action Head', 'Backbone', 'VAE Encoder', 'DiT Sampler',
                    'Backbone', 'Action Head', 'Backbone', 'Action Head', 'Backbone', 'VAE Encoder', 'DiT Sampler'],
    'roofline_prediction': ['compute-bound', 'memory-bound', 'compute-bound', 'memory-bound', 'compute-bound', 'compute-bound', 'compute-bound',
                            'compute-bound', 'memory-bound', 'compute-bound', 'memory-bound', 'compute-bound', 'compute-bound', 'compute-bound'],
    'gpu_emc_ratio': [1.0349, 0.8059, 1.6711, 0.8316, 1.1477, 1.3028, 1.3024,
                      0.4398, 0.3012, 0.3678, 0.3325, 0.2730, 0.5042, 0.5899]
}
df = pd.DataFrame(data)
df['full_label'] = df['model'] + "\n(" + df['stage_label'] + ")"

colors = {'compute-bound': '#2b66ff', 'memory-bound': '#d62728'}

# 2. 그래프 설정
fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
fig.patch.set_facecolor('white')

platforms = ['Orin', 'Thor']
for i, platform in enumerate(platforms):
    ax = axes[i]
    subset = df[df['platform'] == platform].reset_index(drop=True)

    for idx, row in subset.iterrows():
        ax.plot(row['gpu_emc_ratio'], idx, marker='o', markersize=11,
                color=colors[row['roofline_prediction']], linestyle='', zorder=3)

    ax.set_title(platform, fontweight='bold', fontsize=36, pad=35) # 텍스트 공간 확보를 위해 패딩 증가
    ax.set_xlabel('GPU/EMC ratio', labelpad=8, fontsize=30)
    
    if i == 0:
        ax.set_ylabel('Stage', labelpad=8, fontsize=30)
    
    # 1.0 중앙 정렬 및 축 범위
    ax.set_xlim(0.2, 1.8)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8])
    ax.axvline(1.0, color='#8f9ba6', linestyle=':', linewidth=1.5, zorder=1)
    ax.tick_params(labelsize=24)

    # --- 핵심 수정 부분: 민감도 텍스트 추가 ---
    # y축의 최대값 부근에 텍스트 배치
    y_top = len(subset) - 0.2
    ax.text(0.95, 6.4, 'EMC-sensitive', ha='right', va='bottom', #← →
            fontsize=24, fontweight='bold', color='#555555') 
    ax.text(1.05, 6.4, 'GPU-sensitive', ha='left', va='bottom', 
            fontsize=24, fontweight='bold', color='#555555')

    ax.set_facecolor('white')
    ax.grid(True, linestyle='--', alpha=0.3, color='#cbd5e1', zorder=0)

# 3. 범례 설정
legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Compute-bound',
           markerfacecolor='#2b66ff', markersize=14),
    Line2D([0], [0], marker='o', color='w', label='Memory-bound',
           markerfacecolor='#d62728', markersize=14)
]
fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.1),
           ncol=2, fontsize=28, frameon=True)

plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.savefig('fig8.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('fig8.png', format='png', bbox_inches='tight', dpi=300)
plt.show()