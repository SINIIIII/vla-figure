import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as ticker

# 1. LIBERO-10 데이터 세트
data_libero_10 = {
    'RTX4090': {
        'Cosmos-Policy': {'sr': [91.0, 84.0, 52.7], 'time': [70, 40, 27], 'energy': [524, 934, 1185]},
        'GR00T': {'sr': [83.3, 75.0, 45.7], 'time': [28, 16, 10], 'energy': [27, 35, 48]},
        r'π$_{\mathbf{0.5}}$': {'sr': [97.7, 93.0, 82.7], 'time': [50, 20, 14], 'energy': [222, 260, 431]},
        'OpenVLA-OFT': {'sr': [95.0, 87.3, 75.0], 'time': [56, 31, 18], 'energy': [283, 326, 448]}
    },
    'Thor': {
        'Cosmos-Policy': {'sr': [93.5, 0, 0], 'time': [210, 0, 0], 'energy': [630, 0, 0]},
        'GR00T': {'sr': [80.7, 79.7, 48.3], 'time': [40, 22, 12], 'energy': [17, 27, 23]},
        r'π$_{\mathbf{0.5}}$': {'sr': [97.3, 85.7, 83.7], 'time': [84, 35, 23], 'energy': [53, 69, 109]},
        'OpenVLA-OFT': {'sr': [94.0, 87.7, 57.0], 'time': [140, 78, 43], 'energy': [162, 181, 246]}
    },
    'Orin': {
        'Cosmos-Policy': None,
        'GR00T': {'sr': [85.0, 60.9, 0], 'time': [42, 29, 0], 'energy': [31, 42, 0]},
        r'π$_{\mathbf{0.5}}$': {'sr': [96.0, 85.7, 82.3], 'time': [175, 73, 49], 'energy': [178, 207, 291]},
        'OpenVLA-OFT': {'sr': [95.0, 90.3, 74.7], 'time': [208, 115, 66], 'energy': [312, 345, 403]}
    }
}

# 2. LIBERO-Spatial 데이터 세트
data_libero_spatial = {
    'RTX4090': {
        'Cosmos-Policy': {'sr': [61.7, 12.3, 0], 'time': [28, 30, 0], 'energy': [106, 486, 0]},
        'GR00T': {'sr': [94.3, 73.0, 45.3], 'time': [12.3, 8.6, 6.5], 'energy': [21, 30, 37]},
        r'π$_{\mathbf{0.5}}$': {'sr': [98.7, 96.0, 82.3], 'time': [21, 10, 8], 'energy': [94, 105, 229]},
        'OpenVLA-OFT': {'sr': [96.0, 86.3, 66.3], 'time': [24, 14, 8], 'energy': [118, 153, 289]}
    },
    'Thor': {
        'Cosmos-Policy': {'sr': [0, 0, 0], 'time': [0, 0, 0], 'energy': [0, 0, 0]},
        'GR00T': {'sr': [91.7, 80.7, 43.0], 'time': [17.5, 11, 10], 'energy': [12, 17, 42]},
        r'π$_{\mathbf{0.5}}$': {'sr': [98.0, 91.7, 77.3], 'time': [35, 19, 14], 'energy': [22, 39, 68]},
        'OpenVLA-OFT': {'sr': [96.7, 87.0, 80.3], 'time': [56, 32, 16], 'energy': [72, 105, 166]}
    },
    'Orin': {
        'Cosmos-Policy': None,
        'GR00T': {'sr': [0, 0, 0], 'time': [0, 0, 0], 'energy': [0, 0, 0]},
        r'π$_{\mathbf{0.5}}$': {'sr': [99.3, 89.7, 82.7], 'time': [70, 35, 26], 'energy': [76, 110, 171]},
        'OpenVLA-OFT': {'sr': [96.0, 87.3, 65.5], 'time': [84, 48, 35], 'energy': [135, 157, 284]}
    }
}

cols = ['GR00T', r'π$_{\mathbf{0.5}}$', 'OpenVLA-OFT', 'Cosmos-Policy']
rows = ['RTX4090', 'Thor', 'Orin']
x = np.arange(3)
xticks_labels = ['10%', '25%', '50%']
width = 0.28  

# 그래프 라인 색상은 기존 유지
color_sr = "#cd4185"      
color_time = "#317ac9" 
color_energy_l10 = "#f2dec0"   
color_energy_lspa = "#d9a765"   


dark_sr = "#cd4185"    
dark_time = "#317ac9"  

# color_sr = '#e085b1'      
# color_time = "#6ba2de" 

# # Tick 및 축 라벨에 사용할 짙은 색상
# dark_sr = "#d66199"    
# dark_time = "#6199d6"  

fig, axes = plt.subplots(3, 4, figsize=(26, 11))

for i, row in enumerate(rows):
    for j, col in enumerate(cols):
        ax1 = axes[i, j]
        
        d10 = data_libero_10[row][col]
        dspa = data_libero_spatial[row][col]
        
        if d10 is None and dspa is None:
            ax1.axis('off')
            if j == 0:
                ax1.annotate(row, xy=(-0.22, 0.5), xycoords='axes fraction', rotation=90, 
                             ha='center', va='center', fontsize=20, fontweight='bold')
            continue
            
        sr10 = d10['sr'] if d10 else [0,0,0]
        t10 = d10['time'] if d10 else [0,0,0]
        e10 = d10['energy'] if d10 else [0,0,0]
        
        srspa = dspa['sr'] if dspa else [0,0,0]
        tspa = dspa['time'] if dspa else [0,0,0]
        espa = dspa['energy'] if dspa else [0,0,0]

        ax2 = ax1.twinx()
        ax3 = ax1.twinx()

        ax1.set_zorder(3)
        ax2.set_zorder(3)
        ax3.set_zorder(1)
        ax1.patch.set_visible(False)
        ax2.patch.set_visible(False)

        x_l10 = x - width/2
        x_lspa = x + width/2

        ax3.bar(x_l10, e10, width=width, color=color_energy_l10)
        ax3.bar(x_lspa, espa, width=width, color=color_energy_lspa)
        ax3.axis('off')
        max_e = max(max(e10), max(espa))
        max_e = max_e if max_e > 0 else 100
        ax3.set_ylim(0, max_e * 2.0) 

        # Time 데이터 플롯 (기존 연한 색상 유지)
        ax2.plot(x, t10, marker='o', color=color_time, lw=3, markersize=6)
        ax2.plot(x, tspa, marker='^', color=color_time, lw=3, markersize=6, linestyle='--')
        
        max_t = max(max(t10), max(tspa))
        max_t = max_t if max_t > 0 else 100
        ax2.set_ylim(0, max_t * 1.5)
        ax2.yaxis.set_major_locator(ticker.MaxNLocator(5))
        
        # [수정] 오른쪽 Time 축 색상 변경 (dark_time)
        ax2.spines['right'].set_color(dark_time)
        ax2.tick_params(axis='y', colors=dark_time, labelsize=16)

        # SR 데이터 플롯 (기존 연한 색상 유지)
        ax1.plot(x, sr10, marker='o', color=color_sr, lw=3, markersize=6)
        ax1.plot(x, srspa, marker='^', color=color_sr, lw=3, markersize=6, linestyle='--')
        ax1.set_ylim(0, 105)
        ax1.set_yticks([0, 20, 40, 60, 80, 100])
        
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # [수정] 왼쪽 SR 축 색상 변경 (dark_sr)
        ax1.spines['left'].set_color(dark_sr)
        ax1.tick_params(axis='y', colors=dark_sr, labelsize=16)

        ax1.set_xticks(x)
        ax1.set_xticklabels(xticks_labels, color='#555555', fontsize=16) 

        if j == 0:
            ax1.annotate(row, xy=(-0.22, 0.5), xycoords='axes fraction', rotation=90, 
                         ha='center', va='center', fontsize=20, fontweight='bold')
        
        if i == 0:
            ax1.set_title(col, fontsize=22, fontweight='bold', pad=20)

legend_elements = [
    Line2D([0], [0], color=color_sr, marker='o', lw=2, label='Success Rate (%) - LIBERO-10'),
    Line2D([0], [0], color=color_sr, marker='o', lw=2, linestyle='--', label='Success Rate (%) - LIBERO-Spatial'),
    Line2D([0], [0], color=color_time, marker='^', lw=2, label='Avg. Time (s) - LIBERO-10'),
    Line2D([0], [0], color=color_time, marker='^', lw=2, linestyle='--', label='Avg. Time (s) - LIBERO-Spatial'),
    Patch(facecolor=color_energy_l10, label='Avg. Energy (J) - LIBERO-10'),
    Patch(facecolor=color_energy_lspa, label='Avg. Energy (J) - LIBERO-Spatial')
]

fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.01), frameon=False, fontsize=18)

plt.subplots_adjust(wspace=0.22, hspace=0.2, bottom=0.15, left=0.08, right=0.92)

# [수정] 전체 축 제목 색상도 짙은 색으로 통일
fig.text(0.057, 0.5, 'Success Rate (%)', va='center', ha='center', rotation='vertical', color=dark_sr, fontsize=22, fontweight='bold')
fig.text(0.945, 0.5, 'Time (s)', va='center', ha='center', rotation=-90, color=dark_time, fontsize=22, fontweight='bold')
fig.text(0.5, 0.12, 'Overlap', va='center', ha='center', color='black', fontsize=22, fontweight='bold')

plt.savefig('closed_loop.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('closed_loop.png', format='png', bbox_inches='tight', dpi=300)
plt.show()