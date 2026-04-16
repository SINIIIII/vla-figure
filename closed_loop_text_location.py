import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as ticker
import matplotlib.patheffects as pe

plt.rcParams['font.family'] = 'DejaVu Sans'

# 1. LIBERO-10 데이터 세트 (결측치는 0으로 채움)
data_libero_10 = {
    'RTX4090': {
        'Cosmos-Policy': {'sr': [91.0, 84.0, 52.7], 'time': [92, 52, 37], 'energy': [524, 934, 2649]},
        'GR00T': {'sr': [83.3, 75.0, 45.7], 'time': [27, 16, 9], 'energy': [99, 132, 173]},
        r'π$_{\mathbf{0.5}}$': {'sr': [97.7, 93.0, 82.7], 'time': [54, 20, 15], 'energy': [222, 286, 431]},
        'OpenVLA-OFT': {'sr': [95.0, 87.3, 75.0], 'time': [59, 32, 18], 'energy': [283, 326, 638]}
    },
    'Thor': {
        'Cosmos-Policy': {'sr': [90.7, 84.5, 0], 'time': [223, 122, 0], 'energy': [668, 767, 0]},
        'GR00T': {'sr': [80.7, 79.7, 48.3], 'time': [39, 22, 13], 'energy': [17, 21, 37]},
        r'π$_{\mathbf{0.5}}$': {'sr': [97.3, 85.7, 83.7], 'time': [81, 33, 21], 'energy': [53, 69, 109]},
        'OpenVLA-OFT': {'sr': [94.0, 87.7, 89.0], 'time': [136, 74, 38], 'energy': [162, 181, 224]}
    },
    'Orin': {
        'Cosmos-Policy': None,
        'GR00T': {'sr': [85.0, 60.7, 26.0], 'time': [46, 29, 16], 'energy': [33, 42, 66]},
        r'π$_{\mathbf{0.5}}$': {'sr': [96.0, 85.7, 82.3], 'time': [189, 73, 51], 'energy': [178, 207, 291]},
        'OpenVLA-OFT': {'sr': [95.0, 90.3, 74.7], 'time': [213, 116, 65], 'energy': [312, 343, 483]}
    }
}
data_libero_spatial = {
    'RTX4090': {
        'Cosmos-Policy': {'sr': [89.0, 61.7, 12.3], 'time': [43, 28, 30], 'energy': [224, 486, 2121]},
        'GR00T': {'sr': [94.3, 73.0, 45.3], 'time': [12, 9, 7], 'energy': [48, 69, 107]},
        r'π$_{\mathbf{0.5}}$': {'sr': [98.7, 96.0, 82.3], 'time': [23, 10, 8], 'energy': [94, 142, 229]},
        'OpenVLA-OFT': {'sr': [96.0, 86.3, 66.3], 'time': [25, 15, 9], 'energy': [118, 153, 289]}
    },
    'Thor': {
        'Cosmos-Policy': {'sr': [0, 0, 0], 'time': [0, 0, 0], 'energy': [0, 0, 0]},
        'GR00T': {'sr': [91.7, 80.7, 43.0], 'time': [18, 11, 10], 'energy': [8, 11, 28]},
        r'π$_{\mathbf{0.5}}$': {'sr': [98.0, 91.7, 77.3], 'time': [34, 19, 14], 'energy': [22, 39, 68]},
        'OpenVLA-OFT': {'sr': [96.7, 87.0, 80.3], 'time': [59, 34, 18], 'energy': [72, 83, 105]}
    },
    'Orin': {
        'Cosmos-Policy': None,
        'GR00T': {'sr': [96.0, 60.0, 20.3], 'time': [22, 18, 14], 'energy': [16, 27, 54]},
        r'π$_{\mathbf{0.5}}$': {'sr': [99.3, 89.7, 82.7], 'time': [79, 40, 30], 'energy': [76, 115, 171]},
        'OpenVLA-OFT': {'sr': [96.0, 87.3, 68.3], 'time': [91, 52, 36], 'energy': [135, 157, 266]}
    }
}



# data_libero_10 = {
#     'RTX4090': {
#         'Cosmos-Policy': {'sr': [91.0, 84.0, 52.7], 'time': [70, 40, 27], 'energy': [524, 934, 1185]},
#         'GR00T': {'sr': [83.3, 75.0, 45.7], 'time': [28, 16, 10], 'energy': [27, 35, 48]},
#         r'π$_{\mathbf{0.5}}$': {'sr': [97.7, 93.0, 82.7], 'time': [50, 20, 14], 'energy': [222, 260, 431]},
#         'OpenVLA-OFT': {'sr': [95.0, 87.3, 75.0], 'time': [56, 31, 18], 'energy': [283, 326, 448]}
#     },
#     'Thor': {
#         'Cosmos-Policy': {'sr': [93.5, 0, 0], 'time': [210, 0, 0], 'energy': [630, 0, 0]},
#         'GR00T': {'sr': [80.7, 79.7, 48.3], 'time': [40, 22, 12], 'energy': [17, 27, 23]},
#         r'π$_{\mathbf{0.5}}$': {'sr': [97.3, 85.7, 83.7], 'time': [84, 35, 23], 'energy': [53, 69, 109]},
#         'OpenVLA-OFT': {'sr': [94.0, 87.7, 57.0], 'time': [140, 78, 43], 'energy': [162, 181, 246]}
#     },
#     'Orin': {
#         'Cosmos-Policy': None, 
#         'GR00T': {'sr': [85.0, 60.9, 0], 'time': [42, 29, 0], 'energy': [31, 42, 0]},
#         r'π$_{\mathbf{0.5}}$': {'sr': [96.0, 85.7, 82.3], 'time': [175, 73, 49], 'energy': [178, 207, 291]},
#         'OpenVLA-OFT': {'sr': [95.0, 90.3, 74.7], 'time': [208, 115, 66], 'energy': [312, 345, 403]}
#     }
# }

# # 2. LIBERO-Spatial 데이터 세트 (결측치는 0으로 채움)
# data_libero_spatial = {
#     'RTX4090': {
#         'Cosmos-Policy': {'sr': [61.7, 12.3, 0], 'time': [28, 30, 0], 'energy': [106, 486, 0]},
#         'GR00T': {'sr': [94.3, 73.0, 45.3], 'time': [12.3, 8.6, 6.5], 'energy': [21, 30, 37]},
#         r'π$_{\mathbf{0.5}}$': {'sr': [98.7, 96.0, 82.3], 'time': [21, 10, 8], 'energy': [94, 105, 229]},
#         'OpenVLA-OFT': {'sr': [96.0, 86.3, 66.3], 'time': [24, 14, 8], 'energy': [118, 153, 289]}
#     },
#     'Thor': {
#         'Cosmos-Policy': {'sr': [0, 0, 0], 'time': [0, 0, 0], 'energy': [0, 0, 0]},
#         'GR00T': {'sr': [91.7, 80.7, 43.0], 'time': [17.5, 11, 10], 'energy': [12, 17, 42]},
#         r'π$_{\mathbf{0.5}}$': {'sr': [98.0, 91.7, 77.3], 'time': [35, 19, 14], 'energy': [22, 39, 68]},
#         'OpenVLA-OFT': {'sr': [96.7, 87.0, 80.3], 'time': [56, 32, 16], 'energy': [72, 105, 166]}
#     },
#     'Orin': {
#         'Cosmos-Policy': None, 
#         'GR00T': {'sr': [0, 0, 0], 'time': [0, 0, 0], 'energy': [0, 0, 0]},
#         r'π$_{\mathbf{0.5}}$': {'sr': [99.3, 89.7, 82.7], 'time': [70, 35, 26], 'energy': [76, 110, 171]},
#         'OpenVLA-OFT': {'sr': [96.0, 87.3, 65.5], 'time': [84, 48, 35], 'energy': [135, 157, 284]}
#     }
# }

# 기본 설정 및 축, 색상 지정
cols = ['GR00T', r'π$_{\mathbf{0.5}}$', 'OpenVLA-OFT', 'Cosmos-Policy']
rows = ['RTX4090', 'Thor', 'Orin']
x = np.arange(3)
xticks_labels = ['10%', '25%', '50%']
width = 0.35  

color_sr = "#3676dd"      
color_time = "#e9504b"    #df716e
color_energy_l10 = "#f4e1c5"   
color_energy_lspa = "#d8b281"  
color_energy_txt = '#a68a68'   

# color_sr = '#4c72b0'      
# color_time = "#a85560" 
# color_energy_l10 = "#f4e1c5"   
# color_energy_lspa = '#d4c4af'  
# color_energy_txt = '#a68a68'  

# [추가된 부분] 겹치는 숫자들을 수동으로 지정 (막대 아래로 내릴 타겟들)
# 형식: (행 이름, 열 이름, 데이터 종류('l10' or 'lspa'), 위치 인덱스(0: 10%, 1: 25%, 2: 50%))
manual_adjustments = {
    ('RTX4090', 'GR00T', 'lspa', 0),           # 값 21
    ('RTX4090', 'GR00T', 'l10', 1),            # 값 35
    ('RTX4090', 'GR00T', 'lspa', 1),           # 값 30
    ('RTX4090', r'π$_{\mathbf{0.5}}$', 'l10', 1),     # 값 260
    ('RTX4090', 'OpenVLA-OFT', 'l10', 1),      # 값 326
    ('RTX4090', 'OpenVLA-OFT', 'lspa', 1),     # 값 153
    ('RTX4090', 'Cosmos-Policy', 'l10', 1),    # 값 934
    ('RTX4090', 'Cosmos-Policy', 'lspa', 1),   # 값 486
    ('RTX4090', 'Cosmos-Policy', 'l10', 2),    # 값 1185
    ('Thor', r'π$_{\mathbf{0.5}}$', 'l10', 1),        # 값 69
    ('Thor', 'OpenVLA-OFT', 'l10', 1),         # 값 181
    ('Thor', 'OpenVLA-OFT', 'l10', 2),         # 값 246  
    ('Orin', r'π$_{\mathbf{0.5}}$', 'l10', 1),         # 값 207
    ('Orin', 'OpenVLA-OFT', 'lspa', 0)         # 값 135
}

fig, axes = plt.subplots(3, 4, figsize=(26, 10.5))

for i, row in enumerate(rows):
    for j, col in enumerate(cols):
        ax1 = axes[i, j]
        
        d10 = data_libero_10[row][col]
        dspa = data_libero_spatial[row][col]
        
        if d10 is None and dspa is None:
            ax1.axis('off')
            ax1.text(0.5, 0.5, '', ha='center', va='center', color='gray', style='italic', fontsize=16)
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
        ax2.set_zorder(4)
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
        max_e_limit = max_e * 2.0
        ax3.set_ylim(0, max_e_limit) 

        ax2.plot(x, t10, marker='o', color=color_time, lw=2, markersize=6)
        ax2.plot(x, tspa, marker='^', color=color_time, lw=2, markersize=6, linestyle='--')
        
        max_t = max(max(t10), max(tspa))
        max_t = max_t if max_t > 0 else 100
        max_t_limit = max_t * 1.5
        ax2.set_ylim(0, max_t_limit)

        ax2.yaxis.set_major_locator(ticker.MaxNLocator(5))
        if (row == 'Thor' and col == 'Cosmos-Policy') or (row == 'Orin' and col == 'OpenVLA-OFT'):
            ax2.set_ylim(0, 320)
            ax2.set_yticks([0, 80, 160, 240, 320])
        if (row == 'RTX4090' and col == r'π$_{\mathbf{0.5}}$'):
            ax2.set_ylim(0,60)
            ax2.set_yticks([0, 15, 30, 45, 60])

        ax2.spines['top'].set_visible(False)
        ax2.spines['left'].set_visible(False)
        ax2.spines['bottom'].set_visible(False)
        ax2.tick_params(axis='y', colors=color_time, labelsize=16)
        
        ax1.plot(x, sr10, marker='o', color=color_sr, lw=2, markersize=6)
        ax1.plot(x, srspa, marker='^', color=color_sr, lw=2, markersize=6, linestyle='--')
        
        ax1.set_ylim(0, 105)
        ax1.set_yticks([0, 25, 50, 75, 100])
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.tick_params(axis='y', colors=color_sr, labelsize=16)
        
        # [수정된 부분] 수동 지정 리스트를 기반으로 텍스트 위치 개별 조정
        for k in range(3):
            # LIBERO-10 막대 텍스트 위치 조정
            if (row, col, 'l10', k) in manual_adjustments:
                y_pos_10 = e10[k] - (max_e_limit * 0.02)
                va_10 = 'top'  # 막대 안쪽으로 내림
            else:
                y_pos_10 = e10[k] + (max_e_limit * 0.02)
                va_10 = 'bottom'  # 기본: 막대 위로 올림
                
            #ax3.text(x_l10[k], y_pos_10, f'{e10[k]:.0f}', color=color_energy_txt, ha='center', va=va_10, fontsize=14, fontweight='bold')
            txt_10 = ax3.text(x_l10[k], y_pos_10, f'{e10[k]:.0f}', color=color_energy_txt, ha='center', va=va_10, fontsize=15, fontweight='bold')
            # 텍스트에 흰색 테두리 추가 (linewidth로 두께 조절 가능)
            txt_10.set_path_effects([pe.withStroke(linewidth=3, foreground='white')])


            # LIBERO-Spatial 막대 텍스트 위치 조정
            if (row, col, 'lspa', k) in manual_adjustments:
                y_pos_spa = espa[k] - (max_e_limit * 0.02)
                va_spa = 'top' # 막대 안쪽으로 내림
            else:
                y_pos_spa = espa[k] + (max_e_limit * 0.02)
                va_spa = 'bottom' # 기본: 막대 위로 올림
                
            #ax3.text(x_lspa[k], y_pos_spa, f'{espa[k]:.0f}', color=color_energy_txt, ha='center', va=va_spa, fontsize=14, fontweight='bold')
            txt_spa = ax3.text(x_lspa[k], y_pos_spa, f'{espa[k]:.0f}', color=color_energy_txt, ha='center', va=va_spa, fontsize=15, fontweight='bold')
            # 텍스트에 흰색 테두리 추가
            txt_spa.set_path_effects([pe.withStroke(linewidth=3, foreground='white')])


        ax1.set_xticks(x)
        
        if i == 2 and j > 0:
            ax1.set_xticklabels(xticks_labels, color='#555555', fontsize=16)
        elif i == 2 and j == 0:
            ax1.set_xticklabels(xticks_labels, color='#555555', fontsize=16)
        else:
            ax1.set_xticklabels(xticks_labels, color='#555555', fontsize=16)

        if j == 0:
            ax1.annotate(row, xy=(-0.22, 0.5), xycoords='axes fraction', rotation=90, 
                         ha='center', va='center', fontsize=22, fontweight='bold')
        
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

fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.01), frameon=False, fontsize=18)

plt.subplots_adjust(wspace=0.24, hspace=0.2, bottom=0.15, left=0.08, right=0.92)

fig.text(0.054, 0.5, 'Success Rate (%)', va='center', ha='center', rotation='vertical', color=color_sr, fontsize=22)
fig.text(0.945, 0.5, 'Time (s)', va='center', ha='center', rotation=-90, color=color_time, fontsize=22)
fig.text(0.5, 0.10, 'Overlap Ratio (%)', va='center', ha='center', color='black', fontsize=22)

plt.savefig('closed_loop.pdf', format='pdf', bbox_inches='tight', dpi=300)
plt.savefig('closed_loop.png', format='png', bbox_inches='tight', dpi=300)
plt.show()