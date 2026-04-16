import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.ticker as ticker
from matplotlib.transforms import Bbox

# 1. 데이터 세트 (기존과 동일)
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

color_sr = "#cd4185"; color_time = "#317ac9"
color_energy_l10 = "#f2dec0"; color_energy_lspa = "#d9a765"
dark_sr = "#cd4185"; dark_time = "#317ac9"

# [수정] 전체 Figure 사이즈 확대 (기존 26x11 -> 32x16)
fig, axes = plt.subplots(3, 4, figsize=(32, 16))

for i, row in enumerate(rows):
    for j, col in enumerate(cols):
        ax1 = axes[i, j]
        d10 = data_libero_10[row][col]
        dspa = data_libero_spatial[row][col]
        
        if d10 is None and dspa is None:
            ax1.axis('off')
            continue
            
        sr10 = d10['sr'] if d10 else [0,0,0]; t10 = d10['time'] if d10 else [0,0,0]; e10 = d10['energy'] if d10 else [0,0,0]
        srspa = dspa['sr'] if dspa else [0,0,0]; tspa = dspa['time'] if dspa else [0,0,0]; espa = dspa['energy'] if dspa else [0,0,0]

        ax2 = ax1.twinx(); ax3 = ax1.twinx()
        ax1.set_zorder(3); ax2.set_zorder(4); ax3.set_zorder(1)
        ax1.patch.set_visible(False); ax2.patch.set_visible(False)

        ax3.bar(x - width/2, e10, width=width, color=color_energy_l10)
        ax3.bar(x + width/2, espa, width=width, color=color_energy_lspa)
        ax3.axis('off')
        ax3.set_ylim(0, max(max(e10+espa), 100) * 2.0)

        ax2.plot(x, t10, marker='o', color=color_time, lw=4, markersize=8)
        ax2.plot(x, tspa, marker='^', color=color_time, lw=4, markersize=8, linestyle='--')
        ax2.set_ylim(0, max(max(t10+tspa), 100) * 1.5)
        ax2.yaxis.set_major_locator(ticker.MaxNLocator(5))
        ax2.spines['right'].set_color(dark_time)
        ax2.tick_params(axis='y', colors=dark_time, labelsize=18)

        ax1.plot(x, sr10, marker='o', color=color_sr, lw=4, markersize=8)
        ax1.plot(x, srspa, marker='^', color=color_sr, lw=4, markersize=8, linestyle='--')
        ax1.set_ylim(0, 105); ax1.set_yticks([0, 20, 40, 60, 80, 100])
        ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)
        ax1.spines['left'].set_color(dark_sr)
        ax1.tick_params(axis='y', colors=dark_sr, labelsize=18)
        ax1.set_xticks(x)
        ax1.set_xticklabels(xticks_labels, color='#555555', fontsize=18)

        # 전체 그래프용 라벨 (저장 시에는 제외할 예정)
        if j == 0:
            row_ann = ax1.annotate(row, xy=(-0.25, 0.5), xycoords='axes fraction', rotation=90, 
                                   ha='center', va='center', fontsize=24, fontweight='bold')
        if i == 0:
            title_obj = ax1.set_title(col, fontsize=26, fontweight='bold', pad=25)

        # -------------------------------------------------------
        # [수정] 개별 Subplot 저장 (Title, Label 제외 오직 Plot과 Ticks만)
        # -------------------------------------------------------
        # 잠시 제목과 라벨 숨기기
        if i == 0: title_obj.set_visible(False)
        if j == 0: row_ann.set_visible(False)
        
        fig.canvas.draw()
        
        # 틱과 그래프 내용만 포함하는 Bbox 계산
        # ax1.xaxis.get_tightbbox 등을 활용해 라벨을 제외한 순수 축 영역만 가져옵니다.
        bbox_list = [
            ax1.get_tightbbox(fig.canvas.get_renderer()), # 왼쪽 축+그래프
            ax2.get_tightbbox(fig.canvas.get_renderer())  # 오른쪽 축
        ]
        full_bbox = Bbox.union(bbox_list)
        extent = full_bbox.transformed(fig.dpi_scale_trans.inverted())
        
        # 파일 저장
        clean_name = col.replace(r'$\mathbf{0.5}$', '0.5').replace(' ', '_')
        fname = f"pure_plot_{row}_{clean_name}"
        fig.savefig(f"{fname}.png", bbox_inches=extent, dpi=300, transparent=True)
        fig.savefig(f"{fname}.pdf", bbox_inches=extent, transparent=True)
        
        # 다시 제목과 라벨 보이기 (전체 figure 유지용)
        if i == 0: title_obj.set_visible(True)
        if j == 0: row_ann.set_visible(True)
        # -------------------------------------------------------

# 범례 및 전체 레이아웃
legend_elements = [
    Line2D([0], [0], color=color_sr, marker='o', lw=2, label='Success Rate (%) - LIBERO-10'),
    Line2D([0], [0], color=color_sr, marker='o', lw=2, linestyle='--', label='Success Rate (%) - LIBERO-Spatial'),
    Line2D([0], [0], color=color_time, marker='^', lw=2, label='Avg. Time (s) - LIBERO-10'),
    Line2D([0], [0], color=color_time, marker='^', lw=2, linestyle='--', label='Avg. Time (s) - LIBERO-Spatial'),
    Patch(facecolor=color_energy_l10, label='Avg. Energy (J) - LIBERO-10'),
    Patch(facecolor=color_energy_lspa, label='Avg. Energy (J) - LIBERO-Spatial')
]

fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, 0.01), frameon=False, fontsize=20)

# [수정] subplot 간격 확대 (wspace, hspace 증가)
plt.subplots_adjust(wspace=0.45, hspace=0.5, bottom=0.15, left=0.1, right=0.9)

fig.text(0.04, 0.5, 'Success Rate (%)', va='center', ha='center', rotation='vertical', color=dark_sr, fontsize=26, fontweight='bold')
fig.text(0.96, 0.5, 'Time (s)', va='center', ha='center', rotation=-90, color=dark_time, fontsize=26, fontweight='bold')
fig.text(0.5, 0.1, 'Overlap', va='center', ha='center', color='black', fontsize=26, fontweight='bold')

# plt.savefig('closed_loop_wide.pdf', format='pdf', bbox_inches='tight', dpi=300)
# plt.show()