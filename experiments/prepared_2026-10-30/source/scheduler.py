import matplotlib.pyplot as plt
import numpy as np

# 设置期刊级别的字体和样式
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 11
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['lines.linewidth'] = 1.5
plt.rcParams['axes.linewidth'] = 1.0

# 三次实验原始数据
data = [
    [72.28, 70.46, 72.07],   # 25%
    [73.06, 72.97, 71.14],   # 50%
    [74.27, 72.28, 72.42],   # 75%
    [72.29, 71.28, 72.77]    # 90%
]
p = [25, 50, 75, 90]
means = [np.mean(d) for d in data]

baseline_fedavg = 65.57
baseline_feddecorr = 71.25

# 使用更专业的配色方案（红绿黄蓝）
color_boxplot = '#4A90E2'      # 蓝色 - 主要数据
color_baseline1 = '#27AE60'     # 绿色 - FedAvg基线
color_baseline2 = '#F39C12'    # 黄色/橙色 - FedDecorr基线
color_best = '#E74C3C'        # 红色 - 最优标注

fig, ax = plt.subplots(figsize=(3.5, 2.8), dpi=300)

# 绘制箱线图
bp = ax.boxplot(data, positions=p, widths=6, patch_artist=True,
                showfliers=False,
                boxprops=dict(facecolor=color_boxplot, edgecolor='#2C3E50',
                            linewidth=1.2, alpha=0.7),
                whiskerprops=dict(color='#2C3E50', linewidth=1.2),
                capprops=dict(color='#2C3E50', linewidth=1.2),
                medianprops=dict(color='#2C3E50', linewidth=2.0))

# 基线水平线 - 使用更清晰的样式
ax.axhline(y=baseline_fedavg, color=color_baseline1, linestyle='--',
          linewidth=1.5, alpha=0.8, zorder=1)
ax.axhline(y=baseline_feddecorr, color=color_baseline2, linestyle='-.',
          linewidth=1.5, alpha=0.8, zorder=1)

# 标注最优组（75%）- 使用绿色
best_idx = np.argmax(means)
best_p = p[best_idx]
best_mean = means[best_idx]
ax.annotate(f'Optimal: {best_mean:.2f}%',
            xy=(best_p, best_mean),
            xytext=(best_p-8, best_mean+1.5),
            arrowprops=dict(arrowstyle='->', color=color_best, lw=1.5),
            fontsize=9, ha='center', color=color_best, weight='bold')

# 坐标轴标签
ax.set_xlabel(r'Threshold $\tau$ (percentile)', fontsize=11, weight='normal')
ax.set_ylabel('Test Accuracy (%)', fontsize=11, weight='normal')
ax.set_xticks(p)
ax.set_xticklabels([f'{x}%' for x in p])
ax.set_xlim(18, 97)
ax.set_ylim(64, 80)

# 网格线 - 更精细的样式
ax.grid(True, linestyle=':', alpha=0.3, linewidth=0.8, color='gray')
ax.set_axisbelow(True)  # 网格线置于底层

# 图例 - 更专业的样式
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor=color_boxplot, edgecolor='#2C3E50',
          label='FedHSCC', alpha=0.7),
    Line2D([0], [0], color=color_baseline1, linestyle='--', linewidth=1.5,
           label=f'FedAvg ({baseline_fedavg}%)'),
    Line2D([0], [0], color=color_baseline2, linestyle='-.', linewidth=1.5,
           label=f'FedDecorr ({baseline_feddecorr}%)')
]
ax.legend(handles=legend_elements, loc='upper left',
         frameon=True, fancybox=False, edgecolor='black',
         framealpha=0.95, fontsize=9)

# 调整布局
plt.tight_layout(pad=0.3)

# 保存高质量图片
plt.savefig('tau_percentile_boxplot.pdf', format='pdf',
           bbox_inches='tight', dpi=300)
plt.savefig('tau_percentile_boxplot.png', format='png',
           bbox_inches='tight', dpi=300)
plt.savefig('tau_percentile_boxplot.eps', format='eps',
           bbox_inches='tight')  # EPS格式常用于期刊投稿

plt.show()