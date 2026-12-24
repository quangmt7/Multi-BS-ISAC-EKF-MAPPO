import matplotlib.pyplot as plt

labels = ['MAPPO', 'Hierarchical\nMulti-BWP', 'Hierarchical\nSingle-BWP']

def plot_clean_bar(values, title, ylabel, filename, ylim=None):
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)

    # Vẽ cột (không có viền đen, không có error bar)
    ax.bar(labels, values, width=0.55, color='#1f77b4', edgecolor='none', zorder=3)

    # Tiêu đề và nhãn trục
    ax.set_title(title, fontsize=14, pad=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.tick_params(axis='x', labelsize=11)
    if ylim is not None:
        ax.set_ylim(ylim)

    # Lưới ngang dạng chấm mảnh
    ax.yaxis.grid(True, linestyle=':', color='#cccccc', alpha=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Bỏ viền trên và phải
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.0)
    ax.spines['bottom'].set_linewidth(1.0)

    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight', dpi=300)
    plt.close()

# 1. Xác suất sensing thành công
plot_clean_bar(
    values=[0.309, 0.455, 0.228],
    title='Sensing Success Probability',
    ylabel='Success probability',
    filename='sensing_success_prob.png',
    ylim=(0, 0.52)
)

# 2. AoI trung bình
plot_clean_bar(
    values=[3.53, 1.50, 19.90],
    title='Average AoI',
    ylabel='Average AoI',
    filename='average_aoi.png',
    ylim=(0, 22)
)

# 3. RMSE vị trí (m)
plot_clean_bar(
    values=[0.93, 0.65, 1.99],
    title='Position Estimation Error',
    ylabel='Position RMSE (m)',
    filename='position_rmse_clean.png',
    ylim=(0, 2.2)
)

# 4. RMSE vận tốc (m/s)
plot_clean_bar(
    values=[5.10, 4.54, 4.91],
    title='Velocity Estimation Error',
    ylabel='Velocity RMSE (m/s)',
    filename='velocity_rmse_clean.png',
    ylim=(0, 5.6)
)

# 5. Chi phí năng lượng
plot_clean_bar(
    values=[0.0018, 0.0017, 0.0007],
    title='Energy Cost',
    ylabel='Energy cost',
    filename='energy_cost.png',
    ylim=(0, 0.0021)
)

# 6. Chi phí chuyển BWP
plot_clean_bar(
    values=[26.5, 1.88, 0.51],
    title='BWP Switching Cost',
    ylabel='Switching cost',
    filename='bwp_switching_cost.png',
    ylim=(0, 30)
)

# 6. Chi phí guardband
plot_clean_bar(
    values=[12.0, 12.0, 12.0],
    title='BWP Guardband Cost',
    ylabel='Guardband cost',
    filename='bwp_guardband_cost.png',
    ylim=(0, 30)
)

print("Đã xuất xong 6 hình.")