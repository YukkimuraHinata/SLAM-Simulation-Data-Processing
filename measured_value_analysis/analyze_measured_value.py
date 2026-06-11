"""
对 measured_value.csv 中的导航误差数据进行可视化分析
生成 4 张图表：位置散点图、双轴柱状图、箱线图、汇总均值图
"""

import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------- 中文字体 ----------
for font_name in ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# ---------- 读取数据 ----------
BASE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(os.path.dirname(BASE), "measured_value.csv")
OUTPUT = BASE  # 图片和代码放在同一文件夹

# 容差常量
DIST_TOL = 0.25               # 距离容差 (m)
ANGLE_TOL_RAD = 0.25          # 角度容差 (rad)
ANGLE_TOL_DEG = math.degrees(ANGLE_TOL_RAD)  # ≈ 14.32°

data = []
# CSV 可能含中文GBK头, 使用 latin-1 解码 (兼容任意字节) 后解析数字列
with open(CSV_PATH, "r", encoding="latin-1") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split(",")
        if len(parts) < 6:
            continue
        try:
            idx = int(parts[0])
            gx = float(parts[1])
            gy = float(parts[2])
            dx = float(parts[3])
            dy = float(parts[4])
            ang = float(parts[5])
            dist = math.sqrt(dx**2 + dy**2)
            data.append({
                "id": idx, "gx": gx, "gy": gy,
                "dx": dx, "dy": dy, "ang": ang, "dist": dist,
            })
        except ValueError:
            continue

print(f"读取 {len(data)} 条数据")
for d in data:
    print(f"  #{d['id']:2d}  目标({d['gx']:+5.1f},{d['gy']:+5.1f})  "
          f"Δx={d['dx']:+.3f}  Δy={d['dy']:+.3f}  "
          f"距离={d['dist']:.3f}  角度={d['ang']:+.1f}°")


# ---------- 通用保存 ----------
def save(fig, name: str):
    path = os.path.join(OUTPUT, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  [OK] {name}")


# ============ 图1: 位置散点图 ============
def plot_fig1_position_scatter():
    """根据误差值标出目标点位置 — 颜色=距离误差, 大小=角度误差"""
    fig, ax = plt.subplots(figsize=(12, 8))

    gx = [d["gx"] for d in data]
    gy = [d["gy"] for d in data]
    dists = [d["dist"] for d in data]
    angs = [abs(d["ang"]) for d in data]
    ids = [d["id"] for d in data]

    # 散点: 颜色映射距离误差, 大小映射角度误差
    sizes = [20 + a * 6 for a in angs]  # 20~104
    sc = ax.scatter(gx, gy, c=dists, s=sizes, cmap="YlOrRd",
                    edgecolors="#333333", linewidth=0.5, zorder=4, vmin=0, vmax=DIST_TOL)

    # 标注编号
    for i, gx_i, gy_i, d_i in zip(ids, gx, gy, dists):
        offset = 0.12
        ax.annotate(str(i), (gx_i + offset, gy_i + offset),
                    fontsize=7, fontweight="bold",
                    color="red" if d_i > DIST_TOL else "#333333")

    # 画误差箭头（从目标点到实际点）
    for d in data:
        ax.arrow(d["gx"], d["gy"], d["dx"], d["dy"],
                 head_width=0.08, head_length=0.05, fc="gray", ec="gray",
                 alpha=0.4, lw=0.5, length_includes_head=True)

    cbar = fig.colorbar(sc, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("距离误差 (m)", fontsize=10)

    ax.set_xlabel("X (m)", fontsize=11)
    ax.set_ylabel("Y (m)", fontsize=11)
    ax.set_title("目标点位置分布 (颜色 = 距离误差, 大小 = 角度误差, 箭头 = 偏差方向)", fontsize=12)
    ax.axhline(y=0, color="gray", lw=0.5, ls="--", alpha=0.3)
    ax.axvline(x=0, color="gray", lw=0.5, ls="--", alpha=0.3)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    # 大小图例
    for ang_val, label in [(5, "5°"), (10, "10°"), (ANGLE_TOL_DEG, "0.25 rad")]:
        ax.scatter([], [], s=20 + ang_val * 6, c="gray", alpha=0.5,
                   edgecolors="#333333", linewidth=0.5, label=f"角度 ≈ {label}")
    ax.legend(loc="upper left", fontsize=7, title="角度误差 (点大小)")

    save(fig, "fig1_position_scatter.png")


# ============ 图2: 双轴柱状图 ============
def plot_fig2_dual_axis_bars():
    """左Y轴=√(Δx²+Δy²), 右Y轴=|角度误差|, X轴=编号"""
    ids = np.array([d["id"] for d in data])
    dists = np.array([d["dist"] for d in data])
    angs_abs = np.array([abs(d["ang"]) for d in data])

    x_pos = np.arange(len(ids))
    w = 0.35

    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()

    # 左轴: 距离误差柱状图
    colors_dist = ["#EF5350" if v > DIST_TOL else "#66BB6A" for v in dists]
    bars1 = ax1.bar(x_pos - w/2, dists, w, color=colors_dist, alpha=0.85,
                    edgecolor="#333333", linewidth=0.4, label="距离误差")
    ax1.axhline(y=DIST_TOL, color="#EF5350", ls="--", lw=1.2, alpha=0.6,
                label=f"{DIST_TOL}m 容差线")

    # 柱顶数值
    for bar, val in zip(bars1, dists):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=6.5,
                 fontweight="bold", rotation=90)

    # 右轴: 角度误差柱状图
    colors_ang = ["#FF7043" if v > ANGLE_TOL_DEG else "#42A5F5" for v in angs_abs]
    bars2 = ax2.bar(x_pos + w/2, angs_abs, w, color=colors_ang, alpha=0.85,
                    edgecolor="#333333", linewidth=0.4, label="角度误差")
    ax2.axhline(y=ANGLE_TOL_DEG, color="#FF7043", ls="--", lw=1.2, alpha=0.6,
                label=f"0.25rad 容差线")

    # 柱顶数值
    for bar, val in zip(bars2, angs_abs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 f"{val:.1f}", ha="center", va="bottom", fontsize=6.5,
                 fontweight="bold", rotation=90)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(i) for i in ids], fontsize=8)
    ax1.set_xlabel("实验编号", fontsize=11)
    ax1.set_ylabel("距离误差 (m)", fontsize=11, color="#D32F2F")
    ax2.set_ylabel("角度误差 (°)", fontsize=11, color="#1565C0")
    ax1.tick_params(axis="y", labelcolor="#D32F2F")
    ax2.tick_params(axis="y", labelcolor="#1565C0")

    ax1.set_title("导航误差双轴柱状图 (左: 距离误差, 右: 角度误差)", fontsize=13)

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7)

    ax1.grid(axis="y", alpha=0.3)
    ax1.set_ylim(0, max(dists) * 1.25)
    ax2.set_ylim(0, max(angs_abs) * 1.25)

    save(fig, "fig2_dual_axis_bars.png")


# ============ 图3: 箱线图 (双Y轴) ============
def plot_fig3_boxplot():
    """四项误差指标箱线图 — 距离指标(左轴) + 角度指标(右轴) 分开缩放"""
    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax2 = ax1.twinx()

    abs_dx = [abs(d["dx"]) for d in data]
    abs_dy = [abs(d["dy"]) for d in data]
    dists = [d["dist"] for d in data]
    abs_ang = [abs(d["ang"]) for d in data]

    # 左轴: 3 个距离指标 (位置 1,2,3)
    dist_data = [abs_dx, abs_dy, dists]
    dist_labels = ["x方向误差", "y方向误差", "总误差"]
    dist_colors = ["#4FC3F7", "#FFB74D", "#EF5350"]

    bp1 = ax1.boxplot(dist_data, positions=[1, 2, 3], patch_artist=True,
                       widths=0.45,
                       medianprops=dict(color="#333333", lw=1.8),
                       flierprops=dict(marker="o", markersize=5, alpha=0.5))
    for patch, c in zip(bp1["boxes"], dist_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    # 右轴: 1 个角度指标 (位置 5, 中间留空隙)
    ang_data = [abs_ang]
    ang_labels = ["角度误差"]
    ang_colors = ["#AB47BC"]

    bp2 = ax2.boxplot(ang_data, positions=[5], patch_artist=True,
                       widths=0.45,
                       medianprops=dict(color="#333333", lw=1.8),
                       flierprops=dict(marker="D", markersize=5, alpha=0.5))
    for patch, c in zip(bp2["boxes"], ang_colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)

    # 叠加散点 (左轴)
    rng = np.random.default_rng(42)
    for i, d in enumerate(dist_data):
        jitter = rng.uniform(-0.10, 0.10, len(d))
        ax1.scatter(np.full(len(d), i + 1) + jitter, d, s=22,
                    c=dist_colors[i], alpha=0.50, zorder=5,
                    edgecolors="white", linewidth=0.3)

    # 叠加散点 (右轴)
    jitter = rng.uniform(-0.10, 0.10, len(ang_data[0]))
    ax2.scatter(np.full(len(ang_data[0]), 5) + jitter, ang_data[0], s=22,
                c=ang_colors[0], alpha=0.50, zorder=5, marker="D",
                edgecolors="white", linewidth=0.3)

    # X 轴标签
    all_labels = dist_labels + [""] + ang_labels  # "" 是空隙位置
    all_positions = [1, 2, 3, 4, 5]
    ax1.set_xticks(all_positions)
    ax1.set_xticklabels(all_labels, fontsize=10)
    ax1.set_xlim(0.3, 5.7)

    # 分隔线 (在位置 4 处)
    ax1.axvline(x=4, color="#BDBDBD", lw=1.2, ls="-", alpha=0.6)
    # 空隙处的说明文字
    ax1.text(4, ax1.get_ylim()[1] * 0.95, "‖", ha="center", va="top",
             fontsize=18, color="#9E9E9E")

    # Y 轴标签和颜色
    ax1.set_ylabel("距离误差 (m)", fontsize=11, color="#D32F2F")
    ax2.set_ylabel("角度误差 (°)", fontsize=11, color="#7B1FA2")
    ax1.tick_params(axis="y", labelcolor="#D32F2F")
    ax2.tick_params(axis="y", labelcolor="#7B1FA2")

    ax1.set_title("误差分布箱线图 (左轴=距离, 右轴=角度)", fontsize=13)
    ax1.grid(axis="y", alpha=0.3)

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, alpha=0.7, label=lbl)
                       for c, lbl in zip(dist_colors, dist_labels)]
    legend_elements.append(Patch(facecolor=ang_colors[0], alpha=0.7, label="角度误差"))
    ax1.legend(handles=legend_elements, loc="upper left", fontsize=8)

    save(fig, "fig3_boxplot.png")


# ============ 图4: 汇总均值图 (双Y轴) ============
def plot_fig4_summary_means():
    """四项均值 — 距离指标(左轴) + 角度指标(右轴) 分开缩放"""
    abs_dx = [abs(d["dx"]) for d in data]
    abs_dy = [abs(d["dy"]) for d in data]
    dists = [d["dist"] for d in data]
    abs_ang = [abs(d["ang"]) for d in data]

    dist_means = [np.mean(abs_dx), np.mean(abs_dy), np.mean(dists)]
    dist_stds = [np.std(abs_dx), np.std(abs_dy), np.std(dists)]
    dist_labels = ["x方向误差", "y方向误差", "总误差"]
    dist_unit_labels = ["x方向误差 (m)", "y方向误差(m)", "总误差 (m)"]
    dist_colors = ["#4FC3F7", "#FFB74D", "#EF5350"]

    ang_mean = np.mean(abs_ang)
    ang_std = np.std(abs_ang)

    fig, ax1 = plt.subplots(figsize=(11, 6))
    ax2 = ax1.twinx()

    # --- 左轴: 距离指标 (位置 0,1,2) ---
    x_dist = np.arange(3)
    bars1 = ax1.bar(x_dist, dist_means, 0.48, color=dist_colors, alpha=0.85,
                    edgecolor="#333333", linewidth=0.6)
    ax1.errorbar(x_dist, dist_means, yerr=dist_stds, fmt="none", ecolor="#333333",
                 capsize=8, lw=1.5, capthick=1.2)

    for bar, val, std in zip(bars1, dist_means, dist_stds):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.001,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=9,
                 fontweight="bold", color="#333333")
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 0.45,
                 f"±{std:.4f}", ha="center", va="center", fontsize=7,
                 color="white", fontweight="bold")

    # --- 右轴: 角度指标 (位置 4, 中间留空隙) ---
    bar2 = ax2.bar([4], [ang_mean], 0.48, color="#AB47BC", alpha=0.85,
                   edgecolor="#333333", linewidth=0.6)
    ax2.errorbar([4], [ang_mean], yerr=[ang_std], fmt="none", ecolor="#333333",
                 capsize=8, lw=1.5, capthick=1.2)

    ax2.text(4, ang_mean + ang_std + 0.3,
             f"{ang_mean:.2f}", ha="center", va="bottom", fontsize=9,
             fontweight="bold", color="#333333")
    ax2.text(4, ang_mean * 0.45, f"±{ang_std:.2f}",
             ha="center", va="center", fontsize=7,
             color="white", fontweight="bold")

    # --- X 轴 ---
    all_labels = dist_unit_labels + [""] + ["角度误差 (°)"]
    all_positions = [0, 1, 2, 3, 4]
    ax1.set_xticks(all_positions)
    ax1.set_xticklabels(all_labels, fontsize=9)
    ax1.set_xlim(-0.6, 4.6)

    # 分隔
    ax1.axvline(x=3, color="#BDBDBD", lw=1.2, ls="-", alpha=0.6)

    # Y 轴
    ax1.set_ylabel("距离误差均值 (m)", fontsize=11, color="#D32F2F")
    ax2.set_ylabel("角度误差均值 (°)", fontsize=11, color="#7B1FA2")
    ax1.tick_params(axis="y", labelcolor="#D32F2F")
    ax2.tick_params(axis="y", labelcolor="#7B1FA2")

    ax1.set_title("误差指标均值汇总 (误差线 = ±1σ, 左轴=距离, 右轴=角度)", fontsize=12)
    ax1.grid(axis="y", alpha=0.3)

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=c, alpha=0.7, label=lbl)
                       for c, lbl in zip(dist_colors, dist_labels)]
    legend_elements.append(Patch(facecolor="#AB47BC", alpha=0.7, label="角度误差"))
    ax1.legend(handles=legend_elements, loc="upper left", fontsize=8)

    save(fig, "fig4_summary_means.png")


# ============ 主程序 ============
if __name__ == "__main__":
    print("\n生成图表...")
    plot_fig1_position_scatter()
    plot_fig2_dual_axis_bars()
    plot_fig3_boxplot()
    plot_fig4_summary_means()

    print(f"\n全部图表已保存至: {OUTPUT}")

    # 控制台汇总 (ASCII-safe, 避免终端GBK编码问题)
    abs_dx = [abs(d["dx"]) for d in data]
    abs_dy = [abs(d["dy"]) for d in data]
    dists = [d["dist"] for d in data]
    abs_ang = [abs(d["ang"]) for d in data]
    print(f"\n{'='*55}")
    print(f"  Error Summary (n={len(data)})")
    print(f"{'='*55}")
    print(f"  Mean |dx|:            {np.mean(abs_dx):.4f} m")
    print(f"  Mean |dy|:            {np.mean(abs_dy):.4f} m")
    print(f"  Mean sqrt(dx^2+dy^2): {np.mean(dists):.4f} m")
    print(f"  Mean |angle|:         {np.mean(abs_ang):.2f} deg")
    print(f"  Dist pass (<0.25m):   {sum(1 for v in dists if v<0.25)}/{len(data)}")
    print(f"  Angle pass (<{ANGLE_TOL_DEG:.1f}deg): {sum(1 for v in abs_ang if v<ANGLE_TOL_DEG)}/{len(data)}")
