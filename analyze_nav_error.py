"""
分析 ros2 bag 导航终点误差：X方向误差、Y方向误差、总距离误差、角度误差
支持 5 种导航精度容差 (0.25, 0.20, 0.15, 0.10, 0.05) 的批量分析与可视化
"""

import math
import os
import glob
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys.stores import Stores, get_typestore

# 中文字体设置
for font_name in ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False

# 5 组精度配置 (位置容差 = 角度容差, 如 0.25 → 0.25m + 0.25rad)
TOLERANCE_CONFIG = {
    "0.25": {"color": "#FF9800", "marker": "s", "label": "0.25m / 0.25rad", "dir": "navi_data025", "angle_tol_rad": 0.25},
    "0.20": {"color": "#2196F3", "marker": "o", "label": "0.20m / 0.20rad", "dir": "navi_data020", "angle_tol_rad": 0.20},
    "0.15": {"color": "#4CAF50", "marker": "^", "label": "0.15m / 0.15rad", "dir": "navi_data015", "angle_tol_rad": 0.15},
    "0.10": {"color": "#9C27B0", "marker": "D", "label": "0.10m / 0.10rad", "dir": "navi_data010", "angle_tol_rad": 0.10},
    "0.05": {"color": "#F44336", "marker": "v", "label": "0.05m / 0.05rad", "dir": "navi_data005", "angle_tol_rad": 0.05},
}


def quat_to_yaw(orientation) -> float:
    """geometry_msgs/Quaternion → 偏航角 (rad)"""
    q = orientation
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def analyze_bag(bag_path: str, typestore) -> dict | None:
    """分析单个 bag，返回误差数据"""
    bag_dir = Path(bag_path)
    try:
        with AnyReader([bag_dir], default_typestore=typestore) as reader:
            last_plan = None
            last_odom = None
            for conn, _ts, raw in reader.messages():
                msg = reader.deserialize(raw, conn.msgtype)
                if conn.topic == "/plan":
                    last_plan = msg
                elif conn.topic == "/odom":
                    last_odom = msg
            if last_plan is None or last_odom is None:
                return None

            goal_pose = last_plan.poses[-1].pose
            goal_x = goal_pose.position.x
            goal_y = goal_pose.position.y
            goal_yaw = quat_to_yaw(goal_pose.orientation)

            actual_pose = last_odom.pose.pose
            actual_x = actual_pose.position.x
            actual_y = actual_pose.position.y
            actual_yaw = quat_to_yaw(actual_pose.orientation)

            dx = actual_x - goal_x
            dy = actual_y - goal_y
            dist_err = math.sqrt(dx**2 + dy**2)
            angle_err = normalize_angle(actual_yaw - goal_yaw)

            return {
                "goal_x": goal_x, "goal_y": goal_y,
                "goal_yaw_deg": math.degrees(goal_yaw),
                "actual_x": actual_x, "actual_y": actual_y,
                "actual_yaw_deg": math.degrees(actual_yaw),
                "dx": dx, "dy": dy,
                "dist_err": dist_err,
                "angle_err_rad": angle_err,
                "angle_err_deg": math.degrees(angle_err),
            }
    except Exception as e:
        print(f"  [错误] {bag_path}: {e}")
        return None


def analyze_group(group_dir: str, typestore) -> list[dict]:
    """分析一组 bag"""
    pattern = os.path.join(group_dir, "*", "*.db3")
    db_files = sorted(glob.glob(pattern))
    results = []
    for i, db_path in enumerate(db_files):
        test_name = os.path.basename(os.path.dirname(db_path))
        bag_dir = os.path.dirname(db_path)
        print(f"  分析 [{i+1}/{len(db_files)}] {test_name}...", end=" ")
        result = analyze_bag(bag_dir, typestore)
        if result:
            result["test"] = test_name
            results.append(result)
            print(f"距离误差={result['dist_err']:.3f}m")
        else:
            print("失败")
    return results


def print_results(results: list[dict], label: str, tolerance: float, angle_tol_rad: float):
    """打印结果表格"""
    n = len(results)
    if n == 0:
        print(f"\n[{label}] 无数据")
        return
    print(f"\n{'='*105}")
    print(f"  {label}  (位置容差: {tolerance:.2f}m, 角度容差: {angle_tol_rad:.2f}rad, 共 {n} 次测试)")
    print(f"{'='*105}")
    print(f"{'Test':<20} {'目标X':>7} {'目标Y':>7} {'目标角度°':>8} "
          f"{'实际X':>7} {'实际Y':>7} {'实际角度°':>8} "
          f"{'X误差':>7} {'Y误差':>7} {'距离误差':>7} {'角度误差°':>8} {'位置':>6} {'角度':>6}")
    print("-" * 105)
    pass_count = 0
    angle_pass_count = 0
    both_pass_count = 0
    for r in results:
        dist_pass = r["dist_err"] <= tolerance
        angle_pass = abs(r["angle_err_rad"]) <= angle_tol_rad
        if dist_pass:
            pass_count += 1
        if angle_pass:
            angle_pass_count += 1
        if dist_pass and angle_pass:
            both_pass_count += 1
        print(f"{r['test']:<20} "
              f"{r['goal_x']:7.3f} {r['goal_y']:7.3f} {r['goal_yaw_deg']:+8.2f} "
              f"{r['actual_x']:7.3f} {r['actual_y']:7.3f} {r['actual_yaw_deg']:+8.2f} "
              f"{r['dx']:+7.3f} {r['dy']:+7.3f} "
              f"{r['dist_err']:7.3f} {r['angle_err_deg']:+8.2f} "
              f"{'PASS' if dist_pass else 'FAIL':>6} {'PASS' if angle_pass else 'FAIL':>6}")
    avg_dx = sum(r["dx"] for r in results) / n
    avg_dy = sum(r["dy"] for r in results) / n
    avg_dist = sum(r["dist_err"] for r in results) / n
    avg_ang = sum(abs(r["angle_err_deg"]) for r in results) / n
    print("-" * 105)
    print(f"{'平均':<20} {'':>7} {'':>7} {'':>8} {'':>7} {'':>7} {'':>8} "
          f"{avg_dx:+7.3f} {avg_dy:+7.3f} {avg_dist:7.3f} {avg_ang:+8.2f}")
    print(f"\n  位置通过率: {pass_count}/{n} ({100*pass_count/n:.1f}%)")
    print(f"  角度通过率: {angle_pass_count}/{n} ({100*angle_pass_count/n:.1f}%)")
    print(f"  导航达成率(位置+角度均通过): {both_pass_count}/{n} ({100*both_pass_count/n:.1f}%)")
    print(f"  平均 X 方向误差:  {avg_dx:+.4f} m")
    print(f"  平均 Y 方向误差:  {avg_dy:+.4f} m")
    print(f"  平均距离误差:     {avg_dist:.4f} m")
    print(f"  平均角度误差:     {avg_ang:.2f}°")


def _short_name(name: str) -> str:
    return name.replace("my_nav_test", "T")


def _save_fig(fig, name: str, output_dir: str):
    path = os.path.join(output_dir, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  {name}")


def plot_fig1_scatter(all_data: dict, output_dir: str):
    """图1: 5 种精度的目标点 vs 实际到达点"""
    fig, ax = plt.subplots(figsize=(12, 10))

    for tol_key, (results, cfg) in all_data.items():
        c = cfg["color"]
        m = cfg["marker"]
        label = cfg["label"]

        gx = [r["goal_x"] for r in results]
        gy = [r["goal_y"] for r in results]
        ax.scatter(gx, gy, c=c, marker=m, s=50, alpha=0.85,
                   edgecolors="white", linewidth=0.3, zorder=3, label=f"{label} 目标点")

        ax_vals_x = [r["actual_x"] for r in results]
        ax_vals_y = [r["actual_y"] for r in results]
        ax.scatter(ax_vals_x, ax_vals_y, c=c, marker="x", s=70,
                   linewidth=1.5, zorder=4)

        # 仅对误差较大的测试画箭头 (误差 > 0.2m)
        for gx_i, gy_i, ax_i, ay_i in zip(gx, gy, ax_vals_x, ax_vals_y):
            err = math.sqrt((ax_i - gx_i)**2 + (ay_i - gy_i)**2)
            if err > 0.2:
                scale = 5.0
                dx_s = (ax_i - gx_i) * scale
                dy_s = (ay_i - gy_i) * scale
                ax.annotate("", xy=(gx_i + dx_s, gy_i + dy_s),
                            xytext=(gx_i, gy_i),
                            arrowprops=dict(arrowstyle="->", color=c, alpha=0.5,
                                            lw=0.6, shrinkA=0, shrinkB=0))

    # 添加 "实际点" 的图例（只显示一次）
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="x", color="gray", linestyle="None",
                          markersize=8, markeredgewidth=1.5))
    labels.append("实际到达点")
    ax.legend(handles, labels, loc="best", fontsize=7, ncol=3)

    ax.set_xlabel("X (m)", fontsize=11)
    ax.set_ylabel("Y (m)", fontsize=11)
    ax.set_title("目标点 vs 实际到达点 (箭头 = 误差>0.2m ×5 放大)", fontsize=13)
    ax.axhline(y=0, color="gray", lw=0.5, linestyle="--", alpha=0.4)
    ax.axvline(x=0, color="gray", lw=0.5, linestyle="--", alpha=0.4)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    _save_fig(fig, "fig1_scatter.png", output_dir)


def plot_fig2_distance_bars(all_data: dict, group_keys: list[str], filename: str,
                             output_dir: str):
    """图2: 距离误差排序柱状图（指定容差组）"""
    n_groups = len(group_keys)
    fig, ax = plt.subplots(figsize=(16, 6))

    n_per_group = max(len(all_data[k][0]) for k in group_keys)
    w = 0.75 / n_groups

    for gi, tol_key in enumerate(group_keys):
        results, cfg = all_data[tol_key]
        sorted_results = sorted(results, key=lambda r: r["dist_err"])
        x_vals = np.arange(len(sorted_results))
        offset = (gi - (n_groups - 1) / 2) * w
        tol_val = float(tol_key)

        bars = ax.bar(x_vals + offset, [r["dist_err"] for r in sorted_results], w,
                      color=cfg["color"], alpha=0.85, label=cfg["label"])
        ax.axhline(y=tol_val, color=cfg["color"], linestyle="--", lw=1.2, alpha=0.6)

        for bar, r in zip(bars, sorted_results):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.005,
                    _short_name(r["test"]), ha="center", va="bottom",
                    fontsize=5.5, color=cfg["color"], rotation=90)

    ax.set_xlabel("测试 (按误差升序排列)", fontsize=11)
    ax.set_ylabel("距离误差 (m)", fontsize=11)
    ax.set_title(f"距离误差排序对比 ({' + '.join(g for g in group_keys)}m 容差)", fontsize=13)
    ax.legend(loc="upper left", fontsize=8, ncol=n_groups)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticks([])
    _save_fig(fig, filename, output_dir)


def plot_fig3_xy_box(all_data: dict, output_dir: str):
    """图3: 5 种精度的 X/Y 方向误差箱线图"""
    fig, ax = plt.subplots(figsize=(14, 6))

    tol_keys = list(all_data.keys())
    labels = [all_data[k][1]["label"] for k in tol_keys]
    x_pos = np.arange(len(labels))
    w = 0.3

    dx_data = [[r["dx"] for r in all_data[k][0]] for k in tol_keys]
    dy_data = [[r["dy"] for r in all_data[k][0]] for k in tol_keys]

    color_x = "#4FC3F7"
    color_y = "#FFB74D"
    edge_x = "#01579B"
    edge_y = "#E65100"

    bp_x = ax.boxplot(dx_data, positions=x_pos - w/2, widths=w*0.75,
                       patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor=color_x, alpha=0.65),
                       medianprops=dict(color=edge_x, lw=1.5),
                       flierprops=dict(marker="o", markersize=4, alpha=0.5))
    bp_y = ax.boxplot(dy_data, positions=x_pos + w/2, widths=w*0.75,
                       patch_artist=True, manage_ticks=False,
                       boxprops=dict(facecolor=color_y, alpha=0.65),
                       medianprops=dict(color=edge_y, lw=1.5),
                       flierprops=dict(marker="s", markersize=4, alpha=0.5))

    rng = np.random.default_rng(42)
    for i, d in enumerate(dx_data):
        jitter = rng.uniform(-0.06, 0.06, len(d))
        ax.scatter(np.full(len(d), x_pos[i] - w/2) + jitter, d, s=12,
                   c=edge_x, alpha=0.4, zorder=5)
    for i, d in enumerate(dy_data):
        jitter = rng.uniform(-0.06, 0.06, len(d))
        ax.scatter(np.full(len(d), x_pos[i] + w/2) + jitter, d, s=12,
                   c=edge_y, alpha=0.4, zorder=5)

    ax.axhline(y=0, color="gray", lw=0.8, linestyle="-", alpha=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("误差 (m)", fontsize=11)
    ax.set_title("X / Y 方向误差分布 (箱线图 + 散点)", fontsize=13)
    ax.legend([bp_x["boxes"][0], bp_y["boxes"][0]], ["X 方向误差", "Y 方向误差"],
              loc="best", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, "fig3_xy_error_box.png", output_dir)


def plot_fig4_summary(all_data: dict, output_dir: str):
    """图4: 5 种精度汇总指标对比 (双Y轴)"""
    fig, ax = plt.subplots(figsize=(14, 6))
    ax_r = ax.twinx()

    tol_keys = list(all_data.keys())
    n_groups = len(tol_keys)

    dist_metrics = ["平均|X|误差", "平均|Y|误差", "平均距离误差"]
    ang_metric = "平均角度误差"

    # 距离指标 (左轴) — 分组柱状图
    x_dist = np.arange(len(dist_metrics))
    w = 0.7 / n_groups

    for gi, tol_key in enumerate(tol_keys):
        results, cfg = all_data[tol_key]
        offset = (gi - (n_groups - 1) / 2) * w
        vals = [
            np.mean([abs(r["dx"]) for r in results]),
            np.mean([abs(r["dy"]) for r in results]),
            np.mean([r["dist_err"] for r in results]),
        ]
        bars = ax.bar(x_dist + offset, vals, w, color=cfg["color"], alpha=0.85,
                      label=cfg["label"])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=7,
                    fontweight="bold", color=cfg["color"], rotation=90)

    # 角度指标 (右轴) — 分组柱状图
    x_ang = [len(dist_metrics) + 0.7]
    w_ang = 0.7 / n_groups
    for gi, tol_key in enumerate(tol_keys):
        results, cfg = all_data[tol_key]
        offset = (gi - (n_groups - 1) / 2) * w_ang
        val = np.mean([abs(r["angle_err_deg"]) for r in results])
        bars = ax_r.bar(x_ang[0] + offset, val, w_ang, color=cfg["color"], alpha=0.5,
                        hatch="//", edgecolor=cfg["color"], linewidth=0.5)
        ax_r.text(bars[0].get_x() + bars[0].get_width()/2, bars[0].get_height() + 0.15,
                  f"{val:.2f}", ha="center", va="bottom", fontsize=7,
                  fontweight="bold", color=cfg["color"], rotation=90)

    # X轴
    all_labels = dist_metrics + [ang_metric]
    all_positions = list(x_dist) + [x_ang[0]]
    ax.set_xticks(all_positions)
    ax.set_xticklabels(all_labels, fontsize=10)
    ax.set_ylabel("距离误差 (m)", fontsize=11, color="#333333")
    ax_r.set_ylabel("角度误差 (°)", fontsize=11, color="#D84315")
    ax_r.tick_params(axis="y", labelcolor="#D84315")
    ax.set_title("汇总指标对比 (左轴=距离, 右轴=角度)", fontsize=13)

    handles_d, labels_d = ax.get_legend_handles_labels()
    by_label = dict(zip(labels_d, handles_d))
    ax.legend(by_label.values(), by_label.keys(), loc="upper left", fontsize=8, ncol=3)

    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(bottom=0)
    _save_fig(fig, "fig4_summary_dual_axis.png", output_dir)


# ===================== 角度误差可视化 (新增) =====================

def plot_fig5_angle_bars(all_data: dict, group_keys: list[str], filename: str,
                          output_dir: str):
    """图5: 角度误差排序柱状图（指定容差组）"""
    n_groups = len(group_keys)
    fig, ax = plt.subplots(figsize=(16, 6))

    n_per_group = max(len(all_data[k][0]) for k in group_keys)
    w = 0.75 / n_groups

    for gi, tol_key in enumerate(group_keys):
        results, cfg = all_data[tol_key]
        sorted_results = sorted(results, key=lambda r: abs(r["angle_err_deg"]))
        x_vals = np.arange(len(sorted_results))
        offset = (gi - (n_groups - 1) / 2) * w
        angle_tol_deg = math.degrees(cfg["angle_tol_rad"])

        bars = ax.bar(x_vals + offset,
                      [abs(r["angle_err_deg"]) for r in sorted_results], w,
                      color=cfg["color"], alpha=0.85, label=cfg["label"])
        ax.axhline(y=angle_tol_deg, color=cfg["color"], linestyle="--", lw=1.2,
                   alpha=0.6)

        for bar, r in zip(bars, sorted_results):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.1,
                    _short_name(r["test"]), ha="center", va="bottom",
                    fontsize=5.5, color=cfg["color"], rotation=90)

    ax.set_xlabel("测试 (按角度误差升序排列)", fontsize=11)
    ax.set_ylabel("角度误差 (°)", fontsize=11)
    ax.set_title(f"角度误差排序对比 ({' + '.join(g for g in group_keys)}m/rad 容差)", fontsize=13)
    ax.legend(loc="upper left", fontsize=8, ncol=n_groups)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticks([])
    _save_fig(fig, filename, output_dir)


def plot_fig6_angle_box(all_data: dict, output_dir: str):
    """图6: 5 种精度的角度误差箱线图"""
    fig, ax = plt.subplots(figsize=(10, 6))

    tol_keys = list(all_data.keys())
    labels = [all_data[k][1]["label"] for k in tol_keys]

    angle_data = [[abs(r["angle_err_deg"]) for r in all_data[k][0]] for k in tol_keys]
    colors = [all_data[k][1]["color"] for k in tol_keys]

    bp = ax.boxplot(angle_data, patch_artist=True,
                     boxprops=dict(alpha=0.7),
                     medianprops=dict(color="#333333", lw=1.8),
                     flierprops=dict(marker="o", markersize=5, alpha=0.5))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)

    # 叠加散点
    rng = np.random.default_rng(42)
    for i, d in enumerate(angle_data):
        jitter = rng.uniform(-0.12, 0.12, len(d))
        ax.scatter(np.full(len(d), i + 1) + jitter, d, s=20,
                   c=colors[i], alpha=0.5, zorder=5, edgecolors="white",
                   linewidth=0.3)

    ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlabel("精度配置", fontsize=11)
    ax.set_ylabel("角度误差 (°)", fontsize=11)
    ax.set_title("角度误差分布 (箱线图 + 散点)", fontsize=13)
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, "fig6_angle_error_box.png", output_dir)


def plot_fig7_angle_scatter(all_data: dict, output_dir: str):
    """图7: 角度误差散点图 (各测试独立分布)"""
    fig, ax = plt.subplots(figsize=(14, 6))

    tol_keys = list(all_data.keys())
    n_groups = len(tol_keys)

    rng = np.random.default_rng(42)
    for gi, tol_key in enumerate(tol_keys):
        results, cfg = all_data[tol_key]
        n_test = len(results)
        y_vals = [abs(r["angle_err_deg"]) for r in results]
        # 每个容差组占据一个 x 区间
        x_base = np.arange(n_test) + gi * (max(len(all_data[k][0]) for k in tol_keys) + 2)
        jitter = rng.uniform(-0.2, 0.2, n_test)
        ax.scatter(x_base + jitter, y_vals, s=35, c=cfg["color"],
                   marker=cfg["marker"], alpha=0.75, edgecolors="white",
                   linewidth=0.3, zorder=3, label=cfg["label"])

        # 角度容差线
        angle_tol_deg = math.degrees(cfg["angle_tol_rad"])
        x_min = x_base.min() - 0.5
        x_max = x_base.max() + 0.5
        ax.hlines(y=angle_tol_deg, xmin=x_min, xmax=x_max,
                  colors=cfg["color"], linestyles="--", lw=1.5, alpha=0.7)

    ax.set_xlabel("测试 (按精度配置分组)", fontsize=11)
    ax.set_ylabel("角度误差 (°)", fontsize=11)
    ax.set_title("角度误差散点分布 (虚线 = 角度容差阈值)", fontsize=13)
    ax.legend(loc="upper right", fontsize=8, ncol=n_groups)
    ax.grid(axis="y", alpha=0.3)
    ax.set_xticks([])
    _save_fig(fig, "fig7_angle_scatter.png", output_dir)


def plot_fig8_pass_rate(all_data: dict, output_dir: str):
    """图8: 导航达成率对比 — 仅位置 vs 位置+角度"""
    tol_keys = list(all_data.keys())
    n_groups = len(tol_keys)
    labels = [all_data[k][1]["label"] for k in tol_keys]
    colors = [all_data[k][1]["color"] for k in tol_keys]

    dist_rates = []
    combined_rates = []
    for tol_key in tol_keys:
        results, cfg = all_data[tol_key]
        tol_m = float(tol_key)
        tol_rad = cfg["angle_tol_rad"]
        n = len(results)
        dist_pass = sum(1 for r in results if r["dist_err"] <= tol_m)
        both_pass = sum(1 for r in results
                        if r["dist_err"] <= tol_m and abs(r["angle_err_rad"]) <= tol_rad)
        dist_rates.append(100 * dist_pass / n)
        combined_rates.append(100 * both_pass / n)

    fig, ax = plt.subplots(figsize=(10, 6))

    x_pos = np.arange(n_groups)
    w = 0.32

    bars1 = ax.bar(x_pos - w/2, dist_rates, w, color="#4FC3F7", alpha=0.85,
                   edgecolor="#01579B", linewidth=0.8, label="仅位置通过率")
    bars2 = ax.bar(x_pos + w/2, combined_rates, w, color="#FF8A65", alpha=0.85,
                   edgecolor="#BF360C", linewidth=0.8, label="导航达成率 (位置+角度)")

    for bar, val in zip(bars1, dist_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.0,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="#01579B")
    for bar, val in zip(bars2, combined_rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.0,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9,
                fontweight="bold", color="#BF360C")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_xlabel("精度配置", fontsize=11)
    ax.set_ylabel("通过率 (%)", fontsize=11)
    ax.set_title("导航达成率对比", fontsize=13)
    ax.legend(loc="lower left", fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", alpha=0.3)
    _save_fig(fig, "fig8_pass_rate.png", output_dir)


# ===================== 主绘图入口 =====================

def plot_results(all_data: dict, output_dir: str):
    """生成所有可视化图表"""
    print("\n生成图表...")

    # --- 原有图表 ---
    # 图1: 散点图 (5组)
    plot_fig1_scatter(all_data, output_dir)

    # 图2a: 距离误差排序 — 0.25 + 0.20
    plot_fig2_distance_bars(all_data, ["0.25", "0.20"],
                            "fig2a_distance_error_025_020.png", output_dir)

    # 图2b: 距离误差排序 — 0.15 + 0.10 + 0.05
    plot_fig2_distance_bars(all_data, ["0.15", "0.10", "0.05"],
                            "fig2b_distance_error_015_010_005.png", output_dir)

    # 图3: X/Y 箱线图 (5组)
    plot_fig3_xy_box(all_data, output_dir)

    # 图4: 汇总对比 (5组)
    plot_fig4_summary(all_data, output_dir)

    # --- 新增角度误差图表 ---
    # 图5a: 角度误差排序 — 0.25 + 0.20
    plot_fig5_angle_bars(all_data, ["0.25", "0.20"],
                         "fig5a_angle_error_025_020.png", output_dir)

    # 图5b: 角度误差排序 — 0.15 + 0.10 + 0.05
    plot_fig5_angle_bars(all_data, ["0.15", "0.10", "0.05"],
                         "fig5b_angle_error_015_010_005.png", output_dir)

    # 图6: 角度误差箱线图 (5组)
    plot_fig6_angle_box(all_data, output_dir)

    # 图7: 角度误差散点图
    plot_fig7_angle_scatter(all_data, output_dir)

    # 图8: 导航达成率对比
    plot_fig8_pass_rate(all_data, output_dir)

    print(f"\n全部图表已保存至: {output_dir}")


def main():
    base = os.path.dirname(os.path.abspath(__file__))

    print("加载 ROS2 Humble 消息类型定义...")
    typestore = get_typestore(Stores.ROS2_HUMBLE)

    # 按容差从大到小分析
    all_data = {}
    for tol_key in ["0.25", "0.20", "0.15", "0.10", "0.05"]:
        cfg = TOLERANCE_CONFIG[tol_key]
        tolerance = float(tol_key)
        angle_tol_rad = cfg["angle_tol_rad"]
        dir_path = os.path.join(base, cfg["dir"])
        print(f"\n分析 {cfg['dir']} ({cfg['label']} 容差)...")
        results = analyze_group(dir_path, typestore)
        if results:
            print_results(results, cfg["dir"], tolerance, angle_tol_rad)
            all_data[tol_key] = (results, cfg)
        else:
            print(f"  [警告] {cfg['dir']} 无有效数据")

    if not all_data:
        print("无数据可分析")
        return

    # 生成图表 — 保存到独立子文件夹
    output_dir = os.path.join(base, "nav_error_figures")
    os.makedirs(output_dir, exist_ok=True)
    plot_results(all_data, output_dir)

    # 汇总对比表
    print(f"\n{'='*120}")
    print(f"  5 种精度汇总对比")
    print(f"{'='*120}")
    header = f"  {'指标':<28}"
    for tol_key in ["0.25", "0.20", "0.15", "0.10", "0.05"]:
        if tol_key in all_data:
            header += f" {all_data[tol_key][1]['label']:>18}"
    print(header)
    print(f"  {'-'*115}")

    metrics_data = {}
    for tol_key in all_data:
        r = all_data[tol_key][0]
        n = len(r)
        tol_m = float(tol_key)
        tol_rad = all_data[tol_key][1]["angle_tol_rad"]
        metrics_data[tol_key] = {
            "n": n,
            "avg_dx": sum(x["dx"] for x in r) / n,
            "avg_dy": sum(x["dy"] for x in r) / n,
            "avg_dist": sum(x["dist_err"] for x in r) / n,
            "avg_ang": sum(abs(x["angle_err_deg"]) for x in r) / n,
            "pass": sum(1 for x in r if x["dist_err"] <= tol_m),
            "angle_pass": sum(1 for x in r if abs(x["angle_err_rad"]) <= tol_rad),
            "both_pass": sum(1 for x in r if x["dist_err"] <= tol_m and abs(x["angle_err_rad"]) <= tol_rad),
        }

    rows = [
        ("测试次数", "n", False),
        ("平均 X 方向误差 (m)", "avg_dx", False),
        ("平均 Y 方向误差 (m)", "avg_dy", False),
        ("平均距离误差 (m)", "avg_dist", False),
        ("平均角度误差 (°)", "avg_ang", True),
    ]
    for row_name, key, is_ang in rows:
        line = f"  {row_name:<28}"
        for tol_key in ["0.25", "0.20", "0.15", "0.10", "0.05"]:
            if tol_key in metrics_data:
                v = metrics_data[tol_key][key]
                if key == "n":
                    line += f" {int(v):>18}"
                elif is_ang:
                    line += f" {v:>18.2f}"
                else:
                    line += f" {v:>+18.4f}"
        print(line)

    # 通过率行
    pass_line = f"  {'位置通过率':<28}"
    for tol_key in ["0.25", "0.20", "0.15", "0.10", "0.05"]:
        if tol_key in metrics_data:
            m = metrics_data[tol_key]
            pass_line += f" {m['pass']}/{m['n']} ({100*m['pass']/m['n']:.1f}%)".rjust(19)
    print(pass_line)

    angle_pass_line = f"  {'角度通过率':<28}"
    for tol_key in ["0.25", "0.20", "0.15", "0.10", "0.05"]:
        if tol_key in metrics_data:
            m = metrics_data[tol_key]
            angle_pass_line += f" {m['angle_pass']}/{m['n']} ({100*m['angle_pass']/m['n']:.1f}%)".rjust(19)
    print(angle_pass_line)

    nav_pass_line = f"  {'导航达成率 (位置+角度)':<28}"
    for tol_key in ["0.25", "0.20", "0.15", "0.10", "0.05"]:
        if tol_key in metrics_data:
            m = metrics_data[tol_key]
            nav_pass_line += f" {m['both_pass']}/{m['n']} ({100*m['both_pass']/m['n']:.1f}%)".rjust(19)
    print(nav_pass_line)


if __name__ == "__main__":
    main()
