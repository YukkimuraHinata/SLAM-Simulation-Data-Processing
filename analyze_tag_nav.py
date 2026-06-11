"""
AprilTag 导航仿真数据分析脚本 (对比模式)
- 同时分析两个容差级别 (0.25m / 0.1m) 的导航数据
- 目标位姿: TF 树中 dock_frame (AprilTag) 在世界坐标系的位置
- 实际位姿: /odom 最后一条消息
- 核心指标: 相机到 tag 的最终变换 (dock_frame 在 camera 坐标系的对准精度)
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

for font_name in ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei"]:
    try:
        matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False


def quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny, cosy)


def normalize_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def tf_to_mat(translation, rotation):
    """TF → 4x4 齐次矩阵"""
    x, y, z = translation.x, translation.y, translation.z
    qx, qy, qz, qw = rotation.x, rotation.y, rotation.z, rotation.w
    xx, yy, zz = qx*qx, qy*qy, qz*qz
    xy, xz, yz = qx*qy, qx*qz, qy*qz
    wx, wy, wz = qw*qx, qw*qy, qw*qz
    m = np.eye(4)
    m[0, 0] = 1 - 2*(yy + zz)
    m[0, 1] = 2*(xy - wz)
    m[0, 2] = 2*(xz + wy)
    m[1, 0] = 2*(xy + wz)
    m[1, 1] = 1 - 2*(xx + zz)
    m[1, 2] = 2*(yz - wx)
    m[2, 0] = 2*(xz - wy)
    m[2, 1] = 2*(yz + wx)
    m[2, 2] = 1 - 2*(xx + yy)
    m[0, 3] = x
    m[1, 3] = y
    m[2, 3] = z
    return m


def mat_to_xy_yaw(m):
    return m[0, 3], m[1, 3], math.atan2(m[1, 0], m[0, 0])


def analyze_bag(bag_dir: str, typestore) -> dict | None:
    """分析单个 AprilTag 导航 bag"""
    bag = Path(bag_dir)

    with AnyReader([bag], default_typestore=typestore) as reader:
        # 收集 tf_static
        static_tfs = {}
        for conn, _ts, raw in reader.messages():
            if conn.topic == "/tf_static":
                msg = reader.deserialize(raw, conn.msgtype)
                for t in msg.transforms:
                    static_tfs[t.child_frame_id] = tf_to_mat(
                        t.transform.translation, t.transform.rotation)

        # 收集 tf (odom→base_footprint, camera→dock_frame) + odom
        tf_odom_base = None  # odom → base_footprint (last)
        tf_cam_tag = None    # camera_color_optical_frame → dock_frame (last)
        odom_msgs = []
        last_cam_tag_ts = 0
        last_odom_base_ts = 0

        for conn, ts, raw in reader.messages():
            if conn.topic == "/tf":
                msg = reader.deserialize(raw, conn.msgtype)
                for t in msg.transforms:
                    key = (t.header.frame_id, t.child_frame_id)
                    mat = tf_to_mat(t.transform.translation, t.transform.rotation)
                    if key == ("camera_color_optical_frame", "dock_frame") and ts >= last_cam_tag_ts:
                        tf_cam_tag = mat
                        last_cam_tag_ts = ts
                    elif key == ("odom", "base_footprint") and ts >= last_odom_base_ts:
                        tf_odom_base = mat
                        last_odom_base_ts = ts
            elif conn.topic == "/odom":
                odom_msgs.append((ts, raw))

        if not odom_msgs or tf_cam_tag is None or tf_odom_base is None:
            return None

        # 实际终点 (odom)
        ts_final, raw_final = odom_msgs[-1]
        odom_msg = reader.deserialize(raw_final, "nav_msgs/msg/Odometry")
        actual_x = odom_msg.pose.pose.position.x
        actual_y = odom_msg.pose.pose.position.y
        actual_yaw = quat_to_yaw(odom_msg.pose.pose.orientation)

        # ============================================================
        # 方法1: 相机→tag 最终变换 (对接精度核心指标)
        # tag 在相机光学坐标系中的位置 = 对准精度
        # ============================================================
        tag_x_cam = tf_cam_tag[0, 3]
        tag_y_cam = tf_cam_tag[1, 3]
        tag_z_cam = tf_cam_tag[2, 3]
        tag_yaw_cam = math.atan2(tf_cam_tag[1, 0], tf_cam_tag[0, 0])
        # 2D 对准误差 (忽略 z 深度 — 深度是相机到 tag 的距离，不是导航误差)
        lateral_err = abs(tag_x_cam)   # 水平对准偏差
        align_2d_err = math.sqrt(tag_x_cam**2 + tag_y_cam**2)  # 图像平面对准总误差

        # ============================================================
        # 方法2: 通过 TF 链计算理想 base_footprint 位姿，
        # 与实际的 base_footprint 位姿比较得到导航误差 (同一参考系)
        # ============================================================
        #
        # [修正1] 角度误差 ~180°:
        #   原代码比较 actual_yaw (base_footprint) 与 goal_yaw (tag 在 odom),
        #   AprilTag dock_frame 的 Z 指向 tag 外侧, 当机器人面向 tag 时
        #   两者 yaw 相差 ~180° (面对面)。现 goal 也基于 base_footprint,
        #   同坐标系下角度误差自然消除。
        #
        # [修正2] 距离误差 ~0.39m (机器人底座到 tag 的对接偏移):
        #   原代码比较 actual_xy (base_footprint) 与 goal_xy (tag 在 odom),
        #   偏移量含 base→camera 前向偏移 (~0.175m) + 深度投影。
        #   现由 tag 位姿反推 base_footprint 理想位姿, 同一参考系比较。
        #   robot 几何: base_footprint→base_link=(0,0,0),
        #   base_link→camera_link=(0.175,0,0.181) [neuronbot2_w_front_camera.urdf]
        #
        # TF 链: odom → base_footprint → ... → camera_optical → dock_frame
        # ============================================================
        chain_static = [
            ("base_footprint", "base_link"),
            ("base_link", "camera_link"),
            ("camera_link", "camera_color_frame"),
            ("camera_color_frame", "camera_color_optical_frame"),
        ]
        T_static = np.eye(4)
        for parent, child in chain_static:
            if child in static_tfs:
                T_static = T_static @ static_tfs[child]

        # tag 在 odom 中的实际位姿 (通过完整 TF 链)
        # T_tag_in_odom = odom_T_base @ base_T_cam_optical @ cam_optical_T_tag
        T_full = tf_odom_base @ T_static @ tf_cam_tag
        tag_x_odom, tag_y_odom, tag_yaw_odom = mat_to_xy_yaw(T_full)

        # robot 实际位姿 (base_footprint) 在 odom 中
        T_base_in_odom = tf_odom_base.copy()  # base_footprint ≡ base_link (identity static)
        actual_x_from_tf, actual_y_from_tf, actual_yaw_from_tf = mat_to_xy_yaw(T_base_in_odom)

        # ---- 理想 docking: camera→tag 的 x=0, y=0 (tag 居中), 保持深度和朝向 ----
        ideal_cam_tag = np.eye(4)
        ideal_cam_tag[:3, :3] = tf_cam_tag[:3, :3]  # 保持实际旋转 (tag 面对相机)
        ideal_cam_tag[0, 3] = 0.0   # 理想: 无横向偏移
        ideal_cam_tag[1, 3] = 0.0   # 理想: 无垂直偏移
        ideal_cam_tag[2, 3] = tag_z_cam  # 保持探测到的深度

        # 反推理想 base_footprint 在 odom 中的位姿 (位置):
        #   T_base_ideal @ T_static @ ideal_cam_tag = T_tag_in_odom
        #   → T_base_ideal = T_tag_in_odom @ inv(T_static @ ideal_cam_tag)
        T_tag_in_odom = tf_odom_base @ T_static @ tf_cam_tag
        T_base_to_tag_ideal = T_static @ ideal_cam_tag
        T_base_ideal = T_tag_in_odom @ np.linalg.inv(T_base_to_tag_ideal)
        goal_x, goal_y, _ = mat_to_xy_yaw(T_base_ideal)

        # 理想 base_footprint 朝向: 机器人正面 (+X) 应指向 tag 位置
        # 几何计算: 从理想 base 位置指向 tag 实际位置的方向
        goal_yaw = math.atan2(tag_y_odom - goal_y, tag_x_odom - goal_x)

        # 导航误差: base_footprint 实际 vs 理想 (同一参考系, 可直接比较)
        dx = actual_x_from_tf - goal_x
        dy = actual_y_from_tf - goal_y
        dist_err = math.sqrt(dx**2 + dy**2)
        angle_err = normalize_angle(actual_yaw_from_tf - goal_yaw)

        # 轨迹采样
        trajectory = []
        step = max(1, len(odom_msgs) // 500)
        for i in range(0, len(odom_msgs), step):
            ts, raw = odom_msgs[i]
            msg = reader.deserialize(raw, "nav_msgs/msg/Odometry")
            trajectory.append((
                (ts - odom_msgs[0][0]) / 1e9,
                msg.pose.pose.position.x,
                msg.pose.pose.position.y,
            ))

        return {
            "tag_x": tag_x_odom, "tag_y": tag_y_odom,
            "tag_yaw_deg": math.degrees(tag_yaw_odom),
            "goal_x": goal_x, "goal_y": goal_y,
            "goal_yaw_deg": math.degrees(goal_yaw),
            "actual_x": actual_x_from_tf, "actual_y": actual_y_from_tf,
            "actual_yaw_deg": math.degrees(actual_yaw_from_tf),
            "dx": dx, "dy": dy, "dist_err": dist_err,
            "angle_err_rad": angle_err,
            "angle_err_deg": math.degrees(angle_err),
            # 相机对准指标
            "cam_tag_x": tag_x_cam, "cam_tag_y": tag_y_cam, "cam_tag_z": tag_z_cam,
            "cam_tag_yaw_deg": math.degrees(tag_yaw_cam),
            "lateral_err": lateral_err,
            "align_2d_err": align_2d_err,
            # 轨迹
            "trajectory": trajectory,
            "duration_s": (odom_msgs[-1][0] - odom_msgs[0][0]) / 1e9,
        }


def analyze_group(group_dir: str, typestore) -> list[dict]:
    pattern = os.path.join(group_dir, "*", "*.db3")
    db_files = sorted(glob.glob(pattern))
    results = []
    for i, db_path in enumerate(db_files):
        test_name = f"T{i+1}"
        bag_dir = os.path.dirname(db_path)
        print(f"  分析 [{i+1}/{len(db_files)}] {test_name}...", end=" ")
        result = analyze_bag(bag_dir, typestore)
        if result:
            result["test"] = test_name
            results.append(result)
            print(f"距离误差={result['dist_err']:.3f}m, 角度误差={result['angle_err_deg']:.1f}°")
        else:
            print("失败")
    return results


def print_results(results: list[dict], tolerance: float, label: str):
    n = len(results)
    print(f"\n{'='*100}")
    print(f"  [{label}] AprilTag 导航分析结果 (容差: {tolerance:.2f}m, 共 {n} 次测试)")
    print(f"{'='*100}")
    print(f"  --- 导航终点误差 (odom 坐标系) ---")
    print(f"{'Test':<8} {'目标X':>7} {'目标Y':>7} {'实际X':>7} {'实际Y':>7} "
          f"{'X误差':>7} {'Y误差':>7} {'距离误差':>7} {'角度误差°':>8} {'结果':>6}")
    print("-" * 100)

    for r in results:
        # 以相机 2D 对准误差 (实际对接精度) 作为判定标准
        passed = r["align_2d_err"] <= tolerance
        print(f"{r['test']:<8} "
              f"{r['goal_x']:7.3f} {r['goal_y']:7.3f} "
              f"{r['actual_x']:7.3f} {r['actual_y']:7.3f} "
              f"{r['dx']:+7.3f} {r['dy']:+7.3f} "
              f"{r['dist_err']:7.3f} {r['angle_err_deg']:+8.2f} "
              f"{'PASS' if passed else 'FAIL':>6}")

    print(f"\n  --- 相机对准精度 (tag 在 camera_color_optical_frame 中) ---")
    print(f"{'Test':<8} {'tag_X':>8} {'tag_Y':>8} {'tag_Z':>8} {'tag_Yaw°':>9} {'|X|对准':>8} {'2D对准':>8}")
    print("-" * 70)
    for r in results:
        print(f"{r['test']:<8} {r['cam_tag_x']:8.4f} {r['cam_tag_y']:8.4f} "
              f"{r['cam_tag_z']:8.4f} {r['cam_tag_yaw_deg']:+9.2f} "
              f"{r['lateral_err']:8.4f} {r['align_2d_err']:8.4f}")

    avg_dx = sum(r["dx"] for r in results) / n
    avg_dy = sum(r["dy"] for r in results) / n
    avg_dist = sum(r["dist_err"] for r in results) / n
    avg_ang = sum(abs(r["angle_err_deg"]) for r in results) / n
    avg_lat = sum(r["lateral_err"] for r in results) / n
    avg_align = sum(r["align_2d_err"] for r in results) / n
    p = sum(1 for r in results if r["align_2d_err"] <= tolerance)

    print(f"\n  通过率 (相机2D对准 ≤ {tolerance:.2f}m): {p}/{n} ({100*p/n:.1f}%)")
    print(f"  平均 X 导航误差:    {avg_dx:+.4f} m")
    print(f"  平均 Y 导航误差:    {avg_dy:+.4f} m")
    print(f"  平均导航距离误差:   {avg_dist:.4f} m")
    print(f"  平均导航角度误差:   {avg_ang:.2f}°")
    print(f"  平均相机侧向对准:   {avg_lat:.4f} m")
    print(f"  平均相机2D对准误差: {avg_align:.4f} m")
    print(f"\n  注: 导航误差已修正 — 距离/角度均为 base_footprint 实际 vs 理想 (同一参考系)")
    print(f"  robot 几何 (base→camera 前向 0.175m 等) 已通过 TF 逆解自动计入")
    print(f"  相机对准误差是 AprilTag docking 精度的直接指标")


def print_comparison(r025: list[dict], r010: list[dict]):
    """打印两个容差级别的对比"""
    n025, n010 = len(r025), len(r010)

    def avg(lst, key):
        return sum(r[key] for r in lst) / len(lst)

    def avg_abs(lst, key):
        return sum(abs(r[key]) for r in lst) / len(lst)

    p025 = sum(1 for r in r025 if r["align_2d_err"] <= 0.25)
    p010_by_025 = sum(1 for r in r010 if r["align_2d_err"] <= 0.25)
    p010 = sum(1 for r in r010 if r["align_2d_err"] <= 0.10)

    print(f"\n{'='*100}")
    print(f"  容差 0.25m vs 0.10m 对比汇总")
    print(f"{'='*100}")
    print(f"{'指标':<28} {'0.25m容差组':>18} {'0.10m容差组':>18} {'变化':>12}")
    print("-" * 78)

    rows = [
        ("测试次数", n025, n010, ""),
        ("通过率@0.25m容差", f"{p025}/{n025} ({100*p025/n025:.0f}%)",
         f"{p010_by_025}/{n010} ({100*p010_by_025/n010:.0f}%)", ""),
        ("通过率@0.10m容差", "—",
         f"{p010}/{n010} ({100*p010/n010:.0f}%)", ""),
        ("平均导航距离误差 (m)",
         f"{avg(r025, 'dist_err'):.4f}", f"{avg(r010, 'dist_err'):.4f}",
         f"{avg(r010, 'dist_err') - avg(r025, 'dist_err'):+.4f}"),
        ("平均导航角度误差 (°)",
         f"{avg_abs(r025, 'angle_err_deg'):.2f}", f"{avg_abs(r010, 'angle_err_deg'):.2f}",
         f"{avg_abs(r010, 'angle_err_deg') - avg_abs(r025, 'angle_err_deg'):+.2f}"),
        ("平均相机|X|对准 (m)",
         f"{avg(r025, 'lateral_err'):.4f}", f"{avg(r010, 'lateral_err'):.4f}",
         f"{avg(r010, 'lateral_err') - avg(r025, 'lateral_err'):+.4f}"),
        ("平均相机2D对准 (m)",
         f"{avg(r025, 'align_2d_err'):.4f}", f"{avg(r010, 'align_2d_err'):.4f}",
         f"{avg(r010, 'align_2d_err') - avg(r025, 'align_2d_err'):+.4f}"),
        ("2D对准标准差 (m)",
         f"{np.std([r['align_2d_err'] for r in r025]):.4f}",
         f"{np.std([r['align_2d_err'] for r in r010]):.4f}", ""),
        ("距离误差标准差 (m)",
         f"{np.std([r['dist_err'] for r in r025]):.4f}",
         f"{np.std([r['dist_err'] for r in r010]):.4f}", ""),
    ]
    for label, v1, v2, delta in rows:
        print(f"  {label:<26} {v1:>18} {v2:>18} {delta:>12}")

    print(f"\n  结论: 容差从 0.25m 收紧至 0.10m 后,")
    if p010 == n010:
        print(f"  0.10m 组仍全部通过, 说明控制器精度足够。")
    else:
        print(f"  0.10m 组通过率下降至 {100*p010/n010:.0f}%。")
    print(f"  导航距离误差变化: {avg(r010, 'dist_err') - avg(r025, 'dist_err'):+.4f} m")
    print(f"  相机2D对准变化:   {avg(r010, 'align_2d_err') - avg(r025, 'align_2d_err'):+.4f} m")


def _save(fig, name, output_dir):
    path = os.path.join(output_dir, name)
    try:
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white", edgecolor="none")
    except TypeError:
        # Fallback for matplotlib compatibility issues (e.g., Python 3.14)
        fig.savefig(path, dpi=150, facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  {name}")


# ======================== 对比可视化 (单图模式, 便于论文排版) ========================

C_025 = "#2196F3"   # 蓝色: 0.25m 容差组
C_010 = "#FF5722"   # 橙色: 0.10m 容差组
LABEL_025 = "容差 0.25m"
LABEL_010 = "容差 0.10m"


def _ensure_ylim_room(ax, multiplier=1.25):
    """确保 y 轴有足够空间容纳数据标签"""
    ylim = ax.get_ylim()
    ax.set_ylim(ylim[0], ylim[1] * multiplier)


def plot_traj_single(results, tolerance, label, filename, output_dir, cmap):
    """单组轨迹图"""
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = cmap(np.linspace(0.35, 1.0, max(len(results), 1)))

    for i, r in enumerate(results):
        traj = np.array(r["trajectory"])
        ax.plot(traj[:, 1], traj[:, 2], color=colors[i], lw=1.2, alpha=0.85,
                label=f"{r['test']} (误差={r['dist_err']:.3f}m)")
        ax.scatter(traj[0, 1], traj[0, 2], color=colors[i], marker="o", s=50, zorder=5)
        ax.scatter(traj[-1, 1], traj[-1, 2], color=colors[i], marker="X", s=90,
                   edgecolors="white", linewidth=0.5, zorder=5)
        ax.scatter(r["goal_x"], r["goal_y"], color=colors[i], marker="s", s=90,
                   edgecolors="black", linewidth=0.6, zorder=6)
        ax.scatter(r["tag_x"], r["tag_y"], marker="*", s=200,
                   color=colors[i], edgecolors="black", linewidth=0.5, zorder=6)
        ax.plot([traj[-1, 1], r["goal_x"]], [traj[-1, 2], r["goal_y"]],
                color=colors[i], lw=0.7, linestyle="--", alpha=0.45)
        ax.add_patch(plt.Circle((r["goal_x"], r["goal_y"]), tolerance,
                                fill=False, color=colors[i], linestyle=":",
                                alpha=0.30, linewidth=1.0))

    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], marker="o", color="gray", linestyle="None", ms=8, label="起点"),
        Line2D([0], [0], marker="X", color="gray", linestyle="None", ms=10, label="终点"),
        Line2D([0], [0], marker="s", color="gray", linestyle="None", ms=8,
               markeredgecolor="black", label="目标位姿"),
        Line2D([0], [0], marker="*", color="gray", linestyle="None", ms=12,
               markeredgecolor="black", label="Tag位置"),
        Line2D([0], [0], color="gray", linestyle="--", lw=0.7, label="导航误差"),
        Line2D([0], [0], color="gray", linestyle=":", lw=1.0, label=f"容差圈({tolerance}m)"),
    ])
    ax.legend(handles, labels, loc="best", fontsize=7, ncol=2)
    pct = sum(1 for r in results if r["align_2d_err"] <= tolerance) / len(results) * 100
    ax.set_title(f"{label} — 机器人轨迹 (n={len(results)}, 通过率={pct:.0f}%)", fontsize=13)
    ax.set_xlabel("X (m)", fontsize=11)
    ax.set_ylabel("Y (m)", fontsize=11)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, filename, output_dir)


def plot_distance_error(r025, r010, output_dir):
    """导航距离误差分组柱状图"""
    fig, ax = plt.subplots(figsize=(12, 5))
    n_max = max(len(r025), len(r010))
    x = np.arange(n_max)
    w = 0.35
    d025 = [r["dist_err"] for r in r025]
    d010 = [r["dist_err"] for r in r010]
    b1 = ax.bar(x[:len(d025)] - w/2, d025, w, color=C_025, alpha=0.85, label=LABEL_025)
    b2 = ax.bar(x[:len(d010)] + w/2, d010, w, color=C_010, alpha=0.85, label=LABEL_010)
    ax.axhline(y=0.25, color=C_025, linestyle="--", lw=1.2, alpha=0.5)
    ax.axhline(y=0.10, color=C_010, linestyle="--", lw=1.2, alpha=0.5)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.3f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_025)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.3f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_010)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" for i in range(n_max)], fontsize=9)
    ax.set_ylabel("距离误差 (m)", fontsize=12)
    ax.set_title("导航距离误差对比", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    _ensure_ylim_room(ax, 1.30)
    fig.tight_layout()
    _save(fig, "fig3_distance_error.png", output_dir)


def plot_angle_error(r025, r010, output_dir):
    """导航角度误差分组柱状图 (修正标签溢出)"""
    fig, ax = plt.subplots(figsize=(12, 5))
    n_max = max(len(r025), len(r010))
    x = np.arange(n_max)
    w = 0.35
    a025 = [abs(r["angle_err_deg"]) for r in r025]
    a010 = [abs(r["angle_err_deg"]) for r in r010]
    ax.bar(x[:len(a025)] - w/2, a025, w, color=C_025, alpha=0.85, label=LABEL_025)
    ax.bar(x[:len(a010)] + w/2, a010, w, color=C_010, alpha=0.85, label=LABEL_010)
    for i in range(len(a025)):
        ax.text(i - w/2, a025[i] + 0.005, f"{a025[i]:.2f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_025)
    for i in range(len(a010)):
        ax.text(i + w/2, a010[i] + 0.005, f"{a010[i]:.2f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_010)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" for i in range(n_max)], fontsize=9)
    ax.set_ylabel("角度误差 (°)", fontsize=12)
    ax.set_title("导航角度误差对比", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    all_vals = a025 + a010
    ymax = max(all_vals) * 2.5 if max(all_vals) > 0 else 0.2
    ax.set_ylim(0, ymax)
    fig.tight_layout()
    _save(fig, "fig4_angle_error.png", output_dir)


def plot_lateral_alignment(r025, r010, output_dir):
    """相机侧向对准 |tag_X| 分组柱状图"""
    fig, ax = plt.subplots(figsize=(12, 5))
    n_max = max(len(r025), len(r010))
    x = np.arange(n_max)
    w = 0.35
    l025 = [r["lateral_err"] for r in r025]
    l010 = [r["lateral_err"] for r in r010]
    b1 = ax.bar(x[:len(l025)] - w/2, l025, w, color=C_025, alpha=0.85, label=LABEL_025)
    b2 = ax.bar(x[:len(l010)] + w/2, l010, w, color=C_010, alpha=0.85, label=LABEL_010)
    ax.axhline(y=0.10, color="red", linestyle="--", lw=1.2, alpha=0.5)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.4f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_025)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.4f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_010)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" for i in range(n_max)], fontsize=9)
    ax.set_ylabel("|tag_X| 侧向偏移 (m)", fontsize=12)
    ax.set_title("相机侧向对准对比", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    _ensure_ylim_room(ax, 1.30)
    fig.tight_layout()
    _save(fig, "fig5_lateral_alignment.png", output_dir)


def plot_2d_alignment(r025, r010, output_dir):
    """相机2D对准误差分组柱状图"""
    fig, ax = plt.subplots(figsize=(12, 5))
    n_max = max(len(r025), len(r010))
    x = np.arange(n_max)
    w = 0.35
    a025 = [r["align_2d_err"] for r in r025]
    a010 = [r["align_2d_err"] for r in r010]
    b1 = ax.bar(x[:len(a025)] - w/2, a025, w, color=C_025, alpha=0.85, label=LABEL_025)
    b2 = ax.bar(x[:len(a010)] + w/2, a010, w, color=C_010, alpha=0.85, label=LABEL_010)
    ax.axhline(y=0.25, color=C_025, linestyle="--", lw=1.2, alpha=0.5)
    ax.axhline(y=0.10, color=C_010, linestyle="--", lw=1.2, alpha=0.5)
    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.4f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_025)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.003, f"{h:.4f}", ha="center",
                va="bottom", fontsize=8, fontweight="bold", color=C_010)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{i+1}" for i in range(n_max)], fontsize=9)
    ax.set_ylabel("2D对准误差 (m)", fontsize=12)
    ax.set_title("相机2D对准误差对比", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    _ensure_ylim_room(ax, 1.30)
    fig.tight_layout()
    _save(fig, "fig6_2d_alignment.png", output_dir)


def plot_scatter_alignment(r025, r010, output_dir):
    """相机平面对准散点 — 两组叠加"""
    fig, ax = plt.subplots(figsize=(9, 9))
    pts_025 = np.array([[r["cam_tag_x"], r["cam_tag_y"]] for r in r025])
    pts_010 = np.array([[r["cam_tag_x"], r["cam_tag_y"]] for r in r010])
    ax.scatter(pts_025[:, 0], pts_025[:, 1], c=C_025, marker="o", s=130,
               edgecolors="black", linewidth=0.8, zorder=4, label=f"{LABEL_025} (n={len(r025)})")
    ax.scatter(pts_010[:, 0], pts_010[:, 1], c=C_010, marker="s", s=100,
               edgecolors="black", linewidth=0.8, zorder=4, label=f"{LABEL_010} (n={len(r010)})")
    for i, r in enumerate(r025):
        ax.annotate(f"025-T{i+1}", (r["cam_tag_x"] + 0.004, r["cam_tag_y"] + 0.004),
                    fontsize=6, color=C_025, alpha=0.8)
    for i, r in enumerate(r010):
        ax.annotate(f"010-T{i+1}", (r["cam_tag_x"] + 0.004, r["cam_tag_y"] - 0.014),
                    fontsize=6, color=C_010, alpha=0.8)

    ax.scatter(0, 0, marker="+", s=400, c="red", linewidth=3, zorder=6, label="理想对准点 (0,0)")
    ax.add_patch(plt.Circle((0, 0), 0.05, fill=False, color="red", linestyle="-", alpha=0.5, lw=1.5, label="5 cm"))
    ax.add_patch(plt.Circle((0, 0), 0.10, fill=False, color="orange", linestyle="--", alpha=0.4, lw=1.0, label="10 cm"))
    ax.add_patch(plt.Circle((0, 0), 0.25, fill=False, color="gray", linestyle=":", alpha=0.35, lw=0.8, label="25 cm"))
    ax.axhline(y=0, color="gray", lw=0.5, linestyle="--", alpha=0.3)
    ax.axvline(x=0, color="gray", lw=0.5, linestyle="--", alpha=0.3)
    ax.set_xlabel("tag 侧向偏移 X (m)", fontsize=12)
    ax.set_ylabel("tag 垂直偏移 Y (m)", fontsize=12)
    ax.set_title("相机平面对准散点对比 — 容差 0.25m vs 0.10m", fontsize=13)
    ax.legend(loc="best", fontsize=9, ncol=2)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig7_scatter.png", output_dir)


def plot_metrics_summary(r025, r010, output_dir):
    """关键指标均值对比柱状图"""
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ["平均距离\n误差(m)", "平均角度\n误差(°)", "平均相机\n|X|对准(m)",
               "平均相机\n2D对准(m)", "2D对准\n标准差(m)"]
    v025 = [
        np.mean([r["dist_err"] for r in r025]),
        np.mean([abs(r["angle_err_deg"]) for r in r025]),
        np.mean([r["lateral_err"] for r in r025]),
        np.mean([r["align_2d_err"] for r in r025]),
        np.std([r["align_2d_err"] for r in r025]),
    ]
    v010 = [
        np.mean([r["dist_err"] for r in r010]),
        np.mean([abs(r["angle_err_deg"]) for r in r010]),
        np.mean([r["lateral_err"] for r in r010]),
        np.mean([r["align_2d_err"] for r in r010]),
        np.std([r["align_2d_err"] for r in r010]),
    ]
    x = np.arange(len(metrics))
    w = 0.30
    bars1 = ax.bar(x - w/2, v025, w, color=C_025, alpha=0.85, edgecolor="white", label=LABEL_025)
    bars2 = ax.bar(x + w/2, v010, w, color=C_010, alpha=0.85, edgecolor="white", label=LABEL_010)
    for bar, val in zip(bars1, v025):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
                f"{val:.3f}" if val < 1 else f"{val:.2f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_025)
    for bar, val in zip(bars2, v010):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.004,
                f"{val:.3f}" if val < 1 else f"{val:.2f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_010)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_title("关键指标均值对比 — 容差 0.25m vs 0.10m", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    _ensure_ylim_room(ax, 1.35)
    fig.tight_layout()
    _save(fig, "fig8_metrics_summary.png", output_dir)


def plot_pass_rate(r025, r010, output_dir):
    """通过率对比柱状图"""
    fig, ax = plt.subplots(figsize=(7, 5))
    p025_at_025 = sum(1 for r in r025 if r["align_2d_err"] <= 0.25) / len(r025) * 100
    p010_at_025 = sum(1 for r in r010 if r["align_2d_err"] <= 0.25) / len(r010) * 100
    p025_at_010 = sum(1 for r in r025 if r["align_2d_err"] <= 0.10) / len(r025) * 100
    p010_at_010 = sum(1 for r in r010 if r["align_2d_err"] <= 0.10) / len(r010) * 100

    labels = ["0.25m组\n@0.25m容差", "0.10m组\n@0.25m容差",
              "0.25m组\n@0.10m容差", "0.10m组\n@0.10m容差"]
    vals = [p025_at_025, p010_at_025, p025_at_010, p010_at_010]
    colors = [C_025, C_010, C_025, C_010]
    alphas = [0.85, 0.85, 0.45, 0.85]

    bars = ax.bar(labels, vals, color=colors, edgecolor="white", linewidth=0.8)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=14, fontweight="bold")
    ax.set_ylabel("通过率 (%)", fontsize=12)
    ax.set_title("通过率对比", fontsize=13)
    ax.set_ylim(0, 120)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, "fig9_pass_rate.png", output_dir)


def main():
    base = os.path.dirname(os.path.abspath(__file__))
    data_025 = os.path.join(base, "tag_navi_data", "025")
    data_010 = os.path.join(base, "tag_navi_data", "010")

    # 输出目录
    output_dir = os.path.join(base, "comparison_figures")
    os.makedirs(output_dir, exist_ok=True)

    print("加载 ROS2 Foxy 消息类型定义...")
    typestore = get_typestore(Stores.ROS2_FOXY)

    # ---- 分析 0.25m 容差组 ----
    print(f"\n{'='*60}")
    print("  [1/2] 分析容差 0.25m 组 (tag_navi_data/025/)")
    print(f"{'='*60}")
    r025 = analyze_group(data_025, typestore)
    if r025:
        print_results(r025, 0.25, "0.25m容差组")

    # ---- 分析 0.10m 容差组 ----
    print(f"\n{'='*60}")
    print("  [2/2] 分析容差 0.10m 组 (tag_navi_data/010/)")
    print(f"{'='*60}")
    r010 = analyze_group(data_010, typestore)
    if r010:
        print_results(r010, 0.10, "0.10m容差组")

    if not r025 and not r010:
        print("无有效数据")
        return

    # ---- 对比汇总 ----
    if r025 and r010:
        print_comparison(r025, r010)

    # ---- 生成对比图表 (9 张独立图) ----
    print(f"\n生成对比图表 → {output_dir}/")
    if r025 and r010:
        cmap_025 = plt.cm.Blues
        cmap_010 = plt.cm.Oranges
        # 图1-2: 轨迹
        plot_traj_single(r025, 0.25, LABEL_025, "fig1_trajectory_025.png", output_dir, cmap_025)
        plot_traj_single(r010, 0.10, LABEL_010, "fig2_trajectory_010.png", output_dir, cmap_010)
        # 图3-4: 导航误差
        plot_distance_error(r025, r010, output_dir)
        plot_angle_error(r025, r010, output_dir)
        # 图5-6: 相机对准
        plot_lateral_alignment(r025, r010, output_dir)
        plot_2d_alignment(r025, r010, output_dir)
        # 图7: 散点
        plot_scatter_alignment(r025, r010, output_dir)
        # 图8-9: 汇总
        plot_metrics_summary(r025, r010, output_dir)
        plot_pass_rate(r025, r010, output_dir)
    elif r025:
        cmap_025 = plt.cm.Blues
        plot_traj_single(r025, 0.25, LABEL_025, "fig1_trajectory_025.png", output_dir, cmap_025)
    elif r010:
        cmap_010 = plt.cm.Oranges
        plot_traj_single(r010, 0.10, LABEL_010, "fig2_trajectory_010.png", output_dir, cmap_010)

    print(f"\n全部图表已保存至: {output_dir}/")


if __name__ == "__main__":
    main()
