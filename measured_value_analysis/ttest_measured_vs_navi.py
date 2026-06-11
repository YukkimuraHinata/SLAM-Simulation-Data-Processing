"""
独立样本 t 检验：实测数据 (measured_value.csv) vs ROS2 仿真数据 (navi_data025)
比较指标：X方向误差、Y方向误差、总距离误差、角度误差
"""

import math
import os
import glob
from pathlib import Path
import numpy as np
from scipy import stats
from rosbags.highlevel import AnyReader
from rosbags.typesys.stores import Stores, get_typestore

# ---------- 路径 ----------
BASE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(os.path.dirname(BASE), "measured_value.csv")
NAVI_DIR = os.path.join(os.path.dirname(BASE), "navi_data025")
OUTPUT = BASE

# ---------- 容差 (与 navi_data025 一致) ----------
DIST_TOL = 0.25
ANGLE_TOL_RAD = 0.25
ANGLE_TOL_DEG = math.degrees(ANGLE_TOL_RAD)

# ===================== 1. 读取实测数据 =====================
def load_measured_csv(path: str) -> dict:
    """读取 measured_value.csv, 返回各指标列表"""
    dx_list, dy_list, dist_list, ang_list = [], [], [], []
    with open(path, "r", encoding="latin-1") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue
            try:
                dx = float(parts[3])
                dy = float(parts[4])
                ang = float(parts[5])
                dist = math.sqrt(dx**2 + dy**2)
                dx_list.append(dx)
                dy_list.append(dy)
                dist_list.append(dist)
                ang_list.append(ang)
            except ValueError:
                continue
    return {"dx": dx_list, "dy": dy_list, "dist": dist_list, "ang": ang_list}


# ===================== 2. 读取 ROS2 仿真数据 =====================
def quat_to_yaw(orientation) -> float:
    q = orientation
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def normalize_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def load_navi_data(navi_dir: str, typestore) -> dict:
    """读取 navi_data025 下所有 bag, 返回各指标列表"""
    pattern = os.path.join(navi_dir, "*", "*.db3")
    db_files = sorted(glob.glob(pattern))
    dx_list, dy_list, dist_list, ang_list = [], [], [], []

    for db_path in db_files:
        bag_dir = os.path.dirname(db_path)
        test_name = os.path.basename(bag_dir)
        try:
            with AnyReader([Path(bag_dir)], default_typestore=typestore) as reader:
                last_plan = None
                last_odom = None
                for conn, _ts, raw in reader.messages():
                    msg = reader.deserialize(raw, conn.msgtype)
                    if conn.topic == "/plan":
                        last_plan = msg
                    elif conn.topic == "/odom":
                        last_odom = msg
                if last_plan is None or last_odom is None:
                    print(f"  [SKIP] {test_name}: 无 /plan 或 /odom 消息")
                    continue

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
                dist = math.sqrt(dx**2 + dy**2)
                ang = normalize_angle(actual_yaw - goal_yaw)

                dx_list.append(dx)
                dy_list.append(dy)
                dist_list.append(dist)
                ang_list.append(math.degrees(ang))
        except Exception as e:
            print(f"  [ERR] {test_name}: {e}")

    return {"dx": dx_list, "dy": dy_list, "dist": dist_list, "ang": ang_list}


# ===================== 3. t 检验与报告 =====================
def run_ttest(measured: dict, navi: dict) -> str:
    """对 4 项指标逐一做独立样本 t 检验, 返回报告文本"""
    metrics = [
        ("X 方向误差 (dx)",     "dx",   "m"),
        ("Y 方向误差 (dy)",     "dy",   "m"),
        ("总距离误差 sqrt(dx^2+dy^2)", "dist", "m"),
        ("角度误差 (angle)",    "ang",  "°"),
    ]

    lines = []
    lines.append("=" * 78)
    lines.append("  独立样本 t 检验: 实测数据 vs ROS2 仿真数据 (navi_data025)")
    lines.append("=" * 78)
    lines.append(f"  容差: 位置 {DIST_TOL}m, 角度 {ANGLE_TOL_RAD}rad ({ANGLE_TOL_DEG:.1f}°)")
    lines.append(f"  实测样本数: n1 = {len(measured['dx'])}")
    lines.append(f"  仿真样本数: n2 = {len(navi['dx'])}")
    lines.append("-" * 78)

    for name, key, unit in metrics:
        s1 = np.array(measured[key])
        s2 = np.array(navi[key])

        # 描述统计
        m1, std1 = np.mean(s1), np.std(s1, ddof=1)
        m2, std2 = np.mean(s2), np.std(s2, ddof=1)

        # 独立样本 t 检验 (Welch's t-test, 不假设方差齐性)
        t_stat, p_value = stats.ttest_ind(s1, s2, equal_var=False)

        # Cohen's d 效应量
        pooled_std = math.sqrt((std1**2 + std2**2) / 2)
        cohens_d = (m1 - m2) / pooled_std if pooled_std > 0 else 0

        # 显著性
        if p_value < 0.001:
            sig = "*** (极显著)"
        elif p_value < 0.01:
            sig = "**  (非常显著)"
        elif p_value < 0.05:
            sig = "*   (显著)"
        else:
            sig = "n.s.(不显著)"

        lines.append(f"\n  [{name}]")
        lines.append(f"    实测: 均值={m1:+.4f} {unit}, 标准差={std1:.4f} {unit}")
        lines.append(f"    仿真: 均值={m2:+.4f} {unit}, 标准差={std2:.4f} {unit}")
        lines.append(f"    t 统计量 = {t_stat:+.4f}")
        lines.append(f"    p 值     = {p_value:.6f}")
        lines.append(f"    Cohen's d = {cohens_d:+.4f}")
        lines.append(f"    结论: {sig}")

        if key == "dist":
            pass1 = sum(1 for v in s1 if v < DIST_TOL)
            pass2 = sum(1 for v in s2 if v < DIST_TOL)
            lines.append(f"    距离通过率: 实测 {pass1}/{len(s1)}, 仿真 {pass2}/{len(s2)}")
        if key == "ang":
            pass1 = sum(1 for v in s1 if abs(v) < ANGLE_TOL_DEG)
            pass2 = sum(1 for v in s2 if abs(v) < ANGLE_TOL_DEG)
            lines.append(f"    角度通过率: 实测 {pass1}/{len(s1)}, 仿真 {pass2}/{len(s2)}")

    lines.append("\n" + "=" * 78)
    lines.append("  说明: p<0.05 表示两组数据存在统计学显著差异")
    lines.append("  Cohen's d: 0.2=小效应, 0.5=中等效应, 0.8=大效应")
    lines.append("=" * 78)
    return "\n".join(lines)


# ===================== 主程序 =====================
if __name__ == "__main__":
    # 1. 读取实测数据
    print("读取实测数据...")
    measured = load_measured_csv(CSV_PATH)
    print(f"  实测: {len(measured['dx'])} 条")

    # 2. 读取 ROS2 仿真数据
    print("加载 ROS2 Humble 消息类型定义...")
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    print(f"读取仿真数据 ({NAVI_DIR})...")
    navi = load_navi_data(NAVI_DIR, typestore)
    print(f"  仿真: {len(navi['dx'])} 条")

    # 3. t 检验
    report = run_ttest(measured, navi)
    print("\n" + report)

    # 4. 保存报告
    report_path = os.path.join(OUTPUT, "ttest_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n报告已保存至: {report_path}")
