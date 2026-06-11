#!/usr/bin/env python3
"""
AprilTag 官方库识别完整演示
============================
使用 OpenCV ArUco 模块（内置官方 AprilTag 3 算法库）识别 AprilTag，
并逐步展示图像预处理和检测的中间过程：

  1. 加载原图
  2. 灰度化
  3. 中值滤波（去噪）
  4. 高斯模糊（平滑）
  5. 自适应阈值（二值化）
  6. Canny 边缘检测
  7. 官方 AprilTag 检测器 → 识别标签
  8. 角点标记
  9. 透视矫正（提取标签为正视图）
  10. 最终标注结果

依赖: opencv-contrib-python, numpy
"""

import sys
import io
# 强制 UTF-8 输出，避免 Windows GBK 编码问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import cv2
import numpy as np
import os

# ============================================================
# 配置
# ============================================================
INPUT_FILE = "camera_raw.jpg"
OUTPUT_DIR = "."

# 支持的 AprilTag 字典族（从大到小尝试）
APRILTAG_FAMILIES = [
    cv2.aruco.DICT_APRILTAG_36H11,
    cv2.aruco.DICT_APRILTAG_25H9,
    cv2.aruco.DICT_APRILTAG_16H5,
]

STEP_FILES = [
    "official_step01_original.jpg",
    "official_step02_grayscale.jpg",
    "official_step03_median_filter.jpg",
    "official_step04_gaussian_blur.jpg",
    "official_step05_adaptive_threshold.jpg",
    "official_step06_canny_edges.jpg",
    "official_step07_tags_detected.jpg",
    "official_step08_corners_detail.jpg",
    "official_step09_tag_extracted.jpg",
    "official_step10_final_result.jpg",
]


# ============================================================
# 工具函数
# ============================================================

def save_image(arr, filename, is_gray=False):
    """保存图像（自动判断灰度/彩色）。"""
    path = os.path.join(OUTPUT_DIR, filename)
    if is_gray or (arr.ndim == 2):
        cv2.imwrite(path, arr)
    else:
        cv2.imwrite(path, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    size_kb = os.path.getsize(path) / 1024
    print(f"  [保存] {filename} ({size_kb:.1f} KB)")
    return path


def plot_text(img, text, pos=(20, 50), color=(0, 255, 0), scale=1.2):
    """在图像上叠加文字。"""
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2, cv2.LINE_AA)


# ============================================================
# 各步骤实现
# ============================================================

def step01_load_original(path):
    """步骤 1：加载原图。"""
    print("=" * 60)
    print("步骤 1：加载原始图像")
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise FileNotFoundError(f"无法读取图像: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]
    print(f"  图像尺寸: {w} × {h}")
    print(f"  通道数: {img_rgb.shape[2]}")
    print(f"  数据类型: {img_rgb.dtype}")

    # 保存带标注的原图
    annotated = img_rgb.copy()
    plot_text(annotated, f"Original: {w}x{h}", (20, 50), (0, 255, 0))
    save_image(annotated, STEP_FILES[0])
    return img_rgb


def step02_grayscale(img_rgb):
    """步骤 2：灰度化。"""
    print("=" * 60)
    print("步骤 2：RGB → 灰度变换 (BT.601)")
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    print(f"  灰度图尺寸: {gray.shape[1]} × {gray.shape[0]}")
    print(f"  像素范围: [{gray.min()}, {gray.max()}]")
    print(f"  均值: {gray.mean():.1f}, 标准差: {gray.std():.1f}")

    # 保存带标注的灰度图
    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    plot_text(annotated, "Grayscale (BT.601)", (20, 50), (255, 255, 0))
    plot_text(annotated, f"Mean={gray.mean():.0f} Std={gray.std():.0f}", (20, 90), (255, 255, 0), 0.8)
    save_image(annotated, STEP_FILES[1])
    return gray


def step03_median_filter(gray):
    """步骤 3：中值滤波（去椒盐噪声）。"""
    print("=" * 60)
    print("步骤 3：中值滤波 (去除椒盐噪声)")
    ksize = 5
    filtered = cv2.medianBlur(gray, ksize)
    print(f"  滤波器核大小: {ksize}×{ksize}")
    print(f"  中值滤波特点: 保留边缘的同时去除孤立噪点")

    # 可视化差异
    diff = cv2.absdiff(gray, filtered)
    diff_vis = cv2.applyColorMap(
        cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX), cv2.COLORMAP_HOT)

    # 并排对比显示
    h, w = gray.shape
    comparison = np.zeros((h, w * 3, 3), dtype=np.uint8)
    comparison[:, :w] = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    comparison[:, w:2*w] = cv2.cvtColor(filtered, cv2.COLOR_GRAY2RGB)
    comparison[:, 2*w:] = cv2.resize(diff_vis, (w, h))
    plot_text(comparison, "Original", (10, 40), (0, 255, 0), 0.8)
    plot_text(comparison, "Median Filter (5x5)", (w + 10, 40), (0, 255, 0), 0.8)
    plot_text(comparison, "Difference Map", (2*w + 10, 40), (0, 255, 0), 0.8)
    save_image(comparison, STEP_FILES[2])
    return filtered


def step04_gaussian_blur(gray):
    """步骤 4：高斯模糊（平滑降噪）。"""
    print("=" * 60)
    print("步骤 4：高斯模糊 (平滑降噪)")
    sigma = 2.0
    ksize = int(6 * sigma + 1) | 1  # 3-sigma 规则
    blurred = cv2.GaussianBlur(gray, (ksize, ksize), sigma)
    print(f"  核大小: {ksize}×{ksize}, sigma = {sigma}")
    print(f"  作用: 平滑纹理细节，增强大尺度特征")

    # 并排对比
    h, w = gray.shape
    comparison = np.zeros((h, w * 2, 3), dtype=np.uint8)
    comparison[:, :w] = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    comparison[:, w:] = cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)
    plot_text(comparison, "Before Blur", (10, 40), (0, 255, 0), 0.8)
    plot_text(comparison, f"Gaussian Blur (σ={sigma})", (w + 10, 40), (0, 255, 0), 0.8)
    save_image(comparison, STEP_FILES[3])
    return blurred


def step05_adaptive_threshold(gray):
    """步骤 5：自适应阈值二值化。"""
    print("=" * 60)
    print("步骤 5：自适应阈值二值化")

    # 两种方法对比
    block_size = max(15, min(gray.shape[0], gray.shape[1]) // 20) | 1
    C = 5

    adaptive_mean = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, block_size, C)

    adaptive_gaussian = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, block_size, C)

    # Otsu 全局阈值（对比参考）
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    white_ratio = np.sum(adaptive_gaussian == 255) / adaptive_gaussian.size * 100
    print(f"  块大小: {block_size}×{block_size}, 偏移常数 C = {C}")
    print(f"  白色像素比例 (自适应高斯): {white_ratio:.1f}%")

    # 三种方法并排对比
    h, w = gray.shape
    comparison = np.zeros((h, w * 3, 3), dtype=np.uint8)
    comparison[:, :w] = cv2.cvtColor(adaptive_mean, cv2.COLOR_GRAY2RGB)
    comparison[:, w:2*w] = cv2.cvtColor(adaptive_gaussian, cv2.COLOR_GRAY2RGB)
    comparison[:, 2*w:] = cv2.cvtColor(otsu, cv2.COLOR_GRAY2RGB)
    plot_text(comparison, "Adaptive Mean", (10, 40), (0, 255, 0), 0.7)
    plot_text(comparison, "Adaptive Gaussian", (w + 10, 40), (0, 255, 0), 0.7)
    plot_text(comparison, f"Otsu Global", (2*w + 10, 40), (0, 255, 0), 0.7)
    save_image(comparison, STEP_FILES[4])
    return adaptive_gaussian


def step06_canny_edges(gray):
    """步骤 6：Canny 边缘检测。"""
    print("=" * 60)
    print("步骤 6：Canny 边缘检测")

    # 自动计算阈值
    median_val = np.median(gray)
    sigma = 0.33
    low = int(max(0, (1.0 - sigma) * median_val))
    high = int(min(255, (1.0 + sigma) * median_val))

    edges = cv2.Canny(gray, low, high)
    edge_count = np.sum(edges == 255)
    print(f"  低阈值: {low}, 高阈值: {high} (基于中值 {median_val:.0f})")
    print(f"  边缘像素数: {edge_count}")
    print(f"  边缘密度: {edge_count / edges.size * 100:.1f}%")

    # 叠加在原图上的边缘
    overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    overlay[edges == 255] = [0, 255, 0]

    h, w = gray.shape
    comparison = np.zeros((h, w * 2, 3), dtype=np.uint8)
    comparison[:, :w] = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    comparison[:, w:] = overlay
    plot_text(comparison, f"Canny Edges ({edge_count} px)", (10, 40), (0, 255, 0), 0.7)
    plot_text(comparison, "Edges Overlay", (w + 10, 40), (0, 255, 0), 0.7)
    save_image(comparison, STEP_FILES[5])
    return edges


def step07_april_tag_detect(gray, img_rgb):
    """步骤 7：使用官方 AprilTag 检测器识别标签。"""
    print("=" * 60)
    print("步骤 7：官方 AprilTag 检测器 (AprilTag 3 算法)")

    detected_tags = []
    best_detector_params = None

    # 尝试每种字典族
    for dict_type in APRILTAG_FAMILIES:
        dict_name = [k for k, v in cv2.aruco.__dict__.items()
                     if v == dict_type][0]
        print(f"\n  尝试字典: {dict_name} ...")

        dictionary = cv2.aruco.getPredefinedDictionary(dict_type)

        # 创建 AprilTag 检测器参数
        detector_params = cv2.aruco.DetectorParameters()

        # AprilTag 专用优化参数
        detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        detector_params.cornerRefinementMaxIterations = 100
        detector_params.cornerRefinementMinAccuracy = 0.01

        # 多边形逼近精度
        detector_params.polygonalApproxAccuracyRate = 0.05
        # 最小/最大标记大小（相对于图像）
        detector_params.minMarkerPerimeterRate = 0.01
        detector_params.maxMarkerPerimeterRate = 0.8
        # 自适应阈值参数
        detector_params.adaptiveThreshWinSizeMin = 3
        detector_params.adaptiveThreshWinSizeMax = 23
        detector_params.adaptiveThreshWinSizeStep = 10

        detector = cv2.aruco.ArucoDetector(dictionary, detector_params)

        # 执行检测
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            print(f"    ✓ 检测到 {len(ids)} 个 AprilTag (字典: {dict_name})")
            for i, tag_id in enumerate(ids.flatten()):
                print(f"      Tag ID: {tag_id}")
                corner_pts = corners[i][0]
                for j, pt in enumerate(corner_pts):
                    print(f"        角点 {j}: ({pt[0]:.1f}, {pt[1]:.1f})")
            detected_tags.append((dict_name, corners, ids))
        else:
            print(f"    ✗ 未检测到标签")

    # 绘制检测结果
    annotated = img_rgb.copy()
    all_corners = []
    all_ids = []

    for dict_name, corners_list, ids_list in detected_tags:
        all_corners.extend(corners_list)
        all_ids.extend(ids_list.flatten() if ids_list is not None else [])

        cv2.aruco.drawDetectedMarkers(annotated, corners_list, ids_list)

    if not detected_tags:
        print("\n  [!] 所有字典均未检测到标签，尝试放宽参数...")

        # 放宽参数再试
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36H11)
        detector_params = cv2.aruco.DetectorParameters()
        detector_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
        detector_params.adaptiveThreshWinSizeMin = 3
        detector_params.adaptiveThreshWinSizeMax = 30
        detector_params.adaptiveThreshWinSizeStep = 4
        detector_params.minMarkerPerimeterRate = 0.005
        detector_params.polygonalApproxAccuracyRate = 0.08

        detector = cv2.aruco.ArucoDetector(dictionary, detector_params)
        corners, ids, rejected = detector.detectMarkers(gray)

        if ids is not None and len(ids) > 0:
            print(f"  ✓ 放宽参数后检测到 {len(ids)} 个标签")
            cv2.aruco.drawDetectedMarkers(annotated, corners, ids)
            all_corners = corners
            all_ids = ids.flatten()
            detected_tags.append(("DICT_APRILTAG_36H11 (relaxed)", corners, ids))
        else:
            print("  [!] 仍未检测到标签")

    plot_text(annotated, f"AprilTag Detection: {len(all_ids)} tag(s)", (20, 50), (0, 255, 0))
    save_image(annotated, STEP_FILES[6])

    return detected_tags, annotated


def step08_corner_detail(img_rgb, detected_tags):
    """步骤 8：角点详细标注。"""
    print("=" * 60)
    print("步骤 8：角点详细标注与排序")

    if not detected_tags:
        print("  [!] 无可用标签")
        save_image(img_rgb, STEP_FILES[7])
        return []

    annotated = img_rgb.copy()
    all_tag_info = []

    # 为每个标签的角点编号
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 200, 0)]  # 红绿蓝橙
    corner_names = ["TL(0)", "TR(1)", "BR(2)", "BL(3)"]

    for dict_name, corners_list, ids_list in detected_tags:
        for tag_idx, (corner_set, tag_id) in enumerate(zip(corners_list, ids_list)):
            pts = corner_set[0]  # (4, 2)
            tid = int(tag_id.item()) if hasattr(tag_id, 'item') else int(tag_id)

            # 绘制四边形边框
            for i in range(4):
                pt1 = tuple(pts[i].astype(int))
                pt2 = tuple(pts[(i + 1) % 4].astype(int))
                cv2.line(annotated, pt1, pt2, (0, 255, 0), 3)

            # 绘制角点圆圈和标签
            for i in range(4):
                cx, cy = int(pts[i][0]), int(pts[i][1])
                radius = max(6, min(annotated.shape[1], annotated.shape[0]) // 100)
                cv2.circle(annotated, (cx, cy), radius, colors[i], -1)
                cv2.circle(annotated, (cx, cy), radius + 1, (255, 255, 255), 2)
                cv2.putText(annotated, corner_names[i],
                            (cx + radius + 5, cy - radius - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[i], 2)

            # 在标签中心显示 ID
            center = tuple(np.mean(pts, axis=0).astype(int))
            cv2.putText(annotated, f"ID:{tid}",
                        (center[0] - 30, center[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2,
                        cv2.LINE_AA)

            all_tag_info.append({
                'id': tid,
                'corners': pts,
                'center': center,
                'dict': dict_name,
            })
            print(f"  Tag ID={tid} [{dict_name}]:")
            for i, (name, pt) in enumerate(zip(corner_names, pts)):
                print(f"    {name}: ({pt[0]:.1f}, {pt[1]:.1f})")

    save_image(annotated, STEP_FILES[7])
    return all_tag_info


def step09_extract_tag(gray, all_tag_info):
    """步骤 9：提取并矫正标签（透视变换）。"""
    print("=" * 60)
    print("步骤 9：透视矫正 — 提取标签为正视图")

    if not all_tag_info:
        print("  [!] 无可用标签")
        return None

    num_tags = len(all_tag_info)
    tag_size = 200  # 矫正后大小
    margin = 10
    canvas_w = (tag_size + margin) * num_tags + margin
    canvas_h = tag_size + 2 * margin
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 200

    for idx, tag_info in enumerate(all_tag_info):
        src_pts = tag_info['corners'].astype(np.float32)
        dst_pts = np.array([
            [0, 0],
            [tag_size - 1, 0],
            [tag_size - 1, tag_size - 1],
            [0, tag_size - 1],
        ], dtype=np.float32)

        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        print(f"\n  Tag ID={tag_info['id']} 单应性矩阵 H:")
        for row in H:
            print(f"    [{row[0]:.6f}, {row[1]:.6f}, {row[2]:.6f}]")

        warped = cv2.warpPerspective(gray, H, (tag_size, tag_size))
        warped_rgb = cv2.cvtColor(warped, cv2.COLOR_GRAY2RGB)

        # 二值化矫正后的图像
        _, warped_binary = cv2.threshold(warped, 0, 255,
                                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 放到画布上
        x_offset = margin + idx * (tag_size + margin)
        y_offset = margin

        # 显示二值化版本
        canvas[y_offset:y_offset+tag_size, x_offset:x_offset+tag_size] = \
            cv2.cvtColor(warped_binary, cv2.COLOR_GRAY2RGB)

        # 标注
        cv2.putText(canvas, f"Tag ID:{tag_info['id']}",
                    (x_offset + 5, y_offset + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)

        # 绘制网格线（6×6 for 36h11）
        for i in range(1, 6):
            pos = int(i * tag_size / 6)
            cv2.line(canvas,
                     (x_offset + pos, y_offset),
                     (x_offset + pos, y_offset + tag_size),
                     (0, 255, 0), 1)
            cv2.line(canvas,
                     (x_offset, y_offset + pos),
                     (x_offset + tag_size, y_offset + pos),
                     (0, 255, 0), 1)

    save_image(canvas, STEP_FILES[8])
    return canvas


def step10_final_result(img_rgb, all_tag_info, detected_tags):
    """步骤 10：最终结果汇总。"""
    print("=" * 60)
    print("步骤 10：最终识别结果")

    result = img_rgb.copy()

    if all_tag_info:
        for tag_info in all_tag_info:
            pts = tag_info['corners']
            tid = tag_info['id']

            # 绘制填充的半透明四边形
            overlay = result.copy()
            pts_int = np.array([pts.astype(int)])
            cv2.fillPoly(overlay, pts_int, (0, 255, 0))
            result = cv2.addWeighted(result, 0.7, overlay, 0.3, 0)

            # 绘制边框
            for i in range(4):
                pt1 = tuple(pts[i].astype(int))
                pt2 = tuple(pts[(i + 1) % 4].astype(int))
                cv2.line(result, pt1, pt2, (0, 255, 0), 3)

            # 绘制中心标签
            center = tag_info['center']
            cv2.putText(result, f"ID:{tid}",
                        (center[0] - 35, center[1] + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3,
                        cv2.LINE_AA)

    # 汇总信息
    y_pos = 50
    plot_text(result, "=== AprilTag Detection Result ===", (20, y_pos), (0, 255, 255), 1.0)
    y_pos += 40

    total_tags = len(all_tag_info)
    plot_text(result, f"Total Tags Detected: {total_tags}", (20, y_pos), (0, 255, 0), 0.9)
    y_pos += 35

    for tag_info in all_tag_info:
        plot_text(result, f"  Tag ID: {tag_info['id']}  [{tag_info['dict']}]",
                  (20, y_pos), (255, 255, 255), 0.7)
        y_pos += 30

    if total_tags == 0:
        plot_text(result, "No AprilTags found!", (20, y_pos), (0, 0, 255), 1.0)
        plot_text(result, "Tips: check lighting, focus, and tag family",
                  (20, y_pos + 35), (200, 200, 200), 0.6)

    save_image(result, STEP_FILES[9])

    # 打印摘要
    print(f"\n  {'='*40}")
    print(f"  识别结果汇总")
    print(f"  {'='*40}")
    print(f"  检测到 AprilTag 数量: {total_tags}")
    for tag_info in all_tag_info:
        print(f"    - Tag ID: {tag_info['id']}  (字典: {tag_info['dict']})")
    if total_tags == 0:
        print(f"    (未检测到标签)")
    print(f"  {'='*40}")

    return result


# ============================================================
# 主流程
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("|  AprilTag 官方库识别流程演示")
    print("|  使用: OpenCV ArUco (内置 AprilTag 3 算法)")
    print(f"|  输入: {INPUT_FILE}")
    print("=" * 60 + "\n")

    input_path = os.path.join(OUTPUT_DIR, INPUT_FILE)
    if not os.path.exists(input_path):
        print(f"[错误] 找不到输入文件: {input_path}")
        return

    # ---- 步骤 1：加载原图 ----
    img_rgb = step01_load_original(input_path)

    # ---- 步骤 2：灰度化 ----
    gray = step02_grayscale(img_rgb)

    # ---- 步骤 3：中值滤波 ----
    filtered = step03_median_filter(gray)

    # ---- 步骤 4：高斯模糊 ----
    blurred = step04_gaussian_blur(filtered)

    # ---- 步骤 5：自适应阈值 ----
    binary = step05_adaptive_threshold(blurred)

    # ---- 步骤 6：Canny 边缘检测 ----
    edges = step06_canny_edges(blurred)

    # ---- 步骤 7：官方 AprilTag 检测 ----
    detected_tags, annotated = step07_april_tag_detect(gray, img_rgb)

    # ---- 步骤 8：角点详细标注 ----
    all_tag_info = step08_corner_detail(img_rgb, detected_tags)

    # ---- 步骤 9：透视矫正提取标签 ----
    step09_extract_tag(gray, all_tag_info)

    # ---- 步骤 10：最终结果 ----
    step10_final_result(img_rgb, all_tag_info, detected_tags)

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    print("|  处理完成！")
    print("=" * 60)
    print("\n输出文件列表:")
    step_labels = [
        "原图", "灰度图", "中值滤波", "高斯模糊",
        "自适应阈值", "Canny边缘检测", "AprilTag检测",
        "角点详细标注", "透视矫正标签", "最终结果",
    ]
    for i, fname in enumerate(STEP_FILES):
        full_path = os.path.join(OUTPUT_DIR, fname)
        if os.path.exists(full_path):
            size_kb = os.path.getsize(full_path) / 1024
            print(f"  [{step_labels[i]}] {fname} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
