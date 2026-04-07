# from collections import defaultdict

# def parse_frame_number(filename_part):
#     """从类似 '000001_lcam_front' 中提取数字部分"""
#     return int(filename_part.split('_')[0])

# def check_file(file_path):
#     scenes = defaultdict(list)
#     seen_pairs = set()
#     duplicate_lines = []

#     with open(file_path, 'r') as f:
#         for line_num, line in enumerate(f, start=1):
#             parts = line.strip().split()
#             if len(parts) < 2:
#                 print(f"Warning: Line {line_num} is malformed: {line}")
#                 continue

#             scene = parts[0]
#             cur_frame_str = parts[1]

#             # 检查重复（前两列）
#             pair = (scene, cur_frame_str)
#             if pair in seen_pairs:
#                 duplicate_lines.append((line_num, line.strip()))
#             else:
#                 seen_pairs.add(pair)
#                 scenes[scene].append((parse_frame_number(cur_frame_str), line_num))

#     # 检查重复行
#     if duplicate_lines:
#         print("⚠️ 发现重复行（前两列相同）:")
#         for ln, content in duplicate_lines:
#             print(f"  Line {ln}: {content}")
#     else:
#         print("✅ 无重复行（前两列唯一）")

#     # 检查每个 scene 的 cur_frame 是否连续
#     all_continuous = True
#     for scene, frame_info in scenes.items():
#         # 按帧号排序（虽然通常已有序，但保险起见）
#         frame_info.sort(key=lambda x: x[0])
#         frames = [f for f, _ in frame_info]
#         line_nums = [ln for _, ln in frame_info]

#         # 检查是否连续（严格递增且差为1）
#         is_continuous = all(frames[i] + 1 == frames[i+1] for i in range(len(frames)-1))
#         if not is_continuous:
#             all_continuous = False
#             print(f"❌ Scene '{scene}' 的 cur_frame 不连续！")
#             print(f"   Frames: {frames}")
#             print(f"   Lines:  {line_nums}")

#     if all_continuous:
#         print("✅ 所有 scene 的 cur_frame 都是连续的")

# if __name__ == "__main__":
#     file_path = "/mnt/sunqihao/workspace/MVSAnywhere/debug/train_eight_view_deepvmvs.txt"  # 替换为你的文件路径
#     check_file(file_path)


import os
import argparse
from collections import defaultdict

# --- 配置数据类型和文件命名规则 ---
IMAGE_DIR = "image_lcam_front"
DEPTH_DIR = "depth_lcam_front"
SEG_DIR = "seg_lcam_front"

IMAGE_SUFFIX = ".png"
DEPTH_SUFFIX = "_depth.png"
SEG_SUFFIX = "_seg.png"
# ------------------------------------

def check_alignment(base_path: str):
    """
    遍历 TartanGround 数据集并检查图像、深度和分割文件的对齐情况。

    Args:
        base_path (str): 数据集的根目录 (例如 /mnt_open/public_dataset2/TartanGround)。
    """
    if not os.path.isdir(base_path):
        print(f"错误: 提供的路径 '{base_path}' 不是一个有效的目录。")
        return

    print(f"开始检查数据集，根目录: {base_path}\n")

    sequence_count = 0
    mismatched_sequences = defaultdict(list)
    
    # 遍历 场景 -> 难度/序列组 -> 序列
    for scene_name in sorted(os.listdir(base_path)):
        scene_path = os.path.join(base_path, scene_name)
        if not os.path.isdir(scene_path):
            continue

        for group_name in sorted(os.listdir(scene_path)):
            group_path = os.path.join(scene_path, group_name)
            if not os.path.isdir(group_path):
                continue

            for seq_name in sorted(os.listdir(group_path)):
                seq_path = os.path.join(group_path, seq_name)
                if not os.path.isdir(seq_path):
                    continue

                sequence_count += 1
                relative_seq_path = os.path.relpath(seq_path, base_path)
                print(f"\r正在检查 ({sequence_count}): {relative_seq_path:<100}", end="")

                # 定义三个核心数据目录的路径
                image_path = os.path.join(seq_path, IMAGE_DIR)
                depth_path = os.path.join(seq_path, DEPTH_DIR)
                seg_path = os.path.join(seq_path, SEG_DIR)

                # 1. 检查数据目录是否存在
                if not os.path.isdir(image_path):
                    mismatched_sequences[relative_seq_path].append(f"错误: 缺少 '{IMAGE_DIR}' 目录。")
                    continue # 无法继续检查，跳到下一个序列
                if not os.path.isdir(depth_path):
                    mismatched_sequences[relative_seq_path].append(f"错误: 缺少 '{DEPTH_DIR}' 目录。")
                if not os.path.isdir(seg_path):
                    mismatched_sequences[relative_seq_path].append(f"错误: 缺少 '{SEG_DIR}' 目录。")
                
                # 如果缺少深度或分割目录，记录错误后继续，因为可能只是部分数据不完整
                if not os.path.isdir(depth_path) or not os.path.isdir(seg_path):
                    continue

                # 2. 获取所有文件的基础名 (不含后缀)
                try:
                    # 使用集合以提高比较效率
                    image_basenames = {f.replace(IMAGE_SUFFIX, '') for f in os.listdir(image_path) if f.endswith(IMAGE_SUFFIX)}
                    depth_basenames = {f.replace(DEPTH_SUFFIX, '') for f in os.listdir(depth_path) if f.endswith(DEPTH_SUFFIX)}
                    seg_basenames = {f.replace(SEG_SUFFIX, '') for f in os.listdir(seg_path) if f.endswith(SEG_SUFFIX)}
                except OSError as e:
                    mismatched_sequences[relative_seq_path].append(f"错误: 读取目录时发生IO错误: {e}")
                    continue
                
                # 3. 比较集合以找出不匹配项
                
                # 检查缺失的深度图和分割图
                missing_depths = image_basenames - depth_basenames
                missing_segs = image_basenames - seg_basenames
                
                # 检查孤儿文件 (有深度/分割但没有对应的图像)
                orphan_depths = depth_basenames - image_basenames
                orphan_segs = seg_basenames - image_basenames

                for bn in sorted(list(missing_depths)):
                    mismatched_sequences[relative_seq_path].append(f"缺失深度图: {bn}{DEPTH_SUFFIX}")
                for bn in sorted(list(missing_segs)):
                    mismatched_sequences[relative_seq_path].append(f"缺失分割图: {bn}{SEG_SUFFIX}")
                for bn in sorted(list(orphan_depths)):
                    mismatched_sequences[relative_seq_path].append(f"孤儿深度图 (无对应图像): {bn}{DEPTH_SUFFIX}")
                for bn in sorted(list(orphan_segs)):
                    mismatched_sequences[relative_seq_path].append(f"孤儿分割图 (无对应图像): {bn}{SEG_SUFFIX}")
    
    # 清除最后一行进度显示
    print("\r" + " " * 120 + "\r", end="")

    # 4. 打印最终报告
    print("检查完成！\n")
    print("-" * 50)
    print("报告摘要")
    print("-" * 50)
    print(f"总共检查序列数: {sequence_count}")
    
    if not mismatched_sequences:
        print("恭喜！所有序列文件均对齐，未发现问题。")
    else:
        error_seq_count = len(mismatched_sequences)
        print(f"发现 {error_seq_count} 个序列存在问题。")
        print("\n详细信息如下:")
        for seq_path, errors in mismatched_sequences.items():
            print(f"\n[序列]: {seq_path}")
            for error in errors:
                print(f"  - {error}")
    print("-" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="检查 TartanGround 数据集的文件对齐情况。",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "base_path",
        type=str,
        help="TartanGround 数据集的根目录路径。\n例如: /path/to/TartanGround"
    )
    
    args = parser.parse_args()
    check_alignment(args.base_path)
