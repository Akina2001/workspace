import os, random

input_file = "/mnt/sunqihao/workspace/MVSAnywhere/data_splits/vkitti/train_eight_view_deepvmvs_raw.txt"
train_file = "train_eight_view_deepvmvs.txt"
val_file = "val_eight_view_deepvmvs.txt"

random.seed(42)

camera_0_lines = []
camera_1_lines = []

with open(input_file, 'r') as f:
    for line in f:
        parts = line.strip().split()
        scene = parts[0]
        scans = parts[1:]

        camera_0 = f"{scene}/Camera_0 " + " ".join(scans)
        camera_1 = f"{scene}/Camera_1 " + " ".join(scans)

        camera_0_lines.append(camera_0)
        camera_1_lines.append(camera_1)

random.shuffle(camera_1_lines)

n = len(camera_1_lines)

mid = n * 2 // 5
val_lines = camera_1_lines[:mid]
train_lines = camera_1_lines[mid:] + camera_0_lines
random.shuffle(train_lines)

with open(train_file, 'w') as f:
    for line in train_lines:
        f.write(line + "\n")

with open(val_file, 'w') as f:
    for line in val_lines:
        f.write(line + "\n")

print(f"✅ 处理完成！")
print(f"  - train.txt 总行数: {len(train_lines)}")
print(f"  - val.txt 总行数: {len(val_lines)}")

# import os

# input_file = "/mnt/sunqihao/workspace/MVSAnywhere/data_splits/vkitti/vkitti_train_raw.txt"
# scan_file = "vkitti_train.txt"


# camera_0_lines = []
# camera_1_lines = []
# with open(input_file, 'r') as f:
#     for line in f:
#         parts = line.strip().split()
#         scene = parts[0]

#         camera_0 = f"{scene}/Camera_0"
#         camera_1 = f"{scene}/Camera_1"

#         camera_0_lines.append(camera_0)
#         camera_1_lines.append(camera_1)

# with open(scan_file, 'w') as f:
#     for line in camera_0_lines:
#         f.write(line + "\n")
#     for line in camera_1_lines:
#         f.write(line + "\n")
        