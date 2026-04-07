import random

# 输入和输出文件路径
input_file = '/mnt/sunqihao/MVSAnywhere/data_splits/kitti/val_eight_view_deepvmvs.txt'      # 替换为你的输入文件路径
output_file = 'val_eight_view_deepvmvs.txt'    # 替换为你的输出文件路径

# 读取所有行
with open(input_file, 'r') as f:
    lines = f.readlines()

# 去除空行（可选）
lines = [line.strip() for line in lines if line.strip()]

# 随机抽取约 1/4 的行
random.seed(42)
num_to_select = len(lines) // 4
selected_lines = random.sample(lines, num_to_select)

# 写入新文件
with open(output_file, 'w') as f:
    for line in selected_lines:
        f.write(line + '\n')

print(f"已从 {len(lines)} 行中随机选取 {len(selected_lines)} 行并保存到 {output_file}")
