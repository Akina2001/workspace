import random

# 配置参数
input_filename = '/mnt/sunqihao/workspace/MVSAnywhere/data_splits/tartanground/train_eight_view_deepvmvs_raw.txt'

output_filename = 'shuffled_data.txt' # 你想保存的新文件名
# ------------

try:
    # 1. 打开并读取所有行到列表中
    print(f"正在从 '{input_filename}' 读取文件...")
    with open(input_filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    print(f"共读取 {len(lines)} 行。")

    # 2. 使用 random.shuffle() 原地打乱列表
    print("正在打乱行的顺序...")
    random.shuffle(lines)

    # 3. 将打乱后的列表写入新文件
    print(f"正在将打乱后的内容写入 '{output_filename}'...")
    with open(output_filename, 'w', encoding='utf-8') as f:
        f.writelines(lines)

    print("\n处理完成！")
    print(f"原始文件: {input_filename}")
    print(f"已打乱并保存至: {output_filename}")

except FileNotFoundError:
    print(f"错误：找不到文件 '{input_filename}'。请确保文件名正确且文件存在于同一目录下。")
except Exception as e:
    print(f"发生了一个未知错误: {e}")

