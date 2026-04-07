import pickle
from attr import s
import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from tqdm import tqdm
from trimesh import Scene

def vis_grey_image(grey_image, ignore_negative = True, v_min=None, v_max=None):
    if v_min is None or v_max is None:
        v_min = np.min(grey_image)
        v_max = np.max(grey_image)
        print("use min max: ", v_min, v_max)

    colormap = plt.get_cmap('jet_r')
    norm = Normalize(vmin=v_min, vmax=v_max)
    rgb_image = colormap(norm(grey_image))
    rgb_image = (rgb_image[:, :, :3] * 255).astype(np.uint8)
    if ignore_negative:
        rgb_image[grey_image < 0] = np.array([0,0,0])
    return rgb_image

def depth_image_compare(cur_depth, ref_depth):
    rela_diff_image = np.ones_like(cur_depth) * -1
    inlier_judge = []
    for u in range(cur_depth.shape[0]):
        for v in range(cur_depth.shape[1]):
            if cur_depth[u, v] <= 0 or ref_depth[u, v] <= 0 or ref_depth[u, v] > 100:
                continue
            rela_diff_image[u, v] = abs(cur_depth[u, v] - ref_depth[u, v]) / ref_depth[u, v]
            if rela_diff_image[u, v] > 1:
                rela_diff_image[u, v] = -1
            else:
                inlier_judge.append(max(cur_depth[u, v] / ref_depth[u, v], ref_depth[u, v] / cur_depth[u, v]) < 1.03)

    return rela_diff_image, inlier_judge

def create_metrics_image(h, w, abs_rel, abs_rel_noprompt, abs_rel_prompt):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    text1 = f"abs_rel: {abs_rel:.4f}"
    text2 = f"abs_rel_prompt: {abs_rel_prompt:.4f}"
    text3 = f"abs_rel_noprompt: {abs_rel_noprompt:.4f}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    color = (255, 255, 255)  # 白色文字

    text_size1 = cv2.getTextSize(text1, font, font_scale, thickness)[0]
    text_size2 = cv2.getTextSize(text2, font, font_scale, thickness)[0]
    text_size3 = cv2.getTextSize(text3, font, font_scale, thickness)[0]

    center_x = w // 2
    y1 = int(h * 0.4)
    y2 = int(h * 0.6)
    y3 = int(h * 0.8)

    cv2.putText(img, text1,
                org=(int(center_x - text_size1[0] / 2), y1),
                fontFace=font, fontScale=font_scale, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.putText(img, text2,
                org=(int(center_x - text_size2[0] / 2), y2),
                fontFace=font, fontScale=font_scale, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    cv2.putText(img, text3,
                org=(int(center_x - text_size3[0] / 2), y3),
                fontFace=font, fontScale=font_scale, color=color, thickness=thickness, lineType=cv2.LINE_AA)
    return img 


max_val = 100.0
min_val = 0.0001

font = cv2.FONT_HERSHEY_SIMPLEX
position = (50,150)
font_scale = 2
color = (0, 0, 255)
thickness = 2

val_mini_path = "./data_splits/kitti/val_eight_view_deepvmvs.txt"
test_path = "/mnt/lidar_data/datapublic/kitti_pre_ori/mvsanywhere_testing/kitti/dense_offline"
base_path = "/mnt/lidar_data/datapublic/kitti"
vis_path = os.path.join(test_path, "vis")
os.makedirs(vis_path ,exist_ok=True)

def process_line(line):
    parts = line.strip().split()
    scene = parts[0]
    src = parts[1]
    refs = parts[2:]

    image_path = os.path.join(base_path, "raw_data", scene.split('val/')[1].split('_drive')[0], scene.split('val/')[1], "data")
    gt_path = os.path.join(base_path, scene.split('/image')[0], "proj_depth/groundtruth", scene.split('/')[-1])
    

    # prompt_path = os.path.join(base_path, scene, "frames", "prompt", "Camera_0")

    pred_path = os.path.join(test_path, "depths", scene)

    try:
        with open(os.path.join(pred_path, src + ".pickle"), 'rb') as f:
            data = pickle.load(f)
        depth_pred_tensor = data['depth_pred_s0_b1hw'].squeeze(0).squeeze(0)
        depth_pred = depth_pred_tensor.cpu().numpy()

        src_img = cv2.imread(os.path.join(image_path, f"rgb_{int(src):05d}.jpg"))
        depth_gt = cv2.imread(os.path.join(gt_path, f"depth_{int(src):05d}.png"), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        depth_gt = depth_gt / 100.
        if src_img is None or depth_gt is None:
            print(f"[WARN] Missing image or depth for {scene}/{src}")
            return None
        h, w = depth_pred.shape
        depth_gt = cv2.resize(depth_gt, (w, h), interpolation=cv2.INTER_AREA)
        src_img = cv2.resize(src_img, (w, h), interpolation=cv2.INTER_AREA)

        mask = (depth_gt >= min_val) & (depth_gt < max_val)
        depth_gt = np.where(mask, depth_gt, 0).copy()
        depth_pred = np.where(mask, depth_pred, 0).copy()

        abs_rel = np.mean(np.abs((depth_gt[mask] - depth_pred[mask]) / depth_gt[mask]))

        prompt_depth = cv2.imread(os.path.join(prompt_path, f"depth_{int(src):05d}.png"), cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        prompt_depth = prompt_depth / 100.
        if prompt_depth is not None:
            prompt_depth = cv2.resize(prompt_depth, (w, h), interpolation=cv2.INTER_AREA)
        else:
            prompt_depth = np.zeros((h, w), dtype=np.float32)

        prompt_mask = (prompt_depth >= min_val) & (prompt_depth < max_val)

        prompt_valid = mask & prompt_mask

        noprompt_valid = mask & ~prompt_mask

        if np.any(prompt_valid):
            abs_rel_prompt = np.mean(np.abs((depth_gt[prompt_valid] - depth_pred[prompt_valid]) / depth_gt[prompt_valid]))
        else:
            abs_rel_prompt = 0.0  # 或者根据需求设置为 NaN

        if np.any(noprompt_valid):
            abs_rel_noprompt = np.mean(np.abs((depth_gt[noprompt_valid] - depth_pred[noprompt_valid]) / depth_gt[noprompt_valid]))
        else:
            abs_rel_noprompt = 0.0

        print(f"Abs Rel: {abs_rel:.4f}")
        print(f"Abs Rel (Prompt): {abs_rel_prompt:.4f}")
        print(f"Abs Rel (No Prompt): {abs_rel_noprompt:.4f}")

        rela_diff_image, inlier_judge = depth_image_compare(depth_pred, depth_gt)
        vis_rela_diff_img = vis_grey_image(rela_diff_image, True, 0, 1.0)

        ref_images = []
        cv2.putText(src_img, src, position, font, font_scale, color, thickness, cv2.LINE_AA)
        for ref in refs:
            img = cv2.imread(os.path.join(image_path, f"rgb_{int(ref):05d}.jpg"))
            if img is not None:
                img = cv2.resize(img, (int(w/2), int(h/2)))
                cv2.putText(img, ref, position, font, font_scale, color, thickness, cv2.LINE_AA)
            else:
                img = np.zeros((int(h/2), int(w/2), 3), dtype=np.uint8)
            ref_images.append(img)

        while len(ref_images) < 8:
            ref_images.append(create_metrics_image(int(h/2), int(w/2), abs_rel, abs_rel_noprompt, abs_rel_prompt))

        row1 = np.hstack(ref_images[:4])
        row2 = np.hstack(ref_images[4:8])
        rgb_block = np.hstack([src_img, np.vstack([row1, row2])])

        concat_image = np.hstack([depth_gt, depth_pred])
        concat_image_viz = vis_grey_image(concat_image, True, 0, 100)
        concat_image_viz = np.concatenate([concat_image_viz, vis_rela_diff_img], axis=1)
        final_image = np.vstack([concat_image_viz, rgb_block])

        scene_vis_path = os.path.join(vis_path, scene)
        os.makedirs(scene_vis_path, exist_ok=True)
        cv2.imwrite(os.path.join(scene_vis_path, src + '.jpg'), final_image)

        return f"Saved: {scene}/{src}"

    except Exception as e:
        print(f"[ERROR] Failed on {scene}/{src}: {e}")
        return None

with open(val_mini_path, 'r') as f:
    lines = f.readlines()

with ThreadPoolExecutor(max_workers=1) as executor:
    futures = [executor.submit(process_line, line) for line in lines]

    for future in tqdm(as_completed(futures), total=len(futures)):
        result = future.result()
