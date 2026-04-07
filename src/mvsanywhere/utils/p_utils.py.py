import torch
import numpy as np
from PIL import Image
import cv2
from dis import dis
from scipy.ndimage.measurements import label
from skimage.measure import block_reduce

# Full kernels
FULL_KERNEL_3 = np.ones((3, 3), np.uint8)
FULL_KERNEL_5 = np.ones((5, 5), np.uint8)
FULL_KERNEL_7 = np.ones((7, 7), np.uint8)
FULL_KERNEL_9 = np.ones((9, 9), np.uint8)
FULL_KERNEL_13 = np.ones((13, 13), np.uint8)
FULL_KERNEL_25 = np.ones((25, 25), np.uint8)
FULL_KERNEL_31 = np.ones((31, 31), np.uint8)

# 3x3 cross kernel
CROSS_KERNEL_3 = np.asarray(
    [
        [0, 1, 0],
        [1, 1, 1],
        [0, 1, 0],
    ], dtype=np.uint8)

# 5x5 cross kernel
CROSS_KERNEL_5 = np.asarray(
    [
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
        [1, 1, 1, 1, 1],
        [0, 0, 1, 0, 0],
        [0, 0, 1, 0, 0],
    ], dtype=np.uint8)

# 5x5 diamond kernel
DIAMOND_KERNEL_5 = np.array(
    [
        [0, 0, 1, 0, 0],
        [0, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 0],
        [0, 0, 1, 0, 0],
    ], dtype=np.uint8)

# 7x7 cross kernel
CROSS_KERNEL_7 = np.asarray(
    [
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ], dtype=np.uint8)

# 7x7 diamond kernel
DIAMOND_KERNEL_7 = np.asarray(
    [
        [0, 0, 0, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 0, 0, 0],
    ], dtype=np.uint8)

DIAMOND_KERNEL_9 = np.asarray(
    [
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 0, 0, 0, 0],
    ], dtype=np.uint8)

DIAMOND_KERNEL_13 = np.asarray(
    [
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
        [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        [0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    ], dtype=np.uint8)

def fill_in_fast(depth_map, max_depth=100.0, custom_kernel=DIAMOND_KERNEL_5,
                 extrapolate=False, blur_type='bilateral'):
    """Fast, in-place depth completion.

    Args:
        depth_map: projected depths
        max_depth: max depth value for inversion
        custom_kernel: kernel to apply initial dilation
        extrapolate: whether to extrapolate by extending depths to top of
            the frame, and applying a 31x31 full kernel dilation
        blur_type:
            'bilateral' - preserves local structure (recommended)
            'gaussian' - provides lower RMSE

    Returns:
        depth_map: dense depth map
    """
    # depth_map = np.squeeze(depth_map, axis=-1)

    thres=0.0001
    depth_map_original = np.copy(depth_map)

    # Invert
    valid_pixels = (depth_map > thres)
    depth_map[valid_pixels] = max_depth - depth_map[valid_pixels]

    # Dilate
    depth_map = cv2.dilate(depth_map, custom_kernel)

    # Hole closing
    depth_map = cv2.morphologyEx(depth_map, cv2.MORPH_CLOSE, FULL_KERNEL_5)

    # Fill empty spaces with dilated values
    empty_pixels = (depth_map < thres)
    dilated = cv2.dilate(depth_map, FULL_KERNEL_7)
    depth_map[empty_pixels] = dilated[empty_pixels]

    # Extend highest pixel to top of image
    if extrapolate:
        top_row_pixels = np.argmax(depth_map > thres, axis=0)
        top_pixel_values = depth_map[top_row_pixels, range(depth_map.shape[1])]

        for pixel_col_idx in range(depth_map.shape[1]):
            depth_map[0:top_row_pixels[pixel_col_idx], pixel_col_idx] = \
                top_pixel_values[pixel_col_idx]

    # Large Fill
    empty_pixels = depth_map < thres
    dilated = cv2.dilate(depth_map, FULL_KERNEL_31)
    depth_map[empty_pixels] = dilated[empty_pixels]

    # Median blur
    depth_map = depth_map.astype('float32')  # Cast a float64 image to float32
    depth_map = cv2.medianBlur(depth_map, 5)
    depth_map = depth_map.astype('float64')  # Cast a float32 image to float64
    #
    # Bilateral or Gaussian blur
    if blur_type == 'bilateral':
        # Bilateral blur
        depth_map = depth_map.astype('float32')
        depth_map = cv2.bilateralFilter(depth_map, 5, 1.5, 2.0)
        depth_map = depth_map.astype('float64')
    elif blur_type == 'gaussian':
        # Gaussian blur
        valid_pixels = (depth_map > thres)
        blurred = cv2.GaussianBlur(depth_map, (5, 5), 0)
        depth_map[valid_pixels] = blurred[valid_pixels]

    # Invert
    valid_pixels = (depth_map > thres)
    depth_map[valid_pixels] = max_depth - depth_map[valid_pixels]

    # fill zero value
    mask = (depth_map <= thres)
    if np.sum(mask) != 0:
        labeled_array, num_features = label(mask)
        for i in range(num_features):
            index = i + 1
            m = (labeled_array == index)
            m_dilate1 = cv2.dilate(1.0*m, FULL_KERNEL_7)
            m_dilate2 = cv2.dilate(1.0*m, FULL_KERNEL_13)
            m_diff = m_dilate2 - m_dilate1
            if np.sum(m_diff>0) > 0:
                v = np.mean(depth_map[m_diff>0])
            else:
                v = np.mean(depth_map)
                
            depth_map = np.ma.array(depth_map, mask=m_dilate1, fill_value=v)
            depth_map = depth_map.filled()
            depth_map = np.array(depth_map)
    else:
        depth_map = depth_map

    # if originally has value, keep it
    depth_map[depth_map_original > thres] = depth_map_original[depth_map_original > thres]

    return depth_map


def add_noise(dep, input_noise):
    # add noise
    # the noise can be "0.1" (fixed probablity) or "0.0~0.1" (uniform in the range)
    if input_noise != "0.0":
        if '~' in input_noise:
            noise_prob_low, noise_prob_high = input_noise.split('~')
            noise_prob_low, noise_prob_high = float(noise_prob_low), float(noise_prob_high)
        else:
            noise_prob_low, noise_prob_high = float(input_noise), float(input_noise)

        noise_prob = np.random.uniform(noise_prob_low, noise_prob_high)
        noise_mask = torch.tensor(np.random.binomial(n=1, p=noise_prob, size=dep.shape))
        depth_min, depth_max = np.percentile(dep, 10), np.percentile(dep, 90)
        noise_values = torch.tensor(np.random.uniform(depth_min, depth_max, size=dep.shape)).float()

        dep[noise_mask == 1] = noise_values[noise_mask == 1]

    return dep


def get_sparse_depth(depth, pattern="velodyne", random_baseline=True):
    height, width = depth.shape

    if pattern == "velodyne":
        if random_baseline:
            baseline_horizontal = np.random.choice([1.0, -1.0]) * np.random.uniform(0.03, 0.06)
            baseline_vertical = np.random.uniform(-0.02, 0.02)
        else:
            baseline_horizontal = 0.0
            baseline_vertical = 0.0

        target_view_expand_factor = 1.5
        height_expanded = int(target_view_expand_factor * height)
        width_expanded = int(target_view_expand_factor * width)

        w_c = np.random.uniform(-0.5*width, 1.5*width)
        h_c = np.random.uniform(0.5*height, 0.7*height)

        focal = np.random.uniform(1.2*height, 2.0*height)
        Km = np.array([[focal, 0, w_c], [0, focal, h_c], [0, 0, 1]], dtype=np.float64)
        Km_target = np.copy(Km)
        Km_target[0, 2] += (target_view_expand_factor - 1.0) / 2.0 * width
        Km_target[1, 2] += (target_view_expand_factor - 1.0) / 2.0 * height

        v, u = np.nonzero(depth)
        z = depth[v, u]
        uv1 = np.vstack([u, v, np.ones_like(u)])

        points3D_source = np.linalg.inv(Km) @ (uv1 * z) # 3 x N
        points3D_target = np.copy(points3D_source)
        points3D_target[0] -= baseline_horizontal # move in the x direction
        points3D_target[1] -= baseline_vertical # move in the y direction

        points2D_target = Km_target @ points3D_target
        depth_target = points2D_target[2]
        points2D_target = points2D_target[0:2] / (points2D_target[2:3] + 1e-8)  # 2 x N

        # 2 x N_valid
        points2D_target = np.round(points2D_target).astype(int)
        points2D_target[0] = np.clip(points2D_target[0], 0, width_expanded - 1)
        points2D_target[1] = np.clip(points2D_target[1], 0, height_expanded - 1)

        dep_map_target = np.full((height_expanded, width_expanded), np.inf)
        np.minimum.at(dep_map_target, (points2D_target[1], points2D_target[0]), depth_target)
        dep_map_target = np.where(dep_map_target == np.inf, 0.0, dep_map_target)

        pitch_max = np.random.uniform(0.25, 0.30)
        pitch_min = np.random.uniform(-0.15, -0.20)
        num_lines = np.random.randint(8, 32)
        num_horizontal_points = np.random.randint(500, 1024)

        tgt_pitch = np.linspace(pitch_min, pitch_max, num_lines)
        tgt_yaw = np.linspace(-np.pi/2.1, np.pi/2.1, num_horizontal_points)

        pitch_grid, yaw_grid = np.meshgrid(tgt_pitch, tgt_yaw, indexing='xy')
        cos_pitch = np.cos(pitch_grid)
        x = cos_pitch * np.sin(yaw_grid)
        y = np.sin(pitch_grid)
        z = cos_pitch * np.cos(yaw_grid)

        points_3D_dir = np.stack([x, y, z], axis=0).reshape(3, -1) # 3 x (num_horizontal_points * num_lines)
        proj_lidar = Km @ points_3D_dir
        depth_lidar = proj_lidar[2]
        points2D_lidar = proj_lidar[:2] / (depth_lidar + 1e-8)
        points2D_lidar = np.round(points2D_lidar).astype(int)

        valid_lidar = (
            (points2D_lidar[0] >= 0) & (points2D_lidar[0] < width_expanded) &
            (points2D_lidar[1] >= 0) & (points2D_lidar[1] < height_expanded)
        )
        points2D_lidar_valid = points2D_lidar[:, valid_lidar]

        # if points2D_lidar_valid.shape[1] == 0:
        #     return get_sparse_depth(depth, "1000")

        mask = np.zeros([height_expanded, width_expanded])
        mask[points2D_lidar_valid[1], points2D_lidar_valid[0]] = 1.0

        dep_map_target_sampled = dep_map_target * mask

        # project it back to source
        v_samp, u_samp = np.nonzero(dep_map_target_sampled)
        # if len(v) == 0:
        #     return self.get_sparse_depth(dep, "1000", match_density=match_density, rgb_np=rgb_np, input_noise=input_noise)
        # if len(u_samp) == 0:
        #     return get_sparse_depth(depth, "1000")
        
        z_samp = dep_map_target_sampled[v_samp, u_samp]
        uv1_samp = np.vstack([u_samp, v_samp, np.ones_like(u_samp, dtype=np.float32)])
        points3D_target_samp = np.linalg.inv(Km_target) @ (uv1_samp * z_samp)  # 3 x N
        points3D_source_samp = points3D_target_samp.copy()
        points3D_source_samp[0] += baseline_horizontal  # move in the x direction
        points3D_source_samp[1] += baseline_vertical  # move in the y direction

        proj_source = Km @ points3D_source_samp
        depth_source = proj_source[2]
        points2D_source = proj_source[:2] / (depth_source + 1e-8)  # 2 x N
        points2D_source = np.round(points2D_source).astype(int)
        points2D_source[0] = np.clip(points2D_source[0], 0, width - 1)
        points2D_source[1] = np.clip(points2D_source[1], 0, height - 1)

        # take the min of all values
        dep_map_source = np.full((height, width), np.inf)
        np.minimum.at(dep_map_source, (points2D_source[1], points2D_source[0]), depth_source)
        dep_map_source = np.where(dep_map_source == np.inf, 0.0, dep_map_source)

        return dep_map_source

def sparse_mean_block(block):
    valid = block[block > 0]  # or ~np.isnan(block)
    return np.mean(valid) if valid.size > 0 else 0.0

def downsample_sparse_depth_fast(depth, factor=2):
    # Crop to divisible size
    H, W = depth.shape
    depth = depth[:H//factor*factor, :W//factor*factor]
    
    # Use block_reduce with custom function
    downsampled = block_reduce(depth, (factor, factor), func=sparse_mean_block)
    return downsampled

def dilate_valid_pixels(depth, kernel_size=3):
    """只对有效深度做膨胀，不污染无效区域"""
    mask = depth > 0 
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    # 膨胀有效值
    dilated = cv2.dilate(depth, kernel, iterations=1)
    # 但只保留原来 mask 膨胀后的区域
    new_mask = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1).astype(bool)
    result = np.zeros_like(depth)
    result[new_mask] = dilated[new_mask]
    return dilated


if __name__=="__main__":
    # depth_sp = "/mnt_open/public_dataset2/Virtual_KITTI_2/Scene01/15-deg-left/frames/prompt_32/Camera_0/prompt_00000.png"
    # depth_sp = Image.open(depth_sp)  # [H, W, rgb]
    # depth_sp = np.asarray(depth_sp).astype(np.float32)
    # depth_sp = depth_sp / 100.0

    depth = "/mnt_open/public_dataset2/Virtual_KITTI_2/Scene01/15-deg-left/frames/depth/Camera_0/depth_00000.png"
    depth = Image.open(depth)  # [H, W, rgb]
    depth = np.asarray(depth).astype(np.float32)
    depth = depth / 100.0

    sparsedepth = get_sparse_depth(depth, pattern="1000")

    # rgb = "/mnt_open/public_dataset2/Virtual_KITTI_2/Scene01/15-deg-left/frames/rgb/Camera_0/rgb_00000.jpg"
    # rgb = np.array(Image.open(rgb).convert("RGB"))

    classgt = "/mnt_open/public_dataset2/Virtual_KITTI_2/Scene01/15-deg-left/frames/classSegmentation/Camera_0/classgt_00000.png"
    classgt = cv2.imread(classgt)
    skymask = np.all(classgt == [255, 200, 90], axis=-1)
    
    depth_vis = cv2.normalize(sparsedepth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    cv2.imwrite("depthsparse.png", depth_vis)

    densedepth = fill_in_fast(sparsedepth, max_depth=100)
    # densedepth = np.where(skymask, 0, densedepth)

    depth_vis = cv2.normalize(densedepth, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
    cv2.imwrite("depthdense.png", depth_vis)

    # confidence = generate_confidence(depth_sp, max_dist=15.)
    # conf_vis = cv2.normalize(confidence, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    # conf_vis = cv2.applyColorMap(conf_vis, cv2.COLORMAP_JET)

    # cv2.imwrite("conf2.png", conf_vis)