import torch
import numpy as np
import torch.nn.functional as F

def get_sparse_depth_torch(depth: torch.Tensor, pattern="Velodyne", random_baseline=True):
    """
    Simulate sparse LiDAR depth map in Velodyne style using PyTorch.
    
    Args:
        depth: (H, W) tensor, dense depth map
        pattern: support "velodyne" and "LiDAR 32"
        random_baseline: whether to apply random baseline shift
        device: 'cpu' or 'cuda'

    Returns:
        dep_map_source: (H, W) sparse depth map (torch.Tensor)
    """
    device = depth.device
    H, W = depth.shape

    if pattern=="Velodyne":
        # === Random baseline ===
        if random_baseline:
            baseline_h = (torch.rand(1, device=device) * 2 - 1) * (0.03 + torch.rand(1, device=device) * 0.03)
            baseline_v = -0.02 + torch.rand(1, device=device) * 0.04
        else:
            baseline_h = torch.tensor(0.0, device=device)
            baseline_v = torch.tensor(0.0, device=device)

        # === Expanded target view ===
        expand_factor = 1.5
        H_exp = int(expand_factor * H)
        W_exp = int(expand_factor * W)

        w_c = (-0.5 * W) + torch.rand(1, device=device) * (2.0 * W)
        h_c = (0.5 * H) + torch.rand(1, device=device) * (0.2 * H)

        focal = 1.2 * H + torch.rand(1, device=device) * (0.8 * H)
        Km = torch.eye(3, device=device)
        Km[0, 0] = focal
        Km[1, 1] = focal
        Km[0, 2] = w_c
        Km[1, 2] = h_c

        Km_target = Km.clone()
        Km_target[0, 2] += (expand_factor - 1.0) / 2.0 * W
        Km_target[1, 2] += (expand_factor - 1.0) / 2.0 * H

        # === Project source points to 3D ===
        v, u = torch.nonzero(depth, as_tuple=True)
        if len(v) == 0:
            return torch.zeros_like(depth)

        z = depth[v, u]
        uv1 = torch.stack([u, v, torch.ones_like(u, dtype=torch.float32, device=device)], dim=0)  # (3, N)
        points3D_source = torch.linalg.inv(Km) @ (uv1 * z)  # (3, N)

        # === Apply baseline shift ===
        points3D_target = points3D_source.clone()
        points3D_target[0] -= baseline_h
        points3D_target[1] -= baseline_v

        # === Project to target view ===
        proj_target = Km_target @ points3D_target  # (3, N)
        depth_target = proj_target[2]
        points2D_target = proj_target[:2] / (proj_target[2:3] + 1e-8)  # (2, N)
        points2D_target = torch.round(points2D_target).long()
        points2D_target[0] = torch.clamp(points2D_target[0], 0, W_exp - 1)
        points2D_target[1] = torch.clamp(points2D_target[1], 0, H_exp - 1)

        # === Build depth map in expanded target ===
        dep_map_target = torch.full((H_exp, W_exp), float('inf'), device=device)
        # Use scatter_min equivalent via loop or advanced indexing
        # Since PyTorch lacks direct scatter_min for 2D, we use a workaround
        indices = points2D_target[1] * W_exp + points2D_target[0]
        dep_flat = dep_map_target.view(-1)
        depth_flat = depth_target

        # Scatter min: for each (y,x), keep min depth
        # We use torch.scatter_reduce (PyTorch >= 1.12)
        if hasattr(torch, 'scatter_reduce'):
            dep_flat.scatter_reduce_(0, indices, depth_flat, reduce="min", include_self=False)
        else:
            # Fallback: use loop (slow but correct)
            for i in range(indices.shape[0]):
                idx = indices[i].item()
                if depth_flat[i] < dep_flat[idx]:
                    dep_flat[idx] = depth_flat[i]
        dep_map_target = dep_flat.view(H_exp, W_exp)
        dep_map_target = torch.where(torch.isinf(dep_map_target), torch.tensor(0.0, device=device), dep_map_target)

        # === Simulate LiDAR scan pattern ===
        pitch_max = 0.25 + torch.rand(1, device=device) * 0.05
        pitch_min = -0.20 - torch.rand(1, device=device) * 0.05
        num_lines = torch.randint(8, 64, (), device=device).item()
        num_pts = torch.randint(500, 1025, (), device=device).item()

        tgt_pitch = torch.linspace(pitch_min.item(), pitch_max.item(), num_lines, device=device)
        tgt_yaw = torch.linspace(-np.pi/2.1, np.pi/2.1, num_pts, device=device)

        pitch_grid, yaw_grid = torch.meshgrid(tgt_pitch, tgt_yaw, indexing='xy')
        cos_pitch = torch.cos(pitch_grid)
        x = cos_pitch * torch.sin(yaw_grid)
        y = torch.sin(pitch_grid)
        z = cos_pitch * torch.cos(yaw_grid)

        points_3D_dir = torch.stack([x, y, z], dim=0).view(3, -1)  # (3, N_lidar)
        proj_lidar = Km @ points_3D_dir  # (3, N_lidar)
        depth_lidar = proj_lidar[2]
        points2D_lidar = proj_lidar[:2] / (depth_lidar + 1e-8)
        points2D_lidar = torch.round(points2D_lidar).long()

        valid = (
            (points2D_lidar[0] >= 0) & (points2D_lidar[0] < W_exp) &
            (points2D_lidar[1] >= 0) & (points2D_lidar[1] < H_exp)
        )
        points2D_lidar_valid = points2D_lidar[:, valid]

        if points2D_lidar_valid.shape[1] == 0:
            return torch.zeros_like(depth)

        mask = torch.zeros((H_exp, W_exp), device=device)
        mask[points2D_lidar_valid[1], points2D_lidar_valid[0]] = 1.0

        dep_map_target_sampled = dep_map_target * mask

        # === Project back to source view ===
        v_samp, u_samp = torch.nonzero(dep_map_target_sampled, as_tuple=True)
        if len(v_samp) == 0:
            return torch.zeros_like(depth)

        z_samp = dep_map_target_sampled[v_samp, u_samp]
        uv1_samp = torch.stack([u_samp, v_samp, torch.ones_like(u_samp, dtype=torch.float32, device=device)], dim=0)
        points3D_target_samp = torch.linalg.inv(Km_target) @ (uv1_samp * z_samp)
        points3D_source_samp = points3D_target_samp.clone()
        points3D_source_samp[0] += baseline_h
        points3D_source_samp[1] += baseline_v

        proj_source = Km @ points3D_source_samp
        depth_source = proj_source[2]
        points2D_source = proj_source[:2] / (depth_source + 1e-8)
        points2D_source = torch.round(points2D_source).long()
        points2D_source[0] = torch.clamp(points2D_source[0], 0, W - 1)
        points2D_source[1] = torch.clamp(points2D_source[1], 0, H - 1)

        # === Build final sparse depth map ===
        dep_map_source = torch.full((H, W), float('inf'), device=device)
        indices_src = points2D_source[1] * W + points2D_source[0]
        dep_flat_src = dep_map_source.view(-1)

        if hasattr(torch, 'scatter_reduce'):
            dep_flat_src.scatter_reduce_(0, indices_src, depth_source, reduce="min", include_self=False)
        else:
            for i in range(indices_src.shape[0]):
                idx = indices_src[i].item()
                if depth_source[i] < dep_flat_src[idx]:
                    dep_flat_src[idx] = depth_source[i]

        dep_map_source = dep_flat_src.view(H, W)
        dep_map_source = torch.where(torch.isinf(dep_map_source), torch.tensor(0.0, device=device), dep_map_source)

        return dep_map_source

    elif pattern=="LiDAR_16" or pattern=="LiDAR_32" or pattern=="LiDAR_8":
        num_lines = int(pattern.split('_')[1])
        num_horizontal_points = 200  # 可调整

        # Camera intrinsics: assume principal point at center, focal = H (adjustable)
        w_c = 0.5 * W
        h_c = 0.5 * H
        focal = H  # vertical FoV ~53 degrees; consider making this configurable

        Km = np.array([[focal, 0.0, w_c],
                    [0.0, focal, h_c],
                    [0.0, 0.0, 1.0]], dtype=np.float32)

        # LiDAR scanning FoV (in radians)
        pitch_min, pitch_max = -0.5, 0.5          # ~±28.6° vertical
        yaw_min, yaw_max = -np.pi / 2.1, np.pi / 2.1  # ~±85.7° horizontal

        # Generate pitch and yaw grids
        tgt_pitch = np.linspace(pitch_min, pitch_max, num_lines, dtype=np.float32)
        tgt_yaw = np.linspace(yaw_min, yaw_max, num_horizontal_points, dtype=np.float32)

        pitch_grid, yaw_grid = np.meshgrid(tgt_pitch, tgt_yaw, indexing='ij')  # (num_lines, num_horiz)

        # Compute unit direction vectors (more stable than sqrt)
        cos_pitch = np.cos(pitch_grid)
        x = cos_pitch * np.sin(yaw_grid)   # right
        y = np.sin(pitch_grid)             # down (assuming y-up in camera? adjust if needed)
        z = cos_pitch * np.cos(yaw_grid)   # forward

        # Stack and reshape to (3, N)
        points_3D = np.stack([x, y, z], axis=0).reshape(3, -1)  # (3, num_lines * num_horiz)

        # Project to image plane
        points_2D = Km @ points_3D  # (3, N)
        points_2D = points_2D[:2] / (points_2D[2:] + 1e-8)  # (2, N)
        points_2D = np.round(points_2D).astype(np.int64)

        # Filter valid pixel coordinates
        valid = (points_2D[0] >= 0) & (points_2D[0] < W) & \
                (points_2D[1] >= 0) & (points_2D[1] < H)
        u_valid = points_2D[0, valid]  # x coordinates (width)
        v_valid = points_2D[1, valid]  # y coordinates (height)

        # Create mask
        mask = torch.zeros_like(depth, dtype=torch.bool)
        mask[v_valid, u_valid] = True

        # Preserve only valid original depth values
        valid_depth = (depth > 0) & torch.isfinite(depth)
        sparse_depth = torch.where(mask & valid_depth, depth, torch.zeros_like(depth))

        return sparse_depth

def downsample_sparsedepth(dep, valid_sparse_mask, downsample_rate, depth_downsample_method="min"):
    if depth_downsample_method == "mean":
        # 使用掩码加权平均
        dep_weighted = dep * valid_sparse_mask
        dep_sum = F.avg_pool2d(dep_weighted, downsample_rate) * (downsample_rate ** 2)
        mask_sum = F.avg_pool2d(valid_sparse_mask, downsample_rate) * (downsample_rate ** 2)
        
        # 避免除零：仅在 mask_sum > 0 时计算均值
        dep_down = torch.where(mask_sum > 0, dep_sum / mask_sum, torch.zeros_like(dep_sum))
        valid_mask_down_b = (mask_sum > 0)
        valid_mask_down = valid_mask_down_b.float()

    elif depth_downsample_method == "min":
        # 用 inf 表示无效深度（基于掩码，而非 dep == 0）
        dep_with_inf = torch.where(valid_sparse_mask > 0, dep, torch.tensor(float('inf'), device=dep.device))
        
        # min-pooling via max
        dep_neg = -dep_with_inf
        dep_min_neg = F.max_pool2d(dep_neg, downsample_rate, stride=downsample_rate)
        dep_min = -dep_min_neg
        
        # 更新掩码：邻域内有任一有效点即有效
        valid_mask_down = F.max_pool2d(valid_sparse_mask, downsample_rate, stride=downsample_rate)
        
        # 将无效区域深度设为 0（保持与输入一致）
        dep_down = torch.where(valid_mask_down > 0, dep_min, torch.zeros_like(dep_min))
        valid_mask_down_b = (valid_mask_down > 0)
        valid_mask_down = valid_mask_down_b.float()

    return dep_down, valid_mask_down, valid_mask_down_b

def sample_lidar_lines(
    depth_map: torch.Tensor,
    intrinsics: torch.Tensor,
    keep_ratio: float = 1.0,
    num_lidar_lines: int = 128
):
    assert depth_map.ndim == 3 and depth_map.shape[0] == 1
    assert intrinsics.shape == (4, 4)
    
    device = depth_map.device
    comp_dtype = intrinsics.dtype  # 计算用的 dtype，如 float32
    H, W = depth_map.shape[1], depth_map.shape[2]
    depth = depth_map.squeeze(0)  # (H, W)

    valid_mask = ~torch.isnan(depth)
    if not valid_mask.any():
        return torch.zeros_like(depth_map)

    # ✅ 保留原始整数索引（long）—— 用于所有 indexing 操作
    v_idx, u_idx = torch.nonzero(valid_mask, as_tuple=True)  # (N,), (N,) → dtype=torch.long

    # 获取深度值（用整数索引）
    z = depth[v_idx, u_idx]  # (N,)

    # ✅ 转为浮点用于投影计算
    u_float = u_idx.to(dtype=comp_dtype)
    v_float = v_idx.to(dtype=comp_dtype)

    # Back-project to 3D
    K_inv = torch.inverse(intrinsics[:3, :3])  # (3, 3)
    uv1 = torch.stack([u_float, v_float, torch.ones_like(u_float)], dim=0)  # (3, N)
    points_cam = K_inv @ uv1  # (3, N)
    points_cam = points_cam * z.unsqueeze(0)  # (3, N)
    points_cam = points_cam.T  # (N, 3)

    # Compute pitch
    distances = torch.norm(points_cam, dim=1)
    valid_dist = distances > 1e-8
    if not valid_dist.any():
        return torch.zeros_like(depth_map)

    y_over_r = points_cam[valid_dist, 1] / distances[valid_dist]
    y_over_r = torch.clamp(y_over_r, -1.0, 1.0)
    pitch = torch.full_like(distances, float('nan'), dtype=comp_dtype, device=device)
    pitch[valid_dist] = torch.asin(y_over_r)

    # Filter valid pitch
    valid_pitch = ~torch.isnan(pitch)
    if not valid_pitch.any():
        return torch.zeros_like(depth_map)

    # ✅ 注意：这里我们对原始整数索引做筛选！
    v_valid = v_idx[valid_pitch]   # 仍是 long
    u_valid = u_idx[valid_pitch]   # 仍是 long
    pitch_clean = pitch[valid_pitch]

    min_pitch = pitch_clean.min()
    max_pitch = pitch_clean.max()
    if max_pitch <= min_pitch:
        out = torch.zeros_like(depth_map)
        out[0, v_valid[0], u_valid[0]] = depth[v_valid[0], u_valid[0]]
        return out

    # Discretize into lines
    angle_interval = (max_pitch - min_pitch) / num_lidar_lines
    line_indices = torch.floor((pitch_clean - min_pitch) / angle_interval).to(torch.long)
    line_indices = torch.clamp(line_indices, 0, num_lidar_lines - 1)

    # Determine kept lines
    step = max(1, int(round(1.0 / keep_ratio)))
    kept_line_mask = (line_indices % step) == 0  # (N_valid,) → bool tensor

    # ✅ 现在 v_valid 和 u_valid 是 long，kept_line_mask 是 bool，索引合法！
    sampled = torch.zeros_like(depth_map)
    sampled[0, v_valid[kept_line_mask], u_valid[kept_line_mask]] = depth[v_valid[kept_line_mask], u_valid[kept_line_mask]]
    sampled_mask_b = (sampled > 0)
    sampled_mask = sampled_mask_b.float()
    return sampled, sampled_mask_b, sampled_mask

def resize_sparse_prompt(
    prompt: torch.Tensor,
    target_size=(480, 640),
    original_size=(375, 1242),
    preserve_values=True,
    fill_value=0.0
) -> torch.Tensor:
    """
    Resize a sparse prompt tensor from original_size to target_size,
    preserving non-zero prompt locations as accurately as possible.

    Args:
        prompt (torch.Tensor): Input sparse prompt tensor of shape (1, H, W)
        target_size (tuple): (H_new, W_new) = (480, 640)
        original_size (tuple): (H_orig, W_orig) = (375, 1242)
        preserve_values (bool): If True, keep original non-zero values;
                                if False, set all to 1.0 (binary mask)
        fill_value (float): Value for background (usually 0.0)

    Returns:
        torch.Tensor: Resized sparse prompt of shape (1, H_new, W_new)
    """
    assert prompt.ndim == 3 and prompt.shape[0] == 1, f"Expected (1, H, W), got {prompt.shape}"
    H_orig, W_orig = original_size
    H_new, W_new = target_size

    # Validate input spatial shape
    assert prompt.shape[1:] == (H_orig, W_orig), \
        f"Expected spatial shape {original_size}, got {prompt.shape[1:]}"

    device = prompt.device
    dtype = prompt.dtype

    # Flatten and find non-zero indices
    prompt_flat = prompt.view(-1)  # (H*W,)
    nonzero_mask = prompt_flat != 0
    nonzero_vals = prompt_flat[nonzero_mask]  # (N,)

    if nonzero_vals.numel() == 0:
        return torch.full((1, H_new, W_new), fill_value, dtype=dtype, device=device)

    # Get original (y, x) coordinates
    nonzero_indices = torch.nonzero(nonzero_mask).squeeze(1)  # (N,)
    y_orig = nonzero_indices // W_orig  # row index
    x_orig = nonzero_indices % W_orig   # col index

    # Compute scaling factors (direct stretch)
    scale_y = H_new / H_orig   # e.g., 480 / 375
    scale_x = W_new / W_orig   # e.g., 640 / 1242

    # Map to new coordinates (float)
    y_new_f = y_orig.float() * scale_y
    x_new_f = x_orig.float() * scale_x

    # Round to nearest integer (nearest neighbor)
    y_new = torch.round(y_new_f).long()
    x_new = torch.round(x_new_f).long()

    # Clip to valid range
    y_new = torch.clamp(y_new, 0, H_new - 1)
    x_new = torch.clamp(x_new, 0, W_new - 1)

    # Create output tensor
    output = torch.full((1, H_new, W_new), fill_value, dtype=dtype, device=device)

    # Flatten output to assign values
    output_flat = output.view(-1)
    new_indices = y_new * W_new + x_new

    if preserve_values:
        output_flat[new_indices] = nonzero_vals
    else:
        output_flat[new_indices] = 1.0

    return output.view(1, H_new, W_new)


def Normalized_Log_Prompt(prompt: torch.Tensor, prompt_mask: torch.Tensor, min_depth: torch.Tensor, max_depth: torch.Tensor, eps=1e-6):
    log_depth = torch.log(prompt)
    log_min = torch.log(min_depth)
    log_max = torch.log(max_depth)

    p = (log_depth - log_min) / (log_max - log_min)

    p = torch.clamp(p, eps, 1.0 - eps)

    logit_target = torch.logit(p)
    logit_target = torch.where((prompt_mask>0.5), logit_target, torch.zeros_like(logit_target))
    return torch.cat([logit_target, prompt_mask], dim=1)
