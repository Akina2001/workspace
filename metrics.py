import os
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

import mvsanywhere.options as options
from mvsanywhere.utils.dataset_utils import get_dataset
from mvsanywhere.utils.generic_utils import cache_model_outputs, to_gpu
from mvsanywhere.utils.metrics_utils import (
    ResultsAverager,
    compute_depth_metrics_batched,
)
from mvsanywhere.utils.model_utils import get_model_class, load_model_inference
from mvsanywhere.utils.visualization_utils import quick_viz_export




def main(opts):
    # get dataset
    assert len(opts.datasets) == 1, f"Expected only one dataset but got {len(opts.datasets)}"
    dataset_opts = opts.datasets[0]
    dataset_class, scans = get_dataset(
        dataset_opts.dataset, dataset_opts.dataset_scan_split_file, opts.single_debug_scan_id
    )

    # path where results for this model, dataset, and tuple type are.
    results_path = os.path.join(
        opts.output_base_path, opts.name, dataset_opts.dataset, dataset_opts.frame_tuple_type
    )

    # set up directories for fusion
    if opts.run_fusion:
        mesh_output_folder_name = (
            f"{opts.fusion_resolution}_{opts.fusion_max_depth}_{opts.depth_fuser}"
        )

        if opts.mask_pred_depth:
            mesh_output_folder_name = mesh_output_folder_name + "_masked"
        if opts.fuse_color:
            mesh_output_folder_name = mesh_output_folder_name + "_color"
        if opts.fusion_use_raw_lowest_cost:
            mesh_output_folder_name = mesh_output_folder_name + "_raw_cv"
        if opts.extended_neg_truncation:
            mesh_output_folder_name = mesh_output_folder_name + "_neg_trunc"

        mesh_output_dir = os.path.join(results_path, "meshes", mesh_output_folder_name)

        Path(mesh_output_dir).mkdir(parents=True, exist_ok=True)
        print(f"".center(80, "#"))
        print(f" Running fusion! Using {opts.depth_fuser} ".center(80, "#"))
        print(f"Output directory:\n{mesh_output_dir} ".center(80, "#"))
        print(f"".center(80, "#"))
        print("")

    # set up directories for caching depths
    if opts.cache_depths:
        # path where we cache depth maps
        depth_output_dir = os.path.join(results_path, "depths")

        Path(depth_output_dir).mkdir(parents=True, exist_ok=True)
        print(f"".center(80, "#"))
        print(f" Caching depths.".center(80, "#"))
        print(f"Output directory:\n{depth_output_dir} ".center(80, "#"))
        print(f"".center(80, "#"))
        print("")

    # set up directories for quick depth visualizations
    if opts.dump_depth_visualization:
        viz_output_folder_name = "quick_viz"
        viz_output_dir = os.path.join(results_path, "viz", viz_output_folder_name)

        Path(viz_output_dir).mkdir(parents=True, exist_ok=True)
        print(f"".center(80, "#"))
        print(f" Saving quick viz.".center(80, "#"))
        print(f"Output directory:\n{viz_output_dir} ".center(80, "#"))
        print(f"".center(80, "#"))
        print("")

    # set up directory for saving scores
    scores_output_dir = os.path.join(results_path, "scores")
    Path(scores_output_dir).mkdir(parents=True, exist_ok=True)

    # Set up model. Note that we're not passing in opts as an argument, although
    # we could. We're being pretty stubborn with using the options the model had
    # used when training, saved internally as part of hparams in the checkpoint.
    # You can change this at inference by passing in 'opts=opts,' but there
    # be dragons if you're not careful.

    model_class_to_use = get_model_class(opts)
    model = load_model_inference(opts, model_class_to_use)
    model = model.cuda().eval()

    # setting up overall result averagers
    all_frame_metrics = None
    all_scene_metrics = None

    all_frame_metrics = ResultsAverager(opts.name, f"frame metrics")
    all_scene_metrics = ResultsAverager(opts.name, f"scene metrics")

    with torch.inference_mode():
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)

        # loop over scans
        for scan in tqdm(scans):
            # initialize fuser if we need to fuse
            if opts.run_fusion:
                from mvsanywhere.tools import fusers_helper
                fuser = fusers_helper.get_fuser(opts, scan)

            # set up dataset with current scan
            dataset = dataset_class(
                dataset_opts.dataset_path,
                split=dataset_opts.split,
                mv_tuple_file_suffix=dataset_opts.mv_tuple_file_suffix,
                limit_to_scan_id=scan,
                include_full_res_depth=True,
                tuple_info_file_location=dataset_opts.tuple_info_file_location,
                num_images_in_tuple=None,
                shuffle_tuple=opts.shuffle_tuple,
                include_high_res_color=(
                    (opts.fuse_color and opts.run_fusion) or opts.dump_depth_visualization
                ),
                include_full_depth_K=True,
                skip_frames=opts.skip_frames,
                skip_to_frame=opts.skip_to_frame,
                image_width=opts.image_width,
                image_height=opts.image_height,
                pass_frame_id=True,
                disable_flip=True,
                rotate_images=opts.rotate_images,
                matching_scale=opts.matching_scale,
                prediction_scale=opts.prediction_scale,
                prediction_num_scales=opts.prediction_num_scales
            )

            assert len(dataset) > 0, f"Dataset {scan} is empty."

            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=opts.batch_size,
                shuffle=False,
                num_workers=opts.num_workers,
                drop_last=False,
            )

            # initialize scene averager
            scene_frame_metrics = ResultsAverager(opts.name, f"scene {scan} metrics")

            for batch_ind, batch in enumerate(tqdm(dataloader)):
                # get data, move to GPU
                cur_data, src_data = batch
                cur_data = to_gpu(cur_data, key_ignores=["frame_id_string"])
                src_data = to_gpu(src_data, key_ignores=["frame_id_string"])

                depth_gt = cur_data["full_res_depth_b1hw"]

                # run to get output, also measure time
                start_time.record()
                # use unbatched (looping) matching encoder image forward passes
                # for numerically stable testing. If opts.fast_cost_volume, then
                # batch.
                outputs = model(
                    phase="test",
                    cur_data=cur_data,
                    src_data=src_data,
                    unbatched_matching_encoder_forward=(not opts.fast_cost_volume),
                    return_mask=True,
                    num_refinement_steps=1,
                )

                end_time.record()
                torch.cuda.synchronize()

                elapsed_model_time = start_time.elapsed_time(end_time)

                upsampled_depth_pred_b1hw = F.interpolate(
                    outputs["depth_pred_s0_b1hw"],
                    size=(depth_gt.shape[-2], depth_gt.shape[-1]),
                    mode="nearest",
                )

                # inf max depth matches DVMVS metrics, using minimum of 0.5m
                valid_mask_b = cur_data["full_res_depth_b1hw"] > 0.5

                # Check if there any valid gt points in this sample
                if (valid_mask_b).any():
                    # compute metrics
                    metrics_b_dict = compute_depth_metrics_batched(
                        depth_gt.flatten(start_dim=1).float(),
                        upsampled_depth_pred_b1hw.flatten(start_dim=1).float(),
                        valid_mask_b.flatten(start_dim=1),
                        mult_a=True,
                    )

                    # go over batch and get metrics frame by frame to update
                    # the averagers
                    for element_index in range(depth_gt.shape[0]):
                        if (~valid_mask_b[element_index]).all():
                            # ignore if no valid gt exists
                            continue

                        element_metrics = {}
                        for key in list(metrics_b_dict.keys()):
                            element_metrics[key] = metrics_b_dict[key][element_index]

                        # get per frame time in the batch
                        element_metrics["model_time"] = elapsed_model_time / depth_gt.shape[0]

                        # both this scene and all frame averagers
                        scene_frame_metrics.update_results(element_metrics)
                        all_frame_metrics.update_results(element_metrics)

            # compute a clean average
            scene_frame_metrics.compute_final_average()

            # one scene counts as a complete unit of metrics
            all_scene_metrics.update_results(scene_frame_metrics.final_metrics)

            # print running metrics.
            print("\nScene metrics:")
            scene_frame_metrics.print_sheets_friendly(include_metrics_names=True)
            scene_frame_metrics.output_json(
                os.path.join(scores_output_dir, f"{scan.replace('/', '_')}_metrics.json")
            )
            # print running metrics.
            print("\nRunning frame metrics:")
            all_frame_metrics.print_sheets_friendly(
                include_metrics_names=False,
                print_running_metrics=True,
            )

        # compute and print final average
        print("\nFinal metrics:")
        all_scene_metrics.compute_final_average()
        all_scene_metrics.pretty_print_results(print_running_metrics=False)
        all_scene_metrics.print_sheets_friendly(
            include_metrics_names=True,
            print_running_metrics=False,
        )
        all_scene_metrics.output_json(
            os.path.join(scores_output_dir, f"all_scene_avg_metrics_{dataset_opts.split}.json")
        )

        print("")
        all_frame_metrics.compute_final_average()
        all_frame_metrics.pretty_print_results(print_running_metrics=False)
        all_frame_metrics.print_sheets_friendly(
            include_metrics_names=True, print_running_metrics=False
        )
        all_frame_metrics.output_json(
            os.path.join(scores_output_dir, f"all_frame_avg_metrics_{dataset_opts.split}.json")
        )


if __name__ == "__main__":
    # don't need grad for test.
    torch.set_grad_enabled(False)

    # get an instance of options and load it with config file(s) and cli args.
    option_handler = options.OptionsHandler()
    option_handler.parse_and_merge_options()
    option_handler.pretty_print_options()
    print("\n")
    opts = option_handler.options

    # if no GPUs are available for us then, use the 32 bit on CPU
    if opts.gpus == 0:
        print("Setting precision to 32 bits since --gpus is set to 0.")
        opts.precision = 32

    main(opts)




import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch
import argparse
from typing import List, Dict, Tuple


def load_depth_file(filepath: str) -> np.ndarray:
    """
    根据文件扩展名自动选择加载方式
    支持 .png (16-bit), .exr (float32), .npy
    """
    ext = Path(filepath).suffix.lower()

    if ext == '.png':
        # 假设是 16-bit depth: value / 256.0
        depth = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(f"Unable to load {filepath}")
        if depth.dtype == np.uint16:
            depth = depth.astype(np.float32) / 256.0
        elif depth.dtype == np.float32:
            pass  # already float
        else:
            depth = depth.astype(np.float32)
    elif ext == '.exr':
        # OpenCV can read EXR if enabled
        os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
        depth = cv2.imread(filepath, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH)
        if depth is None:
            raise FileNotFoundError(f"Unable to load {filepath}")
        if len(depth.shape) == 3:
            depth = depth[:, :, 0]  # take first channel
    elif ext == '.npy':
        depth = np.load(filepath)
    else:
        raise ValueError(f"Unsupported depth format: {ext}")

    return depth


def compute_depth_metrics(
    depth_pred: np.ndarray,
    depth_gt: np.ndarray,
    min_depth: float = 0.5,
    max_depth: float = 10.0,
    mask_gt_zero: bool = True,
) -> Dict[str, float]:
    """
    Compute standard depth metrics (adapted from MVSAnywhere)
    Inputs:
        depth_pred: (H, W) predicted depth
        depth_gt: (H, W) ground truth depth
        min_depth: minimum valid depth
        max_depth: maximum valid depth
        mask_gt_zero: treat gt depth == 0 as invalid
    Returns:
        dict of metrics: rmse, mae, irmse, imae, delta_1, delta_2, delta_3
    """
    # Convert to torch for consistent computation
    depth_pred = torch.from_numpy(depth_pred).float().unsqueeze(0).unsqueeze(0)  # B=1, C=1
    depth_gt = torch.from_numpy(depth_gt).float().unsqueeze(0).unsqueeze(0)

    # Valid mask: gt > 0 and within range
    valid_mask = (depth_gt > min_depth) & (depth_gt <= max_depth)
    if mask_gt_zero:
        valid_mask = valid_mask & (depth_gt > 0)

    if not valid_mask.any():
        # Return NaN if no valid pixels
        return {k: float('nan') for k in ['rmse', 'mae', 'irmse', 'imae', 'delta_1', 'delta_2', 'delta_3']}

    pred = depth_pred[valid_mask].flatten()
    gt = depth_gt[valid_mask].flatten()

    # Normal metrics
    rmse = torch.sqrt((pred - gt).pow(2).mean()).item()
    mae = (pred - gt).abs().mean().item()

    # Inverse metrics
    irmse = torch.sqrt(((1.0 / pred) - (1.0 / gt)).pow(2).mean()).item()
    imae = ((1.0 / pred) - (1.0 / gt)).abs().mean().item()

    # Accuracy: % of pixels with relative error < threshold
    thresh = torch.maximum(pred / gt, gt / pred)
    delta_1 = (thresh < 1.25).float().mean().item()
    delta_2 = (thresh < 1.25 ** 2).float().mean().item()
    delta_3 = (thresh < 1.25 ** 3).float().mean().item()

    return {
        'rmse': rmse,
        'mae': mae,
        'irmse': irmse,
        'imae': imae,
        'delta_1': delta_1,
        'delta_2': delta_2,
        'delta_3': delta_3,
        'num_valid_pixels': valid_mask.sum().item(),
    }


class ResultsAverager:
    """Simple class to average metrics across frames"""
    def __init__(self, name: str, desc: str):
        self.name = name
        self.desc = desc
        self.totals = {}
        self.counts = {}

    def update_results(self, metrics_dict: Dict[str, float]):
        for k, v in metrics_dict.items():
            if not np.isfinite(v):
                continue
            if k not in self.totals:
                self.totals[k] = 0.0
                self.counts[k] = 0
            self.totals[k] += v
            self.counts[k] += 1

    def compute_final_average(self) -> Dict[str, float]:
        return {k: self.totals[k] / self.counts[k] for k in self.totals}

    def pretty_print_results(self):
        print(f"\n📊 Final Averaged Metrics ({self.desc}):")
        avg = self.compute_final_average()
        for k, v in avg.items():
            if 'delta' in k:
                print(f"{k.upper():>8}: {v*100:.2f}%")
            else:
                print(f"{k.upper():>8}: {v:.4f}")

    def output_json(self, path: str):
        import json
        with open(path, 'w') as f:
            json.dump(self.compute_final_average(), f, indent=2)


def evaluate_depth_folder(
    pred_dir: str,
    gt_dir: str,
    output_dir: str,
    img_ext: str = '.png',
    min_depth: float = 0.5,
    max_depth: float = 10.0,
    mask_gt_zero: bool = True,
    ignore_missing: bool = False,
):
    """
    Evaluate all depth maps in pred_dir against gt_dir.
    pred_dir and gt_dir should have the same filenames.
    """
    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all prediction files
    pred_files: List[Path] = list(pred_dir.rglob(f"*{img_ext}"))
    pred_files = sorted(pred_files, key=lambda x: x.name)
    print(f"Found {len(pred_files)} predicted depth maps.")

    all_frame_metrics = ResultsAverager("eval", "frame metrics")
    file_metrics = {}  # store per-file metrics

    for pred_path in tqdm(pred_files, desc="Evaluating"):
        # Corresponding GT path
        gt_path = gt_dir / pred_path.relative_to(pred_dir)
        if not gt_path.exists():
            if ignore_missing:
                print(f"Missing GT: {gt_path}")
                continue
            else:
                raise FileNotFoundError(f"GT not found: {gt_path}")

        try:
            depth_pred = load_depth_file(str(pred_path))
            depth_gt = load_depth_file(str(gt_path))

            # Ensure same shape
            if depth_pred.shape != depth_gt.shape:
                # Resize prediction to match GT (if needed)
                depth_pred = cv2.resize(depth_pred, (depth_gt.shape[1], depth_gt.shape[0]),
                                       interpolation=cv2.INTER_NEAREST)

            metrics = compute_depth_metrics(
                depth_pred, depth_gt,
                min_depth=min_depth,
                max_depth=max_depth,
                mask_gt_zero=mask_gt_zero
            )

            all_frame_metrics.update_results(metrics)
            file_metrics[pred_path.name] = metrics

        except Exception as e:
            print(f"Error processing {pred_path.name}: {e}")
            continue

    # Save per-frame metrics
    import json
    with open(output_dir / "per_frame_metrics.json", 'w') as f:
        json.dump(file_metrics, f, indent=2)

    # Save averaged metrics
    final_metrics = all_frame_metrics.compute_final_average()
    all_frame_metrics.output_json(output_dir / "frame_avg_metrics.json")
    all_frame_metrics.pretty_print_results()

    print(f"\nEvaluation completed. Results saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate depth maps against ground truth.")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory with predicted depth maps")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory with ground truth depth maps")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save evaluation results")
    parser.add_argument("--img_ext", type=str, default=".png", help="Extension of depth files (e.g., .png, .exr)")
    parser.add_argument("--min_depth", type=float, default=0.5, help="Minimum valid depth")
    parser.add_argument("--max_depth", type=float, default=10.0, help="Maximum valid depth")
    parser.add_argument("--mask_gt_zero", action="store_true", help="Treat GT depth == 0 as invalid")
    parser.add_argument("--ignore_missing", action="store_true", help="Skip frames with missing GT")

    args = parser.parse_args()

    evaluate_depth_folder(
        pred_dir=args.pred_dir,
        gt_dir=args.gt_dir,
        output_dir=args.output_dir,
        img_ext=args.img_ext,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        mask_gt_zero=args.mask_gt_zero,
        ignore_missing=args.ignore_missing,
    )
