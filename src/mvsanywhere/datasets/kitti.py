import os
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"

import numpy as np
from PIL import Image
import torch
import cv2

from mvsanywhere.datasets.generic_mvs_dataset import GenericMVSDataset
from mvsanywhere.utils.generic_utils import imagenet_normalize
from mvsanywhere.utils.geometry_utils import pose_distance, rotz
from mvsanywhere.utils.prompt_utils import sample_lidar_lines, resize_sparse_prompt


class KITTIDataset(GenericMVSDataset):
    """
    MVS KITTIDataset Dataset class.

    Inherits from GenericMVSDataset and implements missing methods. See
    GenericMVSDataset for how tuples work.

    NOTE: This dataset will place NaNs where gt depth maps are invalid.

    """ 

    def __init__(
        self,
        dataset_path,
        split,
        mv_tuple_file_suffix,
        include_full_res_depth=False,
        limit_to_scan_id=None,
        num_images_in_tuple=None,
        tuple_info_file_location=None,
        image_height=384,
        image_width=512,
        high_res_image_width=None,
        high_res_image_height=None,
        image_depth_ratio=2,
        shuffle_tuple=False,
        include_full_depth_K=False,
        include_high_res_color=False,
        pass_frame_id=False,
        skip_frames=None,
        skip_to_frame=None,
        verbose_init=True,
        min_valid_depth=1e-3,
        max_valid_depth=1e3,
        disable_flip=False,
        rotate_images=False,
        matching_scale=0.25,
        prediction_scale=0.5,
        prediction_num_scales=5,
    ):
        super().__init__(
            dataset_path=dataset_path,
            split=split,
            mv_tuple_file_suffix=mv_tuple_file_suffix,
            include_full_res_depth=include_full_res_depth,
            limit_to_scan_id=limit_to_scan_id,
            num_images_in_tuple=num_images_in_tuple,
            tuple_info_file_location=tuple_info_file_location,
            image_height=image_height,
            image_width=image_width,
            high_res_image_width=high_res_image_width,
            high_res_image_height=high_res_image_height,
            image_depth_ratio=image_depth_ratio,
            shuffle_tuple=shuffle_tuple,
            include_full_depth_K=include_full_depth_K,
            include_high_res_color=include_high_res_color,
            pass_frame_id=pass_frame_id,
            skip_frames=skip_frames,
            skip_to_frame=skip_to_frame,
            verbose_init=verbose_init,
            disable_flip=disable_flip,
            matching_scale=matching_scale,
            prediction_scale=prediction_scale,
            prediction_num_scales=prediction_num_scales,
        )

        """
        Args:
            dataset_path: base path to the dataaset directory.
            split: the dataset split.
            mv_tuple_file_suffix: a suffix for the tuple file's name. The 
                tuple filename searched for wil be 
                {split}{mv_tuple_file_suffix}.
            tuple_info_file_location: location to search for a tuple file, if 
                None provided, will search in the dataset directory under 
                'tuples'.
            limit_to_scan_id: limit loaded tuples to one scan's frames.
            num_images_in_tuple: optional integer to limit tuples to this number
                of images.
            image_height, image_width: size images should be loaded at/resized 
                to. 
            include_high_res_color: should the dataset pass back higher 
                resolution images.
            high_res_image_height, high_res_image_width: resolution images 
                should be resized if we're passing back higher resolution 
                images.
            image_depth_ratio: returned gt depth maps "depth_b1hw" will be of 
                size (image_height, image_width)/image_depth_ratio.
            include_full_res_depth: if true will return depth maps from the 
                dataset at the highest resolution available.
            shuffle_tuple: by default source images will be ordered according to 
                overall pose distance to the reference image. When this flag is
                true, source images will be shuffled. Only used for ablation.
            pass_frame_id: if we should return the frame_id as part of the item 
                dict
            skip_frames: if not none, will stride the tuple list by this value.
                Useful for only fusing every 'skip_frames' frame when fusing 
                depth.
            verbose_init: if True will let the init print details on the 
                initialization.
            min_valid_depth, max_valid_depth: values to generate a validity mask
                for depth maps.
        
        """

        self.min_valid_depth = 1e-2
        self.max_valid_depth = 1e2

    def get_frame_id_string(self, frame_id):
        """Returns an id string for this frame_id that's unique to this frame
        within the scan.

        This string is what this dataset uses as a reference to store files
        on disk.
        """
        return frame_id

    def get_valid_frame_path(self, split, scan):
        """returns the filepath of a file that contains valid frame ids for a
        scan."""

        scan_dir = (
            Path(self.dataset_path)
            / "valid_frames"
            / self.get_sub_folder_dir(split)
            / scan
        )

        scan_dir.mkdir(parents=True, exist_ok=True)

        return os.path.join(str(scan_dir), "valid_frames.txt")
    
    def _get_frame_ids(self, split, scan):
        # Load intrinsic.txt file with frame info
        poses = np.loadtxt(
            Path(self.dataset_path) / "raw_data" / scan.split(f'{split}/')[1].split("_drive")[0] / scan.split(f'{split}/')[1] / "pose.txt"
        )
        
        num_frames = poses.shape[0]
        frame_ids = [n for n in range(num_frames)]

        return frame_ids

    def get_valid_frame_ids(self, split, scan, store_computed=True):
        """Either loads or computes the ids of valid frames in the dataset for
        a scan.

        A valid frame is one that has an existing RGB frame, an existing
        depth file, and existing pose file where the pose isn't inf, -inf,
        or nan.

        Args:
            split: the data split (train/val/test)
            scan: the name of the scan
            store_computed: store the valid_frame file where we'd expect to
            see the file in the scan folder. get_valid_frame_path defines
            where this file is expected to be. If the file can't be saved,
            a warning will be printed and the exception reason printed.

        Returns:
            valid_frames: a list of strings with info on valid frames.
            Each string is a concat of the scan_id and the frame_id.
        """
        valid_frame_path = self.get_valid_frame_path(split, scan)

        if os.path.exists(valid_frame_path):
            # valid frame file exists, read that to find the ids of frames with
            # valid poses.
            with open(valid_frame_path) as f:
                valid_frames = f.readlines()
        else:
            # find out which frames have valid poses
            print(f"computing valid frames for scene {scan}.")

            frame_ids = self._get_frame_ids(split, scan)

            valid_frames = []
            dist_to_last_valid_frame = 0
            bad_file_count = 0
            for frame_ind in frame_ids:
                
                image_path = self.get_color_filepath(scan, frame_ind)

                try:
                    np.array(Image.open(image_path))
                except:
                    bad_file_count += 1
                    dist_to_last_valid_frame += 1
                    print(f"Fail to load image {image_path}")
                    continue

                depth_filepath = self.get_full_res_depth_filepath(scan, frame_ind)
                
                try:
                    self._load_depth(depth_filepath)
                except:
                    bad_file_count += 1
                    dist_to_last_valid_frame += 1
                    print(f"Fail to load depth {depth_filepath}")
                    continue

                world_T_cam_44, _ = self.load_pose(scan, frame_ind)
                if (
                    np.isnan(np.sum(world_T_cam_44))
                    or np.isinf(np.sum(world_T_cam_44))
                    or np.isneginf(np.sum(world_T_cam_44))
                ):
                    bad_file_count += 1
                    dist_to_last_valid_frame += 1
                    continue

                valid_frames.append(f"{scan} {frame_ind} {dist_to_last_valid_frame}")
                dist_to_last_valid_frame = 0
            if (bad_file_count / len(frame_ids)) > 0.5:
                exit()
            print(f"Scene {scan} has {bad_file_count} bad frame files out of " f"{len(frame_ids)}.")

            # store computed if we're being asked, but wrapped inside a try
            # incase this directory is read only.
            if store_computed:
                # store those files to valid_frames.txt
                try:
                    with open(valid_frame_path, "w") as f:
                        f.write("\n".join(valid_frames) + "\n")
                except Exception as e:
                    print(f"Couldn't save valid_frames at {valid_frame_path}, " f"cause:")
                    print(e)

        return valid_frames

    def get_color_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's color file at the dataset's
        configured RGB resolution.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            Either the filepath for a precached RGB file at the size
            required, or if that doesn't exist, the full size RGB frame
            from the dataset.

        """
        cached_resized_path = (
            Path(self.dataset_path)
            / "cached_data"
            / scan_id.split(f'{self.split}/')[1].split("_drive")[0]
            / scan_id.split(f'{self.split}/')[1]
            / "data"
            / f"{int(frame_id):010d}.{self.image_width}_{self.image_height}.png"
        )

        if cached_resized_path.exists():
            return str(cached_resized_path)

        path = (
            Path(self.dataset_path)
            / "raw_data"
            / scan_id.split(f'{self.split}/')[1].split("_drive")[0]
            / scan_id.split(f'{self.split}/')[1]
            / "data"
            / f"{int(frame_id):010d}.png"
        )

        return str(path)

    def get_high_res_color_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's higher res color file at the
        dataset's configured high RGB resolution.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            The full size RGB frame from the dataset.
        """
        path = (
            Path(self.dataset_path)
            / "raw_data"
            / scan_id.split(f'{self.split}/')[1].split("_drive")[0]
            / scan_id.split(f'{self.split}/')[1]
            / "data"
            / f"{int(frame_id):010d}.png"
        )
        # instead return the default image
        return str(path)

    def get_cached_depth_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's depth file at the dataset's
        configured depth resolution.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            Filepath for a precached depth file at the size
            required.

        """

        # we do not use this method in this dataset
        return ""

    def get_full_res_depth_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's depth file at the native
        resolution in the dataset.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            The full size depth frame from the dataset.

        """
        path = (
            Path(self.dataset_path)
            / scan_id.split("/image")[0]
            / "proj_depth"
            / "groundtruth"
            / scan_id.split("/")[-1]
            / f"{int(frame_id):010d}.png"
        )

        return str(path)
    
    def get_full_res_classgt_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's depth file at the native
        resolution in the dataset.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            The full size depth frame from the dataset.

        """
        path = (
            Path(self.dataset_path)
            / scan_id.split("/image")[0]
            / "proj_depth"
            / "mask"
            / scan_id.split("/")[-1]
            / f"{int(frame_id):010d}.png"
        )


        return str(path)

    def get_full_res_prompt_filepath(self, scan_id, frame_id):
        """returns the filepath for a frame's depth file at the native
        resolution in the dataset.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            The full size depth frame from the dataset.

        """
        path = (
            Path(self.dataset_path)
            / scan_id.split("/image")[0]
            / "proj_depth"
            / "velodyne_raw"
            / scan_id.split("/")[-1]
            / f"{int(frame_id):010d}.png"
        )

        return str(path)


    def load_intrinsics(self, scan_id, frame_id=None, flip=False):
        """Loads intrinsics, computes scaled intrinsics, and returns a dict
        with intrinsics matrices for a frame at multiple scales.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame. Not needed for Hypersim as images
            share intrinsics across a scene.

        Returns:
            output_dict: A dict with
                - K_s{i}_b44 (intrinsics) and invK_s{i}_b44
                (backprojection) where i in [0,1,2,3,4]. i=0 provides
                intrinsics at the scale for depth_b1hw.
                - K_full_depth_b44 and invK_full_depth_b44 provides
                intrinsics for the maximum available depth resolution.
                Only provided when include_full_res_depth is true.

        """
        height_pixels, width_pixels = 375, 1242

        intrinsics = np.loadtxt(
            Path(self.dataset_path) / "raw_data" / scan_id.split(f'{self.split}/')[1].split("_drive")[0] / scan_id.split(f'{self.split}/')[1] / "intrinsics.txt"
        )

        K = torch.eye(4, dtype=torch.float32)
        K[0, 0] = intrinsics[0][0]
        K[1, 1] = intrinsics[1][1]
        K[0, 2] = intrinsics[0][2]
        K[1, 2] = intrinsics[1][2]

        crop = None
        width, height = width_pixels, height_pixels

        # Apply random resize + crop only during training
        if self.split == "train":
            top, left, h, w = self.random_resize_crop.get_params(
                torch.empty((height_pixels, width_pixels)),
                self.random_resize_crop.scale,
                self.random_resize_crop.ratio
            )
            K[0, 2] -= left
            K[1, 2] -= top
            width, height = w, h
            crop = (left, top, left + w, top + h)

        # Apply horizontal flip if needed
        if flip:
            K[0, 2] = float(width) - K[0, 2]

        output_dict = {}

        # Full-resolution depth intrinsics (optional)
        if self.include_full_depth_K:
            K_full = K.clone()
            output_dict["K_full_depth_b44"] = K_full
            output_dict["invK_full_depth_b44"] = torch.linalg.inv(K_full)

        # Matching resolution intrinsics
        K_matching = K.clone()
        K_matching[0] *= self.matching_width / float(width)
        K_matching[1] *= self.matching_height / float(height)
        output_dict["K_matching_b44"] = K_matching
        output_dict["invK_matching_b44"] = torch.linalg.inv(K_matching)

        # Scale to target depth resolution
        K_depth = K.clone()
        K_depth[0] *= self.depth_width / float(width)
        K_depth[1] *= self.depth_height / float(height)

        # Multi-scale intrinsics for prediction
        for i in range(self.prediction_num_scales):
            K_scaled = K_depth.clone()
            K_scaled[:2] /= 2 ** i
            output_dict[f"K_s{i}_b44"] = K_scaled
            output_dict[f"invK_s{i}_b44"] = torch.linalg.inv(K_scaled)

        return output_dict, crop

    @staticmethod
    def _load_depth(depth_path, is_float16=True):
        depth_png = np.array(Image.open(depth_path))
        assert(np.max(depth_png) > 255) or (np.max(depth_png) == 0), "np.max(depth_png=={}".format(np.max(depth_png))

        depth = depth_png.astype(np.float32)
        return depth
        
    @staticmethod
    def _load_classgt(classgt_path, is_float16=True):
        mask = Image.open(classgt_path)
        if mask.mode != 'L': mask = mask.convert('L')
        arr = (np.asarray(mask) > 127).astype(np.uint8)  # 1=sky
        return arr  # [H,W], {0,1}

    @staticmethod
    def _load_prompt(prompt_depth, is_float16=True):
        prompt_png = np.array(Image.open(prompt_depth))
        assert(np.max(prompt_png) > 255) or (np.max(prompt_png) == 0), "np.max(prompt_png=={}".format(np.max(prompt_png))

        prompt = prompt_png.astype(np.float32)
        return prompt

    def load_target_size_depth_and_mask(self, scan_id, frame_id, crop=None):
        """Loads a depth map at the resolution the dataset is configured for.

        Internally, if the loaded depth map isn't at the target resolution,
        the depth map will be resized on-the-fly to meet that resolution.

        NOTE: This function will place NaNs where depth maps are invalid.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            depth: depth map at the right resolution. Will contain NaNs
                where depth values are invalid.
            mask: a float validity mask for the depth maps. (1.0 where depth
            is valid).
            mask_b: like mask but boolean.
        """
        depth_filepath = self.get_full_res_depth_filepath(scan_id, frame_id)
        classgt_filepath = self.get_full_res_classgt_filepath(scan_id, frame_id)

        depth = self._load_depth(depth_filepath)
        classgt = self._load_classgt(classgt_filepath)
        if crop:
            depth = depth[
                crop[1]:crop[3],
                crop[0]:crop[2]
            ]
            classgt = classgt[
                crop[1]:crop[3],
                crop[0]:crop[2]
            ]

        depth = cv2.resize(
            depth, dsize=(self.depth_width, self.depth_height), interpolation=cv2.INTER_NEAREST
        )
        classgt = cv2.resize(
            classgt, dsize=(self.depth_width, self.depth_height), interpolation=cv2.INTER_NEAREST
        )

        skymask = torch.tensor(classgt).unsqueeze(0)
        depth = torch.tensor(depth / 256).float().unsqueeze(0)
        mask_b = torch.tensor(depth > 0).bool()

        # # Get the float valid mask
        mask = mask_b.float()

        if mask.sum() == 0:
            print('0')

        # set invalids to nan
        depth[~mask_b] = torch.tensor(np.nan)

        return depth, mask, mask_b, skymask

    def load_full_res_depth_and_mask(self, scan_id, frame_id):
        """Loads a depth map at the native resolution the dataset provides.

        NOTE: This function will place NaNs where depth maps are invalid.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            full_res_depth: depth map at the right resolution. Will contain
                NaNs where depth values are invalid.
            full_res_mask: a float validity mask for the depth maps. (1.0
            where depth is valid).
            full_res_mask_b: like mask but boolean.
        """
        full_res_depth_filepath = self.get_full_res_depth_filepath(scan_id, frame_id)
        full_res_depth = self._load_depth(full_res_depth_filepath)

        full_res_depth = torch.tensor(full_res_depth / 256).float().unsqueeze(0)
        full_res_mask_b = torch.tensor(full_res_depth > 0).bool()

        # # Get the float valid mask
        full_res_mask = full_res_mask_b.float()

        # set invalids to nan
        full_res_depth[~full_res_mask_b] = torch.tensor(np.nan)

        return full_res_depth, full_res_mask, full_res_mask_b

    def load_full_res_prompt_and_mask(self, scan_id, frame_id):
        """Loads a depth map at the native resolution the dataset provides.

        NOTE: This function will place NaNs where depth maps are invalid.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            full_res_depth: depth map at the right resolution. Will contain
                NaNs where depth values are invalid.
            full_res_mask: a float validity mask for the depth maps. (1.0
            where depth is valid).
            full_res_mask_b: like mask but boolean.
        """
        full_res_prompt_filepath = self.get_full_res_prompt_filepath(scan_id, frame_id)
        full_res_prompt = self._load_prompt(full_res_prompt_filepath)

        full_res_prompt = torch.tensor(full_res_prompt / 256).float().unsqueeze(0)
        full_res_mask_b = torch.tensor(full_res_prompt > 0).bool()

        # # Get the float valid mask
        full_res_mask = full_res_mask_b.float()

        # set invalids to nan
        full_res_prompt[~full_res_mask_b] = torch.tensor(0)

        return full_res_prompt, full_res_mask, full_res_mask_b

    def load_pose(self, scan_id, frame_id):
        """Loads a frame's pose file.

        Args:
            scan_id: the scan this file belongs to.
            frame_id: id for the frame.

        Returns:
            world_T_cam (numpy array): matrix for transforming from the
                camera to the world (pose).
            cam_T_world (numpy array): matrix for transforming from the
                world to the camera (extrinsics).

        """

        poses = np.loadtxt(
            Path(self.dataset_path) / "raw_data" / scan_id.split(f'{self.split}/')[1].split("_drive")[0] / scan_id.split(f'{self.split}/')[1] / "pose.txt"
        )

        world_T_cam = poses[int(frame_id)].reshape(3, 4)
        world_T_cam = np.vstack((world_T_cam, [0,0,0,1]))
        world_T_cam = world_T_cam.astype(np.float32)

        cam_T_world = np.linalg.inv(world_T_cam)

        return world_T_cam, cam_T_world


    def get_frame(self, scan_id, frame_id, load_depth, load_prompt, flip=False):
        """Retrieves a single frame's worth of information.

        NOTE: Returned depth maps will use NaN for values where the depth
        map is invalid.

        Args:
            scan_id: a string defining the scan this frame belongs to.
            frame_id: an integer id for this frame.
            load_depth: a bool flag for loading depth maps and not dummy
                data
            flip: flips images, depth maps, and intriniscs along x.
        Returns:
            output_dict: a dictionary with this frame's information,
            including:
             - image_b3hw: an imagenet normalized RGB tensor of the image,
                resized to [self.image_height, self.image_width].
             - depth_b1hw: groundtruth depth map for this frame tensor,
                resized to [self.depth_height, self.depth_width.]
             - mask_b1hw: valid float mask where 1.0 indicates a valid depth
                value in depth_b1hw.
             - mask_b_b1hw: like mask_b1hw but binary.
             - world_T_cam_b44: transform for transforming points from
                camera to world coordinates. (pose)
             - cam_T_world_b44: transform for transforming points from world
                to camera coordinaetes. (extrinsics)
             - intrinsics: a dictionary with intrinsics at various
                resolutions and their inverses. Includes:
                    - K_s{i}_b44 (intrinsics) and invK_s{i}_b44
                    (backprojection) where i in [0,1,2,3,4]. i=0 provides
                    intrinsics at the scale for depth_b1hw.
                    - K_full_depth_b44 and invK_full_depth_b44 provides
                    intrinsics for the maximum available depth resolution.
                    Only provided when include_full_res_depth is true.
             - frame_id_string: a string that uniquly identifies the frame
                as it is on disk in its filename. Provided when
                pass_frame_id is true.
             - high_res_color_b3hw: an imagenet normalized RGB tensor of the
                image, at 640 (w) by 480 (h) resolution.
                Provided when include_high_res_color is true.
             - full_res_depth_b1hw: highest resolution depth map available.
                Will only be available if include_full_res_depth is true.
                Provided when include_full_res_depth is true.
             - full_res_mask_b1hw: valid float mask where 1.0 indicates a
                valid depth value in full_res_depth_b1hw.
                Provided when include_full_res_depth is true.
             - full_res_mask_b_b1hw: like full_res_mask_b1hw but binary.
             - min_depth: minimum depth in the gt
             - max_depth: maximum depth value in the gt

        """
        # stores output
        output_dict = {}

        # load pose
        world_T_cam, cam_T_world = self.load_pose(scan_id, frame_id)

        # load intrinsics
        intrinsics, crop = self.load_intrinsics(scan_id, frame_id, flip=flip)

        if self.rotate_images:
            T = np.eye(4)
            T[:3, :3] = rotz(-np.pi / 2)
            world_T_cam = world_T_cam @ T
            cam_T_world = np.linalg.inv(world_T_cam)

        if flip:
            T = np.eye(4).astype(world_T_cam.dtype)
            T[0, 0] = -1.0
            world_T_cam = world_T_cam @ T
            cam_T_world = np.linalg.inv(world_T_cam)

        # Load image
        image = self.load_color(scan_id, frame_id, crop)

        if self.rotate_images:
            image = torch.rot90(image, 3, [1, 2])

        if flip:
            image = torch.flip(image, (-1,))

        # Do imagenet normalization
        image = imagenet_normalize(image)

        output_dict.update(
            {
                "image_b3hw": image,
                "world_T_cam_b44": world_T_cam,
                "cam_T_world_b44": cam_T_world,
            }
        )

        output_dict.update(intrinsics)

        if load_depth:
            # get depth
            depth_outputs = self.load_target_size_depth_and_mask(scan_id, frame_id, crop)
            if len(depth_outputs) == 3:
                depth, mask, mask_b = depth_outputs
                skymask = torch.full_like(mask, torch.nan)
            else:
                depth, mask, mask_b, skymask = depth_outputs
                skymask = skymask.float()

            if self.rotate_images:
                depth = torch.rot90(depth, 3, [1, 2])
                mask = torch.rot90(mask, 3, [1, 2])
                mask_b = torch.rot90(mask_b, 3, [1, 2])
                skymask = torch.rot90(skymask, 3, [1, 2])

            if flip:
                depth = torch.flip(depth, (-1,))
                mask = torch.flip(mask, (-1,))
                mask_b = torch.flip(mask_b, (-1,))
                skymask = torch.flip(skymask, (-1,))

            max_depth = depth[torch.isfinite(depth)].max() if torch.isfinite(depth).any().item() else torch.tensor(10.0)
            min_depth = depth[torch.isfinite(depth)].min() if torch.isfinite(depth).any().item() else torch.tensor(10.0)

            max_depth = max_depth * (torch.rand(1)[0] + 1.0)
            min_depth = min_depth * (torch.rand(1)[0] * 0.5 + 0.5)

            output_dict.update(
                {
                    "depth_b1hw": depth,
                    "mask_b1hw": mask,
                    "mask_b_b1hw": mask_b,
                    "max_depth": max_depth, #depth[torch.isfinite(depth)].max() if torch.isfinite(depth).any().item() else torch.tensor(10.0),
                    "min_depth": min_depth, #depth[torch.isfinite(depth)].min() if torch.isfinite(depth).any().item() else torch.tensor(1.0),
                    "skymask_b1hw": skymask,
                }
            )

        # Load high res image
        if self.include_high_res_color:
            high_res_color = self.load_high_res_color(scan_id, frame_id)
            high_res_color = imagenet_normalize(high_res_color)

            if self.rotate_images:
                high_res_color = torch.rot90(high_res_color, 3, [1, 2])

            if flip:
                high_res_color = torch.flip(high_res_color, (-1,))

            output_dict.update(
                {
                    "high_res_color_b3hw": high_res_color,
                }
            )

        if self.include_full_res_depth:
            # get high res depth
            full_res_depth, full_res_mask, full_res_mask_b = self.load_full_res_depth_and_mask(
                scan_id, frame_id
            )

            if self.rotate_images:
                full_res_depth = torch.rot90(full_res_depth, 3, [1, 2])
                full_res_mask = torch.rot90(full_res_mask, 3, [1, 2])
                full_res_mask_b = torch.rot90(full_res_mask_b, 3, [1, 2])

            if flip:
                full_res_depth = torch.flip(full_res_depth, (-1,))
                full_res_mask = torch.flip(full_res_mask, (-1,))
                full_res_mask_b = torch.flip(full_res_mask_b, (-1,))

            output_dict.update(
                {
                    "full_res_depth_b1hw": full_res_depth,
                    "full_res_mask_b1hw": full_res_mask,
                    "full_res_mask_b_b1hw": full_res_mask_b,
                }
            )

        if load_prompt:
            # get high res depth
            full_res_prompt, full_res_prompt_mask, full_res_prompt_mask_b = self.load_full_res_prompt_and_mask(
                scan_id, frame_id
            )

            if self.rotate_images:
                full_res_prompt = torch.rot90(full_res_prompt, 3, [1, 2])
                full_res_prompt_mask = torch.rot90(full_res_prompt_mask, 3, [1, 2])
                full_res_prompt_mask_b = torch.rot90(full_res_prompt_mask_b, 3, [1, 2])

            if flip:
                full_res_prompt = torch.flip(full_res_prompt, (-1,))
                full_res_prompt_mask = torch.flip(full_res_prompt_mask, (-1,))
                full_res_prompt_mask_b = torch.flip(full_res_prompt_mask_b, (-1,))


            sample_prompt, _, _ = sample_lidar_lines(full_res_prompt, intrinsics["K_full_depth_b44"], 0.5, 64)

            sparse_prompt = resize_sparse_prompt(
                sample_prompt, (self.depth_height, self.depth_width), (sample_prompt.shape[-2], sample_prompt.shape[-1])
            )
            
            sparse_prompt_mask_b = (sparse_prompt > 0.)
            sparse_prompt_mask = sparse_prompt_mask_b.float()

            output_dict.update(
                {
                    "sparse_prompt_b1hw": sparse_prompt,
                    "sparse_prompt_mask_b_b1hw": sparse_prompt_mask_b,
                    "sparse_prompt_mask_b1hw": sparse_prompt_mask,
                }
            )

        if self.pass_frame_id:
            output_dict["frame_id_string"] = self.get_frame_id_string(frame_id)

        return output_dict
