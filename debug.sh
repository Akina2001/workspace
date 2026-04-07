# python src/mvsanywhere/train.py \
#   --log_dir debug/ \
#   --name mvsanywhere_training \
#   --config_file configs/models/mvsanywhere_model.yaml \
#   --data_config configs/data/mvssynth/mvssynth_default_train.yaml:configs/data/vkitti/vkitti_default_train.yaml:configs/data/tartanair/tartanair_default_train.yaml \
#   --val_data_config configs/data/mvssynth/mvssynth_default_val.yaml:configs/data/vkitti/vkitti_default_val.yaml:configs/data/tartanair/tartanair_default_val.yaml \
#   --batch_size 6 \
#   --val_batch_size 6 \
#   --da_weights_path ./weights/depth_anything_v2_vitb.pth \
#   --gpus 1 
  # --lazy_load_weights_from_checkpoint ./weights/mvsanywhere_hero.ckpt

python src/mvsanywhere/train.py \
  --log_dir debug/ \
  --name mvsanywhere_training \
  --config_file configs/models/mvsanywhere_model.yaml \
  --data_config configs/data/mvssynth/mvssynth_default_train.yaml \
  --val_data_config configs/data/mvssynth/mvssynth_default_val.yaml \
  --gpus 1 \
  --batch_size 1 \
  --val_batch_size 1 \
  --lazy_load_weights_from_checkpoint ./weights/mvsanywhere_hero.ckpt