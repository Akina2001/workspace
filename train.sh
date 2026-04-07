ROOT_LOG_PATH="/mnt/sunqihao/train_logs/ori_kitti_logs"

rm -rf "$ROOT_LOG_PATH"
mkdir -p "$ROOT_LOG_PATH"

python -u src/mvsanywhere/train.py \
  --log_dir "$ROOT_LOG_PATH" \
  --name mvsanywhere_training \
  --config_file configs/models/mvsanywhere_model.yaml \
  --data_config configs/data/tartanground/tartanground_default_train.yaml:configs/data/mvssynth/mvssynth_default_train.yaml:configs/data/vkitti/vkitti_default_train.yaml:configs/data/tartanair/tartanair_default_train.yaml \
  --val_data_config configs/data/tartanground/tartanground_default_val.yaml:configs/data/mvssynth/mvssynth_default_val.yaml:configs/data/vkitti/vkitti_default_val.yaml:configs/data/tartanair/tartanair_default_val.yaml \
  --lazy_load_weights_from_checkpoint ./weights/mvsanywhere_hero.ckpt \
  > "$ROOT_LOG_PATH/log.txt" 2>&1