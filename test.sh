env OPENCV_IO_ENABLE_OPENEXR=1
python src/mvsanywhere/test.py --name mvsanywhere_testing \
    --output_base_path  debug \
    --config_file configs/models/mvsanywhere_model.yaml \
    --load_weights_from_checkpoint /mnt/sunqihao/train_logs/exp4/mvsanywhere_training/epoch=02-step=36000-abs_rel=0.0320.ckpt \
    --data_config configs/data/ddad/ddad_default_val.yaml \
    --num_workers 8 \
    --batch_size 1 \
    --gpus 1 \
    --log_dir logs/ \
    --cache_depths