env OPENCV_IO_ENABLE_OPENEXR=1
python tools/tuple_generator.py --name mvsanywhere_testing \
    --output_base_path  debug/  \
    --config_file configs/models/mvsanywhere_model.yaml \
    --load_weights_from_checkpoint weights/mvsanywhere_hero.ckpt \
    --data_config configs/data/waymo/waymo_default_val.yaml \
    --da_weights_path ./weights/depth_anything_v2_vitb.pth \
    --num_workers 6 \
    --batch_size 1 \
    --gpus 1 
