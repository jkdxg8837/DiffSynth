import os
import subprocess

# This example is tested on 8*A100
# It should be full finetune script for flux
subprocess.run([
    "accelerate", "launch",
    "--config_file", "./examples/flux/model_training/full/accelerate_config_zero2offload.yaml",
    "examples/flux/model_training/train.py",
    "--dataset_base_path", "data/shiba_dataset",
    "--dataset_metadata_path", "data/shiba_dataset/metadata.csv",
    "--max_pixels", "1048576",
    "--dataset_repeat", "21",
    "--model_id_with_origin_paths",
    "black-forest-labs/FLUX.1-dev:flux1-dev.safetensors,black-forest-labs/FLUX.1-dev:text_encoder/model.safetensors,black-forest-labs/FLUX.1-dev:text_encoder_2/*.safetensors,black-forest-labs/FLUX.1-dev:ae.safetensors",
    "--learning_rate", "1e-5",
    "--num_epochs", "1",
    "--remove_prefix_in_ckpt", "pipe.dit.",
    "--output_path", "./models/train/FLUX.1-dev_full",
    "--trainable_models", "dit",
    "--use_gradient_checkpointing",
    "--collect_gradient",
    "--collect_g_keywords",
    "dit.single_blocks",
    "--sampling_strategy", "一坨屎"
])



