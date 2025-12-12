import os
import subprocess


subprocess.run([
    "accelerate", "launch",
<<<<<<< HEAD
    "examples/z_image/model_training/train.py",
    "--dataset_base_path", "data/dreambooth_dataset",
    "--dataset_metadata_path", "data/dreambooth_dataset/metadata.csv",
    "--max_pixels", "1048576",
    "--dataset_repeat", "50",
=======
    "/home/j/jiayang_gu/workspace/DiffSynth-Studio/examples/z_image/model_training/train.py",
    "--dataset_base_path", "data/dreambooth_dataset",
    "--dataset_metadata_path", "data/dreambooth_dataset/metadata.csv",
    "--max_pixels", "1048576",
    "--dataset_repeat", "10",
>>>>>>> 1fc52d7 (11)
    "--model_id_with_origin_paths", "Tongyi-MAI/Z-Image-Turbo:transformer-lora/*.safetensors,Tongyi-MAI/Z-Image-Turbo:text_encoder/*.safetensors,Tongyi-MAI/Z-Image-Turbo:vae/diffusion_pytorch_model.safetensors",
    "--learning_rate", "1e-4",
    "--num_epochs", "5",
    "--remove_prefix_in_ckpt", "pipe.dit.",
    "--output_path", "./models/train/Z-Image-Turbo_lora_dreambooth_ostris_zwx",
    "--lora_base_model", "dit",
    "--lora_target_modules", "to_q,to_k,to_v,to_out.0,w1,w2,w3",
    "--lora_rank", "32",
    "--use_gradient_checkpointing",
    "--dataset_num_workers", "8"
])






