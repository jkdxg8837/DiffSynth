import os
import subprocess

for gamma in [16]:
    subprocess.run([
        "accelerate", "launch",
        "train_flux.py",
        "--dataset_base_path", "data/shiba_dataset",
        "--dataset_metadata_path", "data/shiba_dataset/metadata.csv",
        "--max_pixels", "1048576",
        "--dataset_repeat", "25",
        "--model_id_with_origin_paths",
        "black-forest-labs/FLUX.1-dev:flux1-dev.safetensors,black-forest-labs/FLUX.1-dev:text_encoder/model.safetensors,black-forest-labs/FLUX.1-dev:text_encoder_2/*.safetensors,black-forest-labs/FLUX.1-dev:ae.safetensors",
        "--learning_rate", "1e-4",
        "--num_epochs", "5",
        "--remove_prefix_in_ckpt", "pipe.dit.",
        "--output_path", f"./models_temp/fixed/high_t_shiba_FLUX.1-dev_lora_reinit_{gamma}",
        "--lora_base_model", "dit",
        "--lora_target_modules",
        # "a_to_qkv,b_to_qkv,ff_a.0,ff_a.2,ff_b.0,ff_b.2,a_to_out,b_to_out,proj_out,norm.linear,norm1_a.linear,norm1_b.linear,to_qkv_mlp",
        "a_to_qkv,b_to_qkv,ff_a.0,ff_a.2,ff_b.0,ff_b.2,a_to_out,b_to_out,proj_out,to_qkv_mlp",
        "--lora_rank", "32",
        "--align_to_opensource_format",
        "--use_gradient_checkpointing",
        "--preset_lora_model", "dit",
        "--preset_lora_path",
        f"/dcs/pg24/u5649209/data/workspace/DiffSynth-Studio/models/fixed/reinit/shiba_reinit_weights_{gamma}.safetensors",
        "--fixed_output",
        "--sampling_strategy", "a piece of"
    ])
    # subprocess.run([
    #     "python", "slurm/test_dreambooth_flux.py",
    #     "--ckpt_path", f"./models/train/shiba_FLUX.1-dev_lora_reinit_{gamma}/epoch-1.safetensors",
    # ])
    # subprocess.run([
    #     "python", "slurm/test_dreambooth_flux.py",
    #     "--ckpt_path", f"./models/train/shiba_FLUX.1-dev_lora_reinit_{gamma}/step-1.safetensors",
    # ])
    # subprocess.run([
    #     "python", "slurm/test_dreambooth_flux.py",
    #     "--ckpt_path", f"./models/train/shiba_FLUX.1-dev_lora_reinit_{gamma}/step-5.safetensors",
    # ])
    # subprocess.run([
    #     "python", "slurm/test_dreambooth_flux.py",
    #     "--ckpt_path", f"./models/train/shiba_FLUX.1-dev_lora_reinit_{gamma}/step-10.safetensors",
    # ])
    # subprocess.run([
    #     "python", "slurm/test_dreambooth_flux.py",
    #     "--ckpt_path", f"./models/train/shiba_FLUX.1-dev_lora_reinit_{gamma}/epoch-0.safetensors",
    # ])

# # Eval from args.output_path epoch-0.safetensors, epoch-2.safetensors, epoch-4.safetensors
    

# subprocess.run([
#     "python", "slurm/test_dreambooth_flux.py",
#     "--ckpt_path", f"{args.output_path}/epoch-4.safetensors",
# ])
    
# subprocess.run([
#     "python", "slurm/test_dreambooth_flux.py",
#     "--ckpt_path", f"{args.output_path}/epoch-10.safetensors",
# ])
    
# subprocess.run([
#     "python", "slurm/test_dreambooth_flux.py",
#     "--ckpt_path", f"{args.output_path}/epoch-14.safetensors",
# ])
    