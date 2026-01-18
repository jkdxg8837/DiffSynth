import os
import subprocess
cmd = [
    "accelerate", "launch",
    "examples/flux/model_training/train.py",
    "--dataset_base_path", "data/example_image_dataset",
    "--dataset_metadata_path", "data/example_image_dataset/metadata_attrictrl.csv",
    "--data_file_keys", "image",
    "--max_pixels", "1048576",
    "--dataset_repeat", "100",
    "--model_id_with_origin_paths",
    "black-forest-labs/FLUX.1-dev:flux1-dev.safetensors,black-forest-labs/FLUX.1-dev:text_encoder/model.safetensors,black-forest-labs/FLUX.1-dev:text_encoder_2/*.safetensors,black-forest-labs/FLUX.1-dev:ae.safetensors,DiffSynth-Studio/AttriCtrl-FLUX.1-Dev:models/brightness.safetensors",
    "--learning_rate", "1e-4",
    "--num_epochs", "5",
    "--remove_prefix_in_ckpt", "pipe.dit.",
    "--output_path", "./models_temp/train/FLUX.1-dev-AttriCtrl_lora",
    "--lora_base_model", "dit",
    "--lora_target_modules",
    "a_to_qkv,b_to_qkv,ff_a.0,ff_a.2,ff_b.0,ff_b.2,a_to_out,b_to_out,proj_out,norm.linear,norm1_a.linear,norm1_b.linear,to_qkv_mlp",
    "--lora_rank", "32",
    "--extra_inputs", "value_controller_inputs",
    "--align_to_opensource_format",
    "--use_gradient_checkpointing",
]

subprocess.run(cmd)





# Eval from args.output_path epoch-0.safetensors, epoch-2.safetensors, epoch-4.safetensors
# subprocess.run([
#     "python", "slurm/test_dreambooth_flux.py",
#     "--ckpt_path", f"./models/train/fixed_shiba_FLUX.1-dev_base_wo_norm/step-1.safetensors",
# ])
# subprocess.run([
#     "python", "slurm/test_dreambooth_flux.py",
#     "--ckpt_path", f"./models/train/fixed_shiba_FLUX.1-dev_base_wo_norm/step-10.safetensors",
# ])
# subprocess.run([
#     "python", "slurm/test_dreambooth_flux.py",
#     "--ckpt_path", f"./models/train/fixed_shiba_FLUX.1-dev_base_wo_norm/epoch-0.safetensors",
# ])



