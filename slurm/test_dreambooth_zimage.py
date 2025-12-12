from diffsynth.pipelines.z_image import ZImagePipeline, ModelConfig
import torch
import os
class Args:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
from diffusers.training_utils import free_memory
args = Args(
    num_validation_images=4,
    seed=42,
    output_dir="./models/train/Z-Image-Turbo_lora_dreambooth_ostris/epoch0",
    lora_scale=1,
<<<<<<< HEAD
    ckpt_path="/dcs/pg24/u5649209/data/workspace/DiffSynth-Studio/models/train/Z-Image-Turbo_lora_dreambooth_ostris/epoch-0.safetensors"
=======
    ckpt_path="./models/train/Z-Image-Turbo_lora_dreambooth_ostris/epoch-0.safetensors"
>>>>>>> 1fc52d7 (11)
)
pipe = ZImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="transformer/*.safetensors"),
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="text_encoder/*.safetensors"),
        ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="vae/diffusion_pytorch_model.safetensors"),
    ],
    tokenizer_config=ModelConfig(model_id="Tongyi-MAI/Z-Image-Turbo", origin_file_pattern="tokenizer/"),
)
pipe.load_lora(pipe.dit, args.ckpt_path)
prompt = "a dog"
image = pipe(prompt=prompt, seed=42, rand_device="cuda")
image.save("image.jpg")

unique_token = "zwx"
class_token = "dog"
prompt_list = [
# Extra evaluation prompts
# 'a photo of {0} {1}'.format(unique_token, class_token),
'a {0} {1} in the jungle'.format(unique_token, class_token),
'a {0} {1} in the snow'.format(unique_token, class_token),
'a {0} {1} on the beach'.format(unique_token, class_token),
'a {0} {1} on a cobblestone street'.format(unique_token, class_token),
'a {0} {1} on top of pink fabric'.format(unique_token, class_token),
'a {0} {1} on top of a wooden floor'.format(unique_token, class_token),
]
def log_validation(
    pipeline,
    args,
    pipeline_args,
    epoch,
    is_final_validation=False,
    prompt_number = 0,
):

    pipeline = pipeline.to("cuda")


    # with autocast_ctx:

    images = [pipe(prompt=prompt, rand_device="cuda") for _ in range(args.num_validation_images)]
    idx = 0
    for image in images:
        save_path = os.path.join(args.output_dir, "output_scale"+str(args.lora_scale), str(prompt_number))
        if not os.path.exists(save_path):
            os.makedirs(save_path)
        image.save(os.path.join(save_path, str(idx) + '.png'))
        idx+=1
    del pipeline
    free_memory()

    return images
prompt_idx = 0
for validation_prompt in prompt_list:
    pipeline_args = {"prompt": validation_prompt}
    images = log_validation(
        pipeline=pipe,
        args=args,
        pipeline_args=pipeline_args,
        epoch=0,
        is_final_validation=True,
        prompt_number = prompt_idx
    )
    prompt_idx+=1