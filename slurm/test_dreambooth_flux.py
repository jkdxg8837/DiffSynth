from diffsynth.pipelines.flux_image import FluxImagePipeline, ModelConfig
import torch
import os

# Get args from command inputs
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt_path", type=str, required=False, default="./models/train/default.safetensors")
parser.add_argument("--num_validation_images", type=int, default=4)
parser.add_argument("--lora_scale", type=float, default=1.0)
parser.add_argument("--output_dir", type=str, default="./validation_outputs/")
args = parser.parse_args()
ckpt_path = args.ckpt_path
args.output_dir = ckpt_path[:-len(".safetensors")]+"/"

pipe = FluxImagePipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="flux1-dev.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="text_encoder/model.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="text_encoder_2/*.safetensors"),
        ModelConfig(model_id="black-forest-labs/FLUX.1-dev", origin_file_pattern="ae.safetensors"),
    ],
)
pipe.load_lora(pipe.dit, args.ckpt_path)
prompt = "a dog"
image = pipe(prompt=prompt, seed=42, rand_device="cuda", embedded_guidance=1.0)
image.save("image.jpg")

unique_token = "zwx"
class_token = "dog"
prompt_list = [
# Extra evaluation prompts
# 'a photo of {0} {1}'.format(unique_token, class_token),
'{1},{0} {1}, sitting, in the jungle'.format(unique_token, class_token),
'{1},{0} {1}, sitting, in the snow'.format(unique_token, class_token),
'{1},{0} {1}, standing, on the beach'.format(unique_token, class_token),
'{1},{0} {1}, sitting, on a cobblestone street'.format(unique_token, class_token),
'{1},{0} {1}, sitting, on top of pink fabric'.format(unique_token, class_token),
'{1},{0} {1}, sitting, on top of a wooden floor'.format(unique_token, class_token),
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