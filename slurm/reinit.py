# Load gradient files
import os
import torch
gamma = 16
lora_r = 32
gradient_dict = {}
double_blocks_gradient_files_path = "/dcs/pg24/u5649209/data/workspace/DiffSynth-Studio/models/fixed/high_t/gradients_shiba_dit.blocks/dit_mean_grads_step_50.pt"
double_gradient_dict = torch.load(double_blocks_gradient_files_path)
single_blocks_gradient_files_path = "/dcs/pg24/u5649209/data/workspace/DiffSynth-Studio/models/fixed/high_t/gradients_shiba_dit.single_blocks/dit_mean_grads_step_10.pt"
single_gradient_dict = torch.load(single_blocks_gradient_files_path)
# load and merge, if weight in keys
for key in double_gradient_dict.keys():
    if "weight" not in key:
        continue
    gradient_dict[key] = double_gradient_dict[key]
for key in single_gradient_dict.keys():
    if "weight" not in key:
        continue
    gradient_dict[key] = single_gradient_dict[key]


# from safetensors.torch import load_file
# # Load lora model using .safetensors files
# lora_model_path = "/home/u5649209/workspace/DiffSynth-Studio/models/train/db_FLUX.1-dev_lora/epoch-0.safetensors"
# lora_model = load_file(lora_model_path)

# for key in lora_model.keys():
#     print(key)
flux_conversion_map = {
    # -------------------------------------------------
    # 1. Double Blocks (通常对应 model.blocks)
    # 逻辑：a -> img (图像流), b -> txt (文本流)
    # -------------------------------------------------
    "double_blocks": {
        # AdaLN Modulation
        "norm1_a.linear": "img_mod_lin",
        "norm1_b.linear": "txt_mod_lin",
        
        # Attention: Image Stream
        "a_to_qkv": "img_attn_qkv",
        "a_to_out": "img_attn_proj",
        
        # Attention: Text Stream
        "b_to_qkv": "txt_attn_qkv",
        "b_to_out": "txt_attn_proj",
        
        # MLP: Image Stream
        "ff_a.0": "img_mlp_0",  # 第一层 (fc1)
        "ff_a.2": "img_mlp_2",  # 第二层 (fc2)
        
        # MLP: Text Stream
        "ff_b.0": "txt_mlp_0",
        "ff_b.2": "txt_mlp_2",
    },

    # -------------------------------------------------
    # 2. Single Blocks (通常对应 model.single_blocks)
    # 逻辑：Flux 特有的并行结构
    # -------------------------------------------------
    "single_blocks": {
        # AdaLN Modulation
        "norm.linear": "modulation_lin",
        
        # 融合层 (QKV + MLP 输入)
        "to_qkv_mlp": "linear1",
        
        # 输出层 (Output Projection)
        "proj_out": "linear2",
    }
}

def convert_key(key, conversion_map):
    """
    示例输入 key: "model.blocks.0.ff_a.0.weight"
    示例输出 key: "lora_unet_double_blocks_0_img_mlp_0.weight"
    """
    # 1. 确定是 Double 还是 Single Block
    # replace pip.dit. to lora_unet_
    key = key.replace("pipe.dit.", "lora_unet_")
    if "single_blocks" in key:
        block_type = "single_blocks"
        sub_map = conversion_map["single_blocks"]
    elif "blocks" in key: # DiffSynth 通常直接叫 blocks，对应 Kohya 的 double_blocks
        block_type = "double_blocks" 
        sub_map = conversion_map["double_blocks"]
    else:
        return key # 不在转换范围内

    # 2. 遍历字典进行替换
    new_key = key
    
    # 替换模块后缀 (例如 ff_a.0 -> img_mlp_0)
    for source_suffix, target_suffix in sub_map.items():
        if key.endswith(source_suffix) or f"{source_suffix}." in key:
            # 这里需要根据你的具体 key 结构做字符串替换
            # 下面是一个简单的替换示例
            new_key = new_key.replace(source_suffix, target_suffix)
            break
            
    # 3. 修正 Block 前缀 (blocks -> double_blocks)
    if block_type == "double_blocks" and "double_blocks" not in new_key:
        new_key = new_key.replace("blocks", "double_blocks")
        
    # 4. 确保分隔符规范 (点号换下划线，保留最后的 .weight 或 .alpha)
    # 注意：这一步通常要把 .weight 先摘出来，处理完中间的再拼回去
    new_key = new_key.replace(".", "_")
    # replace "_weight" to .lora_down
    lora_down_key = new_key.replace("_weight", ".lora_down")+".weight"
    lora_up_key = new_key.replace("_weight", ".lora_up")+".weight"
    lora_alpha_key = new_key.replace("_weight", ".alpha")
    return lora_down_key, lora_up_key, lora_alpha_key
# Convert back lora keys into raw flux keys
reverse_flux_conversion_map = {
    # -------------------------------------------------
    # 1. Double Blocks (通常对应 model.blocks)
    # 逻辑：a -> img (图像流), b -> txt (文本流)
    # -------------------------------------------------
    "double_blocks": {
        # AdaLN Modulation
        "img_mod_lin": "norm1_a.linear",
        "txt_mod_lin": "norm1_b.linear",

        # Attention: Image Stream
        "img_attn_qkv": "a_to_qkv",
        "img_attn_proj": "a_to_out",

        # Attention: Text Stream
        "txt_attn_qkv": "b_to_qkv",
        "txt_attn_proj": "b_to_out",

        # MLP: Image Stream
        "img_mlp_0": "ff_a.0",  # 第一层 (fc1)
        "img_mlp_2": "ff_a.2",  # 第二层 (fc2)

        # MLP: Text Stream
        "txt_mlp_0": "ff_b.0",
        "txt_mlp_2": "ff_b.2",
    },

    # -------------------------------------------------
    # 2. Single Blocks (通常对应 model.single_blocks)
    # 逻辑：Flux 特有的并行结构
    # -------------------------------------------------
    "single_blocks": {
        # AdaLN Modulation
        "modulation_lin": "norm.linear",
        
        # 融合层 (QKV + MLP 输入)
        "linear1": "to_qkv_mlp",
        
        # 输出层 (Output Projection)
        "linear2": "proj_out",
    }
}
def convert_key_reverse(key, conversion_map):
    """
    示例输入 key: "lora_unet_double_blocks_0_img_mlp_0.weight"
    示例输出 key: "model.blocks.0.ff_a.0.weight"
    """
    # 1. 确定是 Double 还是 Single Block
    # replace lora_unet_ to pipe.dit.
    key = key.replace("lora_unet_", "pipe.dit.")
    if "single_blocks" in key:
        block_type = "single_blocks"
        sub_map = conversion_map["single_blocks"]
    elif "double_blocks" in key:
        block_type = "double_blocks" 
        sub_map = conversion_map["double_blocks"]
    else:
        return key # 不在转换范围内

    # 2. 遍历字典进行替换
    new_key = key
    
    # 替换模块后缀 (例如 img_mlp_0 -> ff_a.0)
    for target_suffix, source_suffix in sub_map.items():
        if key.endswith(target_suffix) or f"{target_suffix}_" in key:
            # 这里需要根据你的具体 key 结构做字符串替换
            # 下面是一个简单的替换示例
            new_key = new_key.replace(target_suffix, source_suffix)
            break
            
    # 3. 修正 Block 前缀 (double_blocks -> blocks)
    if block_type == "double_blocks" and "blocks" not in new_key:
        new_key = new_key.replace("double_blocks", "blocks")
        
    # 4. 确保分隔符规范 (下划线换点号，保留最后的 .weight 或 .alpha)
    # 注意：这一步通常要把 .weight 先摘出来，处理完中间的再拼回去
    new_key = new_key.replace("_", ".")
    return new_key


reinit_weights = {}
for key in gradient_dict.keys():
    if "weight" not in key:
        continue
    if "norm" in key:
        continue
    lora_down_key, lora_up_key, lora_alpha_key = convert_key(key, flux_conversion_map)
    grads = gradient_dict[key]
    grads = -grads.cuda().float()
    # if grads only have 1 dimension, skip this key
    if grads.dim() == 1:
        print(key)
        continue

    # grads = grads * (m**0.5)
    U, S, V = torch.linalg.svd(grads)
    # print(grads.numel()**0.5)
    rank = (S > 1e-5).sum().item()

    # B = U[:, :lora_r] @ torch.diag(torch.sqrt(S[:lora_r])) / torch.sqrt(S[0])
    # A = torch.diag(torch.sqrt(S[:lora_r])) @ V[:lora_r, :] / torch.sqrt(S[0])
    B = U[:, :lora_r] @ torch.diag(torch.sqrt(S[:lora_r])) / torch.sqrt(S[0]).to(torch.bfloat16)
    A = torch.diag(torch.sqrt(S[:lora_r])) @ V[:lora_r, :] / torch.sqrt(S[0]).to(torch.bfloat16)
    # Convert A, B into bf16

    # B = U[:, :lora_r] @ torch.diag(torch.sqrt(S[:lora_r]))
    # A = torch.diag(torch.sqrt(S[:lora_r])) @ V[:lora_r, :]
    if torch.isnan(A).any() or torch.isnan(B).any():
        print(f"SVD initialization resulted in NaN for {key}. Skipping initialization.")
        break
    B = B / gamma**0.5
    A = A / gamma**0.5
    print(lora_down_key)
    print(lora_up_key)
    reinit_weights[lora_up_key] = B.to(torch.bfloat16)
    reinit_weights[lora_down_key] = A.to(torch.bfloat16)
    reinit_weights[lora_alpha_key] = torch.tensor(lora_r)
# save as a safetensors file
# Save in bf16 format
import safetensors.torch
safetensors.torch.save_file(reinit_weights, f"/dcs/pg24/u5649209/data/workspace/DiffSynth-Studio/models_temp/fixed/high_t/reinit/shiba_reinit_weights_{gamma}.safetensors")