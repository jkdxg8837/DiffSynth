import os, torch
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger


import os
import torch
from tqdm import tqdm
from accelerate import Accelerator
captured_grads = {}
def save_grad_hook(name):
    def hook(grad):
        # 注意：在 DeepSpeed 下，这个 grad tensor 只在这一瞬间有效
        # 必须立刻 detach 并移到 CPU，否则会被释放或导致显存泄漏
        if grad is not None:
            captured_grads[name] = grad.detach().cpu().clone()
            # print(f"Captured grad for {name} with shape {grad.shape}")
    return hook

    return record_gradient_hook
def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        collect_gradient = args.collect_gradient
        fixed_output = args.fixed_output
    
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    # Only let parameters whose name contains any of the keywords require gradients
    
    if collect_gradient:

        dit_keywords = [args.collect_g_keywords]
        # dit_keywords = ["dit.single_blocks"]
        for name, param in model.named_parameters():
            # Also need weights to. be included in name
            weights_keywords = ["weight"]
            is_dit = any(k in name for k in dit_keywords)
            is_weight = any(k in name for k in weights_keywords)
            param.requires_grad = is_dit and is_weight
            if is_dit and is_weight:
                print(name)
                pass
            # print(name)
            if not is_dit and param.grad is not None:
                param.grad = None
        print(1)
        for name, param in model.named_parameters():
            if param.requires_grad:
                param.register_hook(save_grad_hook(name))
        # Ensure the optimizer only contains parameters that require gradients
        new_param_groups = []
        for group in optimizer.param_groups:
            params = [p for p in group["params"] if getattr(p, "requires_grad", True)]
            if not params:
                continue
            new_group = {k: v for k, v in group.items() if k != "params"}
            new_group["params"] = params
            new_param_groups.append(new_group)
        optimizer.param_groups = new_param_groups
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    
    # ================= 初始化累积变量 =================
    # running_grads 存储梯度均值，grad_count 存储步数
    running_grads = {}
    grad_count = 0 
    
    # 定义 DiT 相关的关键词，用于过滤参数名
    # 如果你的 DiT 参数名里不包含这些，请根据实际情况修改（例如 "model.diffusion_model" 等）

    
    grad_save_dir = f"./models/fixed/high_t/gradients_shiba_{args.collect_g_keywords}"
    if collect_gradient:
        os.makedirs(grad_save_dir, exist_ok=True)

    global_step = 0
    print("Start Training Loop (Gradient Collection Mode)......")

    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                # Save data dict to local
            
                # --- 前向传播 ---
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                
                # 每次 backward 前清空暂存区，确保是当前 step 的梯度
                captured_grads.clear()
                
                # --- 反向传播 ---
                # 此时 Hook 会自动触发，将梯度写入 captured_grads
                accelerator.backward(loss) 
                accelerator.log({"loss": loss.item()}, step=global_step)

                # --- 收集逻辑 (不需要 else，与训练并行) ---
                if collect_gradient:
                    if len(captured_grads) > 0:
                        grad_count += 1
                        for name, current_grad in captured_grads.items():
                            # Welford 在线均值更新
                            if name not in running_grads:
                                running_grads[name] = current_grad
                            else:
                                running_grads[name] += (current_grad - running_grads[name]) / grad_count
                        
                        # 保存
                        if (global_step + 1) % 10 == 0:
                            save_path = os.path.join(grad_save_dir, f"dit_mean_grads_step_{global_step+1}.pt")
                            torch.save(running_grads, save_path)
                            print(f"Saved gradients to {save_path}")
                    else:
                        print("Warning: No gradients captured! Check dit_keywords.")

                # --- 参数更新 ---
                if fixed_output:
                    pass
                elif collect_gradient:
                    pass
                else:
                    optimizer.step()
                    model_logger.on_step_end(accelerator, model, save_steps=True)
                    scheduler.step()
                global_step += 1

        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
            
    model_logger.on_training_end(accelerator, model, save_steps)


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers
        
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    model, dataloader = accelerator.prepare(model, dataloader)
    
    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)
