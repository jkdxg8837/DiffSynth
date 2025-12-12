import os, torch
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger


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
    
    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=True, collate_fn=lambda x: x[0], num_workers=num_workers)
    
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                if collect_gradient:
                    if global_step == 0:     
                        # 定义保存路径
                        grad_save_dir = os.path.join(args.output_path, "gradients")
                        os.makedirs(grad_save_dir, exist_ok=True)
                        
                        grads_to_save = {}
                        
                        # 遍历模型参数
                        # model可能被accelerator包裹，所以使用 accelerator.unwrap_model(model) 比较稳妥
                        unwrapped_model = accelerator.unwrap_model(model)
                        
                        for name, param in unwrapped_model.named_parameters():
                            # 1. 确保该参数有梯度 (requires_grad=True 且已经计算过 backward)
                            # 2. 过滤：只保存 LoRA 相关的梯度 (或者你可以去掉这个条件保存所有)
                            if param.grad is not None and "lora" in name:
                                #以此节省显存：必须 .detach() 并转到 .cpu()
                                grads_to_save[name] = param.grad.detach().cpu().clone()
                                
                        # 保存为 .pt 文件
                        save_filename = os.path.join(grad_save_dir, f"grads_step_{global_step}.pt")
                        torch.save(grads_to_save, save_filename)
                        print(f"Saved gradients to {save_filename}")
                optimizer.step()
                model_logger.on_step_end(accelerator, model, save_steps)
                scheduler.step()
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
