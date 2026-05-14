"""Train or evaluate the BQA model (main entry point)."""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model.FEDCN import BQA
from task_model.DBSR.teacher import Teacher
from trainer import Trainer
from utils import utility

cudnn.benchmark = True


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def main() -> None:
    setup_seed(20)
    args = utility.parse_option()
    exp_dir = utility.create_new_exp_dir(args)
    img_size = args.img_size
    writer = SummaryWriter(exp_dir)
    device = torch.device(f"cuda:{args.cuda_device}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(args.cuda_device)

    train_loader = DataLoader(
        utility.data_loading(args.data, "train", img_size, down_model=args.down_model),
        batch_size=1,
        shuffle=True,
        num_workers=8,
        pin_memory=False,
    )
    val_loader = DataLoader(
        utility.data_loading(args.data, "val", img_size, down_model=args.down_model),
        batch_size=1,
        shuffle=False,
        num_workers=8,
        pin_memory=False,
    )

    teacher_model = None if args.no_teacher else Teacher().to(device)
    bqa_model = BQA(img_size, args).to(device)

    for name, child in bqa_model.named_children():
        if name == "process_one_image":
            for param in child.parameters():
                param.requires_grad = False

    if teacher_model is not None:
        for param in teacher_model.parameters():
            param.requires_grad = False

    checkpoint_path = exp_dir + f"/lr_{args.lr}_epoch_{args.epoch}_.pth"
    optimizer = optim.Adam(bqa_model.parameters(), lr=args.lr, weight_decay=0.0001)
    epoch_start = 0
    step = 0

    if args.use_checkpoint:
        print("loading checkpoint")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        bqa_model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        epoch_start = checkpoint["epoch"]
        step = checkpoint["record"]
    elif args.mode == "test":
        print("loading best checkpoint for testing")
        checkpoint = torch.load(exp_dir + "/best.pth", map_location=device)
        bqa_model.load_state_dict(checkpoint["model_state_dict"])

    trainer = Trainer(
        teacher_model,
        bqa_model,
        train_loader,
        val_loader,
        optimizer,
        writer,
        args.epoch,
        epoch_start,
        step,
        checkpoint_path,
        nn.MSELoss(),
        device=device,
        batch_size=args.batch_size,
        new_exp_dir=exp_dir,
    )
    if args.mode == "test":
        trainer.run_test()
    else:
        trainer.training()


if __name__ == "__main__":
    main()
