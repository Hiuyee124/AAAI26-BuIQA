"""Training and validation loop for BQA."""
from __future__ import annotations

import itertools
import json
import logging
import random
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn import metrics
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from utils import utility


class Trainer:
    def __init__(
        self,
        teacher_model: Optional[nn.Module],
        bqa_model: nn.Module,
        train_data: Any,
        val_data: Any,
        optimizer: torch.optim.Optimizer,
        writer: Any,
        num_epochs: int,
        epoch_start: int,
        step: int,
        checkpoint_path: str,
        mseloss: nn.Module,
        device: torch.device,
        batch_size: int = 8,
        new_exp_dir: str = "",
    ) -> None:
        self.use_teacher = teacher_model is not None
        self.teacher_model = teacher_model
        self.bqa_model = bqa_model
        self.train_data = train_data
        self.val_data = val_data
        self.optimizer = optimizer
        self.writer = writer
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.best = {"pred": 0.0, "acc": 0.0, "macro": 0.0, "micro": 0.0}
        self.best_plcc = -1.0
        self.epoch_start = epoch_start
        self.step = step
        self.checkpoint_path = checkpoint_path
        self.best_path = new_exp_dir
        self.device = device
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode="min", factor=0.1, patience=20)
        self.mseloss = mseloss

    def training(self) -> None:
        for epoch in tqdm(range(self.epoch_start, self.num_epochs + self.epoch_start)):
            logging.basicConfig(
                format="%(asctime)s - %(message)s",
                level=logging.INFO,
                filename=self.best_path + "/test.log",
                filemode="w",
            )
            logging.getLogger().addHandler(logging.NullHandler())
            if self.use_teacher and self.teacher_model is not None:
                self.teacher_model.eval()
            self.bqa_model.train()
            self.run_one_epoch("train", self.train_data, epoch)
            self.scheduler.step(self.running_loss / max(self.list_count, 1))

            self.bqa_model.eval()
            with torch.no_grad():
                self.results = {}
                self.run_one_epoch("val", self.val_data, epoch)

    def run_one_epoch(self, mode: str, data: Any, epoch: int) -> None:
        self.initialize_metrics()
        self.s = 0
        for samples, info in data:
            self.run_one_batch(mode, samples[0], info)
        self.update_and_log_metrics(mode, epoch)

    def run_one_batch(self, mode: str, samples: torch.Tensor, info: Dict[str, Any]) -> None:
        tar = info["score"][0]
        samples, tar = samples.to(self.device), tar.to(self.device)
        name = info["name"][0]
        fea: Optional[torch.Tensor] = None
        if self.use_teacher and self.teacher_model is not None:
            fea = self.teacher_model(name)

        out = self.bqa_model(samples, fea)
        if isinstance(out, tuple):
            pred, l3 = out
            l3_t = torch.as_tensor(l3, device=self.device, dtype=pred.dtype)
        else:
            pred = out
            l3_t = torch.zeros((), device=self.device, dtype=pred.dtype)

        l2 = self.custom_loss(tar, pred)
        loss = l2 + l3_t
        pair_acc = self.pairwise(pred, tar)
        self.running_loss += float(loss.item())
        self.loss = self.loss + loss
        self.list_count += 1
        self.s += 1

        if mode == "val":
            plcc_, srocc_, rmse_, krocc_ = utility.metric(pred, tar)
            self.list_metric_ = list(
                map(lambda x, y: x + y, self.list_metric_, [plcc_, srocc_, rmse_, krocc_])
            )
            logging.info("output:%s", pred)
            logging.info("target:%s", tar)
            logging.info("PLCC:%s,SROCC:%s,pair_acc:%s", plcc_, srocc_, pair_acc)
            self.results[info["name"][0]] = {
                "pred": pred.tolist(),
                "target": tar.tolist(),
                "PLCC": plcc_,
                "SROCC": srocc_,
                "pair_acc": pair_acc,
            }

        if mode == "train" and self.s >= self.batch_size:
            self.s = 0
            self.step += 1
            self.writer.add_scalar(f"step/loss_{mode}", float(self.loss.detach().cpu()), self.step)
            self.loss.requires_grad_(True)
            self.loss.backward()
            torch.nn.utils.clip_grad_norm_(self.bqa_model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.loss = torch.zeros((), device=self.device)
            self.optimizer.zero_grad()

    def run_test(self) -> None:
        self.initialize_metrics()
        self.plcc: Dict[Any, Any] = {}
        self.bqa_model.eval()
        self.results = {}
        with torch.no_grad():
            for samples, info in tqdm(self.val_data, desc="Processing test data"):
                self.run_one_batch("val", samples[0], info)
        for k in self.plcc:
            print(k, sum(self.plcc[k]) / len(self.plcc[k]))
        with open(self.best_path + "/result.json", "w", encoding="utf-8") as file:
            json.dump(self.results, file, indent=2)

    def plcc_loss(self, y_pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        sigma_hat, m_hat = torch.std_mean(y_pred, unbiased=False)
        y_pred_n = (y_pred - m_hat) / (sigma_hat + 1e-8)
        sigma, m = torch.std_mean(y, unbiased=False)
        y_n = (y - m) / (sigma + 1e-8)
        loss0 = torch.nn.functional.mse_loss(y_pred_n.float(), y_n.float()) / 4
        rho = torch.mean(y_pred_n * y_n).float()
        loss1 = torch.nn.functional.mse_loss(rho * y_pred_n.float(), y_n.float()) / 4
        return ((loss0 + loss1) / 2).float()

    def group_pairwise(self, pred: torch.Tensor, target: torch.Tensor, group: Any) -> float:
        p = []
        t = []
        for i in range(len(group) - 1):
            for j in range(i + 1, len(group)):
                combinations = list(itertools.product(group[i], group[j]))
                for ids in combinations:
                    p.append(1 if pred[ids[0]] > pred[ids[1]] else 0)
                    t.append(1 if target[ids[0]] > target[ids[1]] else 0)
        a = metrics.accuracy_score(t, p)
        b = metrics.f1_score(t, p, average="micro")
        c = metrics.f1_score(t, p, average="macro")
        d = metrics.precision_score(t, p, zero_division=1)
        e = metrics.recall_score(t, p, zero_division=1)
        self.pair_metric = list(map(lambda x, y: x + y, self.pair_metric, [a, b, c, e, d]))
        self.pair_count += 1
        correct = torch.eq(torch.tensor(p), torch.tensor(t)).sum().double().item()
        self.running_correct += correct
        self.running_total += len(p)
        return float(a)

    def pairwise(self, pred: torch.Tensor, target: torch.Tensor) -> float:
        p = []
        t = []
        for ids in itertools.combinations(range(len(target)), 2):
            p.append(1 if pred[ids[0]] > pred[ids[1]] else 0)
            t.append(1 if target[ids[0]] > target[ids[1]] else 0)
        a = metrics.accuracy_score(t, p)
        b = metrics.f1_score(t, p, average="micro")
        c = metrics.f1_score(t, p, average="macro")
        d = metrics.precision_score(t, p, zero_division=1)
        e = metrics.recall_score(t, p, zero_division=1)
        self.pair_metric = list(map(lambda x, y: x + y, self.pair_metric, [a, b, c, e, d]))
        self.pair_count += 1
        correct = torch.eq(torch.tensor(p), torch.tensor(t)).sum().double().item()
        self.running_correct += correct
        self.running_total += len(p)
        return float(a)

    def custom_loss(self, score: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
        loss = torch.zeros((1), dtype=output.dtype, device=output.device)
        num = 0
        for a, b in itertools.combinations(range(len(output)), 2):
            if abs(score[a] - score[b]) > 0.2:
                dis = (score[b] - score[a]) / abs((score[b] - score[a]))
                l1 = ((output[b] - output[a]) - 10 * (score[b] - score[a])) * dis
                loss = loss + torch.relu(-l1) + 0.0001
                num += 1
        if num == 0:
            return loss + 1e-3
        return loss / num

    def smooth_pairwise_loss(self, scores: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        num = 0
        for i, j in itertools.combinations(range(len(scores)), 2):
            if abs(scores[i] - scores[j]) < 0.2:
                continue
            s_ij = torch.sign(scores[i] - scores[j])
            o_ij = outputs[i] - outputs[j]
            loss = loss + torch.log(1 + torch.exp(-s_ij * o_ij))
            num += 1
        if num == 0:
            return torch.tensor(0.0, device=outputs.device)
        return loss / num

    def group_custom_loss(self, score: torch.Tensor, output: torch.Tensor, group: Any) -> torch.Tensor:
        loss = torch.zeros((1), dtype=output.dtype, device=output.device)
        p1 = random.randint(0, 3)
        a = group[p1][random.randint(0, len(group[p1]) - 1)]
        num = 0
        for i in range(len(group)):
            if i == p1:
                continue
            loss_i = torch.zeros_like(loss)
            for b in group[i]:
                if abs((score[a] - score[b])) < 0.2:
                    continue
                dis = (score[b] - score[a]) / abs((score[b] - score[a]))
                l1 = ((output[a] - output[b]) - ((score[a] - score[b]))) * dis
                if torch.isnan(l1):
                    continue
                loss_i = loss_i + torch.relu(l1) + 0.0001
                num += 1
            loss = loss + loss_i
        return loss / max(num, 1)

    def initialize_metrics(self) -> None:
        self.running_loss = 0.0
        self.running_correct = 0
        self.running_total = 0
        self.list_count = 0
        self.pair_count = 0
        self.pair_metric = [0, 0, 0, 0, 0]
        self.loss = torch.zeros((), device=self.device)
        self.t = [0, 0, 0]
        self.current_batch_size = 0
        self.s = 0
        self.list_metric_ = [0, 0, 0, 0]

    def update_and_log_metrics(self, mode: str, epoch: int) -> None:
        loss = self.running_loss / max(self.list_count, 1)
        self.accuracy = 100 * self.running_correct / max(self.running_total, 1)
        self.pair_metric = [i / max(self.pair_count, 1) for i in self.pair_metric]
        self.list_metric_ = [i / max(self.list_count, 1) for i in self.list_metric_]
        self.writer.add_scalar(f"scalar/loss_{mode}", loss, epoch)
        self.writer.add_scalar(f"scalar/accuracy_{mode}", self.accuracy, epoch)
        self.writer.add_scalar(f"scalar/acc_{mode}", self.pair_metric[0], epoch)
        self.writer.add_scalar(f"scalar/micro_{mode}", self.pair_metric[1], epoch)
        self.writer.add_scalar(f"scalar/macro_{mode}", self.pair_metric[2], epoch)

        if mode != "train":
            self.writer.add_scalar(f"scalar/PLCC0_{mode}", self.list_metric_[0], epoch)
            self.writer.add_scalar(f"scalar/SROCC0_{mode}", self.list_metric_[1], epoch)
            self.writer.add_scalar(f"scalar/KROCC0_{mode}", self.list_metric_[3], epoch)

        if mode == "val" and self.best_plcc < self.list_metric_[0]:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.bqa_model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "loss": loss,
                    "record": self.step,
                },
                self.best_path + "/best.pth",
            )
            self.best_plcc = self.list_metric_[0]
            with open(self.best_path + "/result.json", "w", encoding="utf-8") as file:
                json.dump(self.results, file, indent=2)
