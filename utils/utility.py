"""Dataset loading, metrics, and experiment utilities for BQA."""
from __future__ import annotations

import argparse
import itertools
import os
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from scipy.optimize import minimize

from data.BurstSR import BurstSRDataset
from data.HDR import HDRDataset
from data.photoTraige import PhotoTraigeDataset
from data.SPAQ import SPAQDataset
from data.Zurich import ZurichDataset


def str2bool(v: str | bool) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("yes", "true", "t", "1", "on")


# Dataset registry keys (CLI --data)
DATASET_NAMES = ("PhotoTraige", "SPAQ", "Zrch", "BurstSR", "HDR")
# Annotation subfolder names under ann/<dataset>/result_<down_model>.json
# (must match JSON files shipped under ann/)
ANN_DOWNSTREAM_NAMES = ("BSRT", "EBSR", "BurstSR", "BSR", "BDN", "HDR", "DDN")


def _data_root() -> str:
    """Root directory containing all BQA datasets (override with env BQA_DATA_ROOT)."""
    return os.environ.get(
        "BQA_DATA_ROOT",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"),
    )


def parse_option() -> argparse.Namespace:
    parser = argparse.ArgumentParser("BQA: burst image quality assessment", add_help=True)
    parser.add_argument("--opts", default=None, nargs="+", help="Optional key-value overrides (reserved).")
    parser.add_argument("--model", default="swin", type=str, choices=("swin", "res", "vgg", "res18"), help="Backbone for per-frame features.")
    parser.add_argument(
        "--down_model",
        default="EBSR",
        type=str,
        help=f"Which downstream model annotations to use (one of {ANN_DOWNSTREAM_NAMES}).",
    )
    parser.add_argument("--batch_size", default=4, type=int, help="Gradient accumulation batch size (pairs per optimizer step).")
    parser.add_argument("--B", type=str2bool, default=True, help="Use prompt branch (student encoder + fusion).")
    parser.add_argument("--D", type=str2bool, default=True, help="Use soft gating fusion over multi-scale features.")
    parser.add_argument("--E", type=str2bool, default=True, help="Reserved / adapter (currently unused in model).")
    parser.add_argument("--data", default="Zrch", type=str, choices=DATASET_NAMES, help="Dataset name.")
    parser.add_argument("--use_checkpoint", action="store_true", help="Resume from checkpoint in the experiment directory.")
    parser.add_argument("--use_pretrained", action="store_true", help="Reserved for future pretrained BQA weights.")
    parser.add_argument("--L2", action="store_true", help="Reserved.")
    parser.add_argument("--eval", action="store_true", help="Alias for evaluation-only (same as --mode test).")
    parser.add_argument("--mode", default="train", type=str, choices=("train", "val", "test"), help="train | val | test")
    parser.add_argument("--epoch", default=200, type=int, help="Number of training epochs.")
    parser.add_argument("--cuda_device", default=0, type=int, help="CUDA device index.")
    parser.add_argument("--window_size", default=8, type=int)
    parser.add_argument("--img_size", default=256, type=int)
    parser.add_argument("--img_range", default=1.0, type=float)
    parser.add_argument("--embed_dim", default=96, type=int)
    parser.add_argument("--patch_size", default=4, type=int)
    parser.add_argument("--mlp_ratio", default=4, type=int)
    parser.add_argument("--drop_path_rate", default=0.3, type=float)
    parser.add_argument("--lr", default=0.001, type=float)
    parser.add_argument("--exp", default=-1, type=int, help="Experiment id under log_dir, or -1 for auto-increment.")
    parser.add_argument(
        "--log_root",
        default="outputs",
        type=str,
        help="Root directory for TensorBoard logs and checkpoints.",
    )
    parser.add_argument(
        "--no_teacher",
        action="store_true",
        help="Do not load the DBSR teacher (distillation term disabled when teacher features are unavailable).",
    )
    args, _ = parser.parse_known_args()
    if args.eval:
        args.mode = "test"
    return args


def data_loading(
    data: str,
    mode: str,
    img_size: int,
    down_model: str,
    num: int = 20,
) -> torch.utils.data.Dataset:
    root = _data_root()
    if data == "PhotoTraige":
        json_path = os.path.join("ann", "Photo-Traige.json")
        data_path = os.path.join(root, "Photo-Traige")
        return PhotoTraigeDataset(data_path, json_path, split=mode, num=num, target_size=img_size)
    if data == "HDR":
        json_path = os.path.join("ann", data, f"result_{down_model}.json")
        data_path = os.path.join(root, "HDR")
        return HDRDataset(data_path, json_path, split=mode, num=num, target_size=img_size)
    if data == "BurstSR":
        json_path = os.path.join("ann", data, f"result_{down_model}.json")
        data_path = os.path.join(root, "BurstSR")
        return BurstSRDataset(data_path, json_path, split=mode, num=num, target_size=img_size)
    if data == "SPAQ":
        json_path = os.path.join("ann","SPAQ.json")
        data_path = os.path.join(root, "SPAQ")
        return SPAQDataset(data_path, json_path, split=mode, num=num, target_size=img_size)
    if data == "Zrch":
        json_path = os.path.join("ann", data, f"result_{down_model}.json")
        data_path = os.path.join(root, "Zurich-burst")
        return ZurichDataset(data_path, json_path, split=mode, num=num, target_size=img_size)
    raise ValueError(f"Unknown dataset: {data}")


def create_new_exp_dir(args: argparse.Namespace) -> str:
    base_dir = os.path.join(args.log_root, args.data, args.down_model)
    os.makedirs(base_dir, exist_ok=True)
    if args.exp == -1:
        dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
        dirs = sorted(dirs)
        last_exp = dirs[-1] if dirs else "exp0"
        last_exp_num = int(last_exp.replace("exp", ""))
        new_exp_dir = os.path.join(base_dir, f"exp{last_exp_num + 1}")
        os.makedirs(new_exp_dir, exist_ok=True)
    else:
        new_exp_dir = os.path.join(base_dir, f"exp{args.exp}")
        os.makedirs(new_exp_dir, exist_ok=True)
    print(f"log_dir: {new_exp_dir}")
    return new_exp_dir


def count(score: torch.Tensor, rank: torch.Tensor, output: torch.Tensor) -> torch.Tensor:
    l = torch.zeros((1), dtype=output.dtype, device=output.device)
    for i in range(len(score)):
        for j in range(i + 1, len(score)):
            s = ((score[i] - score[j]) - (output[i] - output[j])) * (rank[j] - rank[i])
            l += s if s > 0 else 0
    return l


def mle_loss(true_scores: torch.Tensor, rank_scores: torch.Tensor, margin: float = 0.1) -> torch.Tensor:
    max_scores = torch.max(rank_scores, dim=0, keepdim=True)[0]
    min_scores = torch.min(rank_scores, dim=0, keepdim=True)[0]
    margin_loss = torch.mean(F.relu(margin - (max_scores - rank_scores))) + torch.mean(
        F.relu(margin - (rank_scores - min_scores))
    )
    rank_scores = torch.stack(
        [
            (i - torch.min(rank_scores)) / (torch.max(rank_scores) - torch.min(rank_scores)) + 1
            for i in rank_scores
        ]
    )
    list_size = len(true_scores)
    index = torch.argsort(true_scores, descending=True)
    s_predict = torch.gather(rank_scores, 0, index)
    initm_up = torch.ones((1), dtype=torch.float32, device=rank_scores.device)
    for i in range(list_size):
        a = s_predict[i].unsqueeze(0)
        initm_up = initm_up * a
    initm_down = torch.ones((1), dtype=torch.float32, device=rank_scores.device)
    for i in range(list_size):
        b = torch.sum(s_predict[i:], dim=0, keepdim=True)
        initm_down *= b
    loss = initm_up / initm_down
    mleloss = -(torch.log(loss)) - 23
    return mleloss + margin_loss * 10


def metric(y_pred: torch.Tensor, y_val: torch.Tensor) -> tuple[float, float, float, float]:
    if len(torch.unique(y_pred)) == 1 or max(y_pred) == min(y_pred):
        return -1.0, -1.0, 0.5, -1.0
    y_pred_np = y_pred.detach().cpu().numpy()
    y_val_np = y_val.detach().cpu().numpy()
    val_plcc = stats.pearsonr(y_pred_np, y_val_np)[0]
    val_srocc = stats.spearmanr(y_pred_np, y_val_np)[0]
    val_rmse = float(np.sqrt(((y_pred_np - y_val_np) ** 2).mean()))
    val_krocc = stats.kendalltau(y_pred_np, y_val_np)[0]
    return float(val_plcc), float(val_srocc), val_rmse, float(val_krocc)


def group_metric(
    y_pred: torch.Tensor,
    y_val: torch.Tensor,
    group: Sequence[Sequence[int]],
) -> tuple[float, float, float, float]:
    plcc = 0.0
    srocc = 0.0
    rmse = 0.0
    krocc = 0.0
    sequences = list(itertools.product(*group))
    for g in sequences:
        g_pred = torch.tensor([y_pred[i] for i in g])
        g_val = torch.tensor([y_val[i] for i in g])
        vp, vs, vr, vk = metric(g_pred, g_val)
        plcc += vp
        srocc += vs
        rmse += vr
        krocc += vk
    n = len(sequences)
    return plcc / n, srocc / n, rmse / n, krocc / n


def pair_2_group(pred: Any, ids: Any, lenth: int) -> torch.Tensor:
    matrix = np.zeros((lenth, lenth))
    for i, (x, y) in enumerate(ids):
        matrix[x, y] = 1 if (pred[i][0] - pred[i][1] > 0) else 0
        matrix[y, x] = 1 - matrix[x, y]
    return torch.tensor(Bradley_Terry(matrix).copy())


def Bradley_Terry(matrix: np.ndarray) -> np.ndarray:
    def log_likelihood(params: np.ndarray, matrix: np.ndarray) -> float:
        theta = params
        ll = 0.0
        for i in range(len(matrix)):
            for j in range(len(matrix)):
                if matrix[i, j] == 1:
                    p_ij = np.exp(theta[i]) / (np.exp(theta[i]) + np.exp(theta[j]))
                    ll += np.log(p_ij)
        return -ll

    initial_params = np.zeros(len(matrix))
    result = minimize(log_likelihood, initial_params, args=(matrix,))
    estimated_theta = result.x
    ranking = np.argsort(estimated_theta)[::-1]
    _ = np.argsort(ranking)
    return estimated_theta


def collate_fn(input: Any) -> tuple:
    batch, score, rank = input[0]
    samples_batch = []
    samples_score = []
    samples_ids = []
    for ids in itertools.combinations(range(len(batch)), 2):
        samples_batch.append(torch.stack([batch[i] for i in ids]))
        samples_score.append(torch.stack([score[i] for i in ids]))
        samples_ids.append(ids)
    return torch.stack(samples_batch), torch.stack(samples_score), rank, samples_ids


def count_mse(sorted_gt: Sequence[float], sorted_output: Sequence[float]) -> float:
    l2 = [(gt - out) ** 2 for (gt, out) in zip(sorted_gt, sorted_output)]
    return sum(l2) / len(sorted_gt)
