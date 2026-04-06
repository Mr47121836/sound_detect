import os
import argparse
import json
import itertools
import math
from models import AnomalyAutoencoder
import torch
from torch import nn, optim
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.cuda.amp import autocast, GradScaler

import commons
import utils
from data_utils import AudioAnomalyDataset, anomaly_collate_fn   # 你之前我们实现的 Dataset 和 collate

from losses import (
  feature_loss,
  kl_loss
)

torch.backends.cudnn.benchmark = True
global_step = 0


def main():
    """Assume Single Node Multi GPUs Training Only"""
    assert torch.cuda.is_available(), "CPU training is not allowed."

    n_gpus = torch.cuda.device_count()
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12345'

    hps = utils.get_hparams()          # 使用你原来的 hparams 配置方式
    mp.spawn(run, nprocs=n_gpus, args=(n_gpus, hps))


def run(rank, n_gpus, hps):
    global global_step
    if rank == 0:
        logger = utils.get_logger(hps.model_dir)
        logger.info(hps)
        utils.check_git_hash(hps.model_dir)
        writer = SummaryWriter(log_dir=hps.model_dir)
        writer_eval = SummaryWriter(log_dir=os.path.join(hps.model_dir, "eval"))

    dist.init_process_group(backend='nccl', init_method='env://', world_size=n_gpus, rank=rank)
    torch.manual_seed(hps.train.seed)
    torch.cuda.set_device(rank)

    # ====================== 数据集 ======================
    train_dataset = AudioAnomalyDataset(
        csv_path=hps.data.training_files,   # 例如 "fan_train.csv"
        sample_rate=hps.data.sampling_rate,
        max_wav_value=hps.data.max_wav_value if hasattr(hps.data, 'max_wav_value') else 32768.0,
    )

    # 可选：如果想用 BucketSampler，可以自己实现一个简单的（这里先用普通 DistributedSampler）
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=n_gpus, rank=rank, shuffle=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=hps.train.batch_size,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=True,
        collate_fn=anomaly_collate_fn,
        drop_last=True
    )

    if rank == 0:
        eval_dataset = AudioAnomalyDataset(
            csv_path=hps.data.validation_files,   # 例如 "fan_val.csv" 或 "fan_full_split.csv" + split="val"
            sample_rate=hps.data.sampling_rate,
        )
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=hps.train.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=anomaly_collate_fn,
            drop_last=False
        )

    # ====================== 模型（具体网络先不指定） ======================
    # net_g = AnomalyAutoencoder(**hps.model).cuda(rank)   # 你在 models.py 中实现
    # 下面用占位符，实际训练时替换成你的 Autoencoder
    Autoencoder = AnomalyAutoencoder(
    n_mels=hps.data.n_mels if hasattr(hps.data, 'n_mels') else 128,
    latent_dim=hps.model.latent_dim if hasattr(hps.model, 'latent_dim') else 128).cuda(rank)
    
    optim = torch.optim.AdamW(
        Autoencoder.parameters(),
        hps.train.learning_rate,
        betas=hps.train.betas,
        eps=hps.train.eps
    )

    Autoencoder = DDP(Autoencoder, device_ids=[rank])
    # ====================== 加载 checkpoint ======================
    try:
        _, _, _, epoch_str = utils.load_checkpoint(
            utils.latest_checkpoint_path(hps.model_dir, "G_*.pth"), Autoencoder, optim)
        global_step = (epoch_str - 1) * len(train_loader)
    except:
        epoch_str = 1
        global_step = 0

    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
        optim, gamma=hps.train.lr_decay, last_epoch=epoch_str - 2)

    scaler = GradScaler(enabled=hps.train.fp16_run)

    for epoch in range(epoch_str, hps.train.epochs + 1):
        if rank == 0:
            train_and_evaluate(
                rank, epoch, hps,
                Autoencoder, optim, scheduler_g, scaler,
                train_loader, eval_loader,
                logger, [writer, writer_eval]
            )
        else:
            train_and_evaluate(
                rank, epoch, hps,
                Autoencoder, optim, scheduler_g, scaler,
                train_loader, None,
                None, None
            )
        scheduler_g.step()


def train_and_evaluate(rank, epoch, hps, Autoencoder, optim, scheduler_g, scaler,
                       train_loader, eval_loader, logger, writers):
    global global_step

    if writers is not None:
        writer, writer_eval = writers

    train_loader.sampler.set_epoch(epoch)
    Autoencoder.train()

    for batch_idx, batch in enumerate(train_loader):
        spec = batch["spec"].cuda(rank, non_blocking=True)      # [B, n_mels, T]
        spec_input = spec.unsqueeze(1)                          # [B, 1, n_mels, T]

        with autocast(enabled=hps.train.fp16_run):
            # 前向传播（返回重建、mu、logvar、特征）
            spec_hat, mu, logvar, features = Autoencoder(spec_input, return_features=True)

            # 重建损失
            loss_recon = F.mse_loss(spec_hat, spec_input)

            # KL Loss（使用你提供的函数）
            # 注意：这里需要构造 z_p, logs_q, m_p, logs_p, z_mask（简化版）
            z_mask = torch.ones_like(mu)  # 简单 mask
            loss_kl = kl_loss(mu, logvar, mu.detach(), logvar.detach(), z_mask) * hps.train.c_kl
            # Feature Loss（使用你提供的函数）cc
            loss_feature = feature_loss(features, features) * hps.train.c_feature

            # 总损失
            loss_all = loss_recon + loss_kl + loss_feature

        # 反向传播
        optim.zero_grad()
        scaler.scale(loss_all).backward()
        scaler.unscale_(optim)
        grad_norm_g = commons.clip_grad_value_(Autoencoder.parameters(), None)
        scaler.step(optim)
        scaler.update()

        if rank == 0 and global_step % hps.train.log_interval == 0:
            lr = optim.param_groups[0]['lr']
            logger.info(f'Epoch:{epoch} [{100.*batch_idx/len(train_loader):.0f}%] '
                       f'Recon:{loss_recon.item():.4f}  KL:{loss_kl.item():.4f}  '
                       f'Feat:{loss_feature.item():.4f}  Total:{loss_all.item():.4f}  lr:{lr:.6f}')
            
            spec_vis = spec[0].detach().cpu().numpy()                    # [n_mels, T]
            spec_hat_vis = spec_hat[0, 0].detach().cpu().numpy()        # [n_mels, T]   ← 注意这里取 [0,0]

            scalar_dict = {
                "loss/recon": loss_recon.item(),
                "loss/kl": loss_kl.item(),
                "loss/feature": loss_feature.item(),
                "loss/total": loss_all.item(),
                "learning_rate": lr,
                "grad_norm": grad_norm_g
            }

            image_dict = {
               "mel_org": utils.plot_spectrogram_to_numpy(spec_vis),
                "mel_rec": utils.plot_spectrogram_to_numpy(spec_hat_vis),
            
            }

            utils.summarize(writer=writer, global_step=global_step, images=image_dict, scalars=scalar_dict)

        global_step += 1

    if rank == 0:
        evaluate(hps, Autoencoder, eval_loader, writer_eval)
        utils.save_checkpoint(Autoencoder, optim, hps.train.learning_rate, epoch,
                              os.path.join(hps.model_dir, f"G_{global_step}.pth"))
        logger.info(f'====> Epoch: {epoch} completed')


def evaluate(hps, net, eval_loader, writer_eval):
    net.eval()
    with torch.no_grad():
        for batch in eval_loader:
            spec = batch["spec"].cuda(0)                    # [B, n_mels, T]
            spec_input = spec.unsqueeze(1)[:1]              # [1, 1, n_mels, T]

            # ==================== 关键修复 ====================
            # 因为 forward(return_features=True) 返回 4 个值，但这里我们只需要重建结果
            output = net(spec_input, return_features=False)
            
            if isinstance(output, tuple):
                spec_hat = output[0]                        # 取出重建谱图
            else:
                spec_hat = output

            # 可视化（必须 detach）
            spec_vis = spec[0].detach().cpu().numpy()           # [n_mels, T]
            spec_hat_vis = spec_hat[0, 0].detach().cpu().numpy()  # [n_mels, T]

            image_dict = {
                "eval/mel_org": utils.plot_spectrogram_to_numpy(spec_vis),
                "eval/mel_rec": utils.plot_spectrogram_to_numpy(spec_hat_vis),
            }

            utils.summarize(
                writer=writer_eval,
                global_step=global_step,
                images=image_dict
            )
            break   # 只可视化一条

    net.train()


if __name__ == "__main__":
    main()