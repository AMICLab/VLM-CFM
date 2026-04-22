import os
import csv
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from torch.utils.data import DataLoader
from torchvision import transforms

from flow_matching.path import CondOTProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler

from models.unet_cross_attention2 import UNetModel
from models.ldm.models.autoencoder import AutoencoderKL

from dataloader.flow_dataset import PETDataset
from configs.config_PET import C

from pytorch_msssim import ssim
from torchmetrics.functional import peak_signal_noise_ratio, mean_absolute_error

import clip
from torchdiffeq import odeint


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================================================
# 1 VAE
# =========================================================

vae = AutoencoderKL(
    ddconfig={
        'double_z': True,
        'z_channels': 3,
        'resolution': 128,
        'in_channels': 1,
        'out_ch': 1,
        'ch': 128,
        'ch_mult': [1, 2, 4],
        'num_res_blocks': 2,
        'attn_resolutions': [],
        'dropout': 0.0
    },
    lossconfig={
        "target": "models.modules.losses.LPIPSWithDiscriminator",
        "params": {
            "disc_start": 50001,
            "kl_weight": 1e-6,
            "disc_weight": 0.5
        }
    },
    embed_dim=3,
    image_key="image",
    monitor="val/rec_loss"
)

vae.load_state_dict(
    torch.load(
        "/home/siat/ycy/flow_matching/Ruijin_saved_models/vae/model_epoch_300.pth",
        map_location="cpu"
    ),
    strict=False
)

vae.eval().requires_grad_(False)
vae.to(device)


# =========================================================
# 2 text projection
# =========================================================

text_proj = nn.Sequential(
    nn.Linear(512,256),
    nn.SiLU(),
    nn.Linear(256,256)
).to(device)


# =========================================================
# 3 Flow Matching UNet
# =========================================================

unet = UNetModel(
    in_channels=3,
    out_channels=3,
    model_channels=64,
    num_res_blocks=4,
    attention_resolutions=[16,8]
).to(device)


# =========================================================
# 4 CLIP
# =========================================================

clip_model, _ = clip.load("ViT-B/32", device="cpu")
clip_model.eval().requires_grad_(False)


# =========================================================
# 5 Flow Path
# =========================================================

path = CondOTProbPath()


# =========================================================
# 加载 checkpoint
# =========================================================

save_dir = "/home/siat/ycy/flow_matching/Ruijin_saved_models/cross_attention_text_rjm_fixed"

load_epoch = 55

checkpoint = torch.load(
    os.path.join(save_dir,f"fm_epoch_{load_epoch:03d}.pth"),
    map_location="cpu"
)

text_proj.load_state_dict(checkpoint["text_proj"])
unet.load_state_dict(checkpoint["unet"])

text_proj.eval()
unet.eval()


# =========================================================
# 工具函数
# =========================================================

@torch.no_grad()
def img2z(img):

    z = vae.encode(img).sample()
    z = z * 0.18215

    return torch.nan_to_num(z, nan=0.0, posinf=5.0, neginf=-5.0)


@torch.no_grad()
def z2img(z):

    z = torch.nan_to_num(z, nan=0.0, posinf=5.0, neginf=-5.0)

    return vae.decode(z / 0.18215)


@torch.no_grad()
def text2vec(text):

    tokens = clip.tokenize(text, truncate=True)

    return clip_model.encode_text(tokens).float()


def solve_ode(z_nac, text):

    text_vec = text2vec(text).to(z_nac.device)

    text_emb = text_proj(text_vec)

    def ode_func(t, z_4d):

        t_batch = torch.full(
            (z_4d.size(0),),
            t,
            device=z_4d.device,
            dtype=z_4d.dtype
        )

        with torch.no_grad():

            v = unet(
                z_4d,
                t_batch,
                extra={'text_emb':text_emb}
            )

        return v


    t_seq = torch.tensor([0.0,1.0], device=z_nac.device)

    z1 = odeint(
        ode_func,
        z_nac.float(),
        t_seq,
        method='dopri5',
        rtol=1e-4,
        atol=1e-6
    )[-1]

    return torch.nan_to_num(z1, nan=0.0, posinf=5.0, neginf=-5.0)


# =========================================================
# 数据
# =========================================================

test_dataset = PETDataset(
    data_list_path=C.test_source,
    base_path=C.base_path,
    transform=transforms.ToTensor()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False,
    num_workers=4,
    pin_memory=True
)


# =========================================================
# CSV
# =========================================================

csv_path = "/home/siat/ycy/flow_matching/Ruijin_saved_models/cross_attention_text_rjm_fixed/test_metrics.csv"

with open(csv_path,"w") as f:

    writer = csv.writer(f)

    writer.writerow(["path","mse","psnr","ssim","mae"])


# =========================================================
# 推理
# =========================================================

metrics = {
    "mse":[],
    "psnr":[],
    "ssim":[],
    "mae":[]
}

import h5py

h5_path = os.path.join(save_dir, "test_outputs.h5")

with h5py.File(h5_path, "w") as h5f:
    with torch.no_grad():

        for nac,gt,path,text in tqdm(test_loader):

            nac = nac.to(device)
            gt = gt.to(device)

            # Flow Matching 推理
            z_nac = img2z(nac)
            z1 = solve_ode(z_nac, text)
            recon = z2img(z1)

            batch_size = recon.size(0)

            for i in range(batch_size):

                recon_i = recon[i:i+1]
                gt_i = gt[i:i+1]
                nac_i = nac[i:i+1]

                mse = nn.functional.mse_loss(recon_i, gt_i)

                psnr = peak_signal_noise_ratio(
                    recon_i,
                    gt_i,
                    data_range=1.0
                )

                ssim_val = ssim(
                    recon_i,
                    gt_i,
                    data_range=1.0
                )

                mae = mean_absolute_error(
                    recon_i,
                    gt_i
                )

                metrics["mse"].append(mse.item())
                metrics["psnr"].append(psnr.item())
                metrics["ssim"].append(ssim_val.item())
                metrics["mae"].append(mae.item())

                with open(csv_path,"a") as f:

                    writer = csv.writer(f)

                    writer.writerow([
                        path[i],
                        mse.item(),
                        psnr.item(),
                        ssim_val.item(),
                        mae.item()
                    ])

                # ----------------------
                # 保存 HDF5
                # ----------------------

                key = str(len(h5f))  # 自动编号

                grp = h5f.create_group(key)

                grp.create_dataset(
                    "input",
                    data=nac_i.squeeze().cpu().numpy().astype(np.float16),
                    compression="gzip",
                    compression_opts=9,
                    shuffle=True
                )

                grp.create_dataset(
                    "gt",
                    data=gt_i.squeeze().cpu().numpy().astype(np.float16),
                    compression="gzip",
                    compression_opts=9,
                    shuffle=True
                )

                grp.create_dataset(
                    "output",
                    data=recon_i.squeeze().cpu().numpy().astype(np.float16),
                    compression="gzip",
                    compression_opts=9,
                    shuffle=True
                )

                # 保存原始 path
                grp.attrs["path"] = path[i]


# =========================================================
# 最终统计
# =========================================================

print("\n========== Test Result ==========")

for k,v in metrics.items():

    mean = np.mean(v)

    std = np.std(v)

    print(f"{k} : {mean:.6f} ± {std:.6f}")