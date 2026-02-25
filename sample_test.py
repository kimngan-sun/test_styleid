#!/usr/bin/env python
"""
Sample Test for StyleID
Only benchmark sampling steps (Task 1)
"""

import os
import time
import torch
import numpy as np
from PIL import Image
from einops import rearrange
from omegaconf import OmegaConf
from pytorch_lightning import seed_everything
from torch import autocast
from contextlib import nullcontext
import torchvision.transforms as transforms
import copy

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler


# ===============================
# BASIC CONFIG
# ===============================

CONTENT_PATH = "./data/cnt/content.jpg"
STYLE_PATH   = "./data/sty/style.jpg"

MODEL_CONFIG = "models/ldm/stable-diffusion-v1/v1-inference.yaml"
CKPT_PATH    = "../models/ldm/stable-diffusion-v1/model.ckpt"

STEPS_LIST = [50, 30, 20, 15, 10]

H = 512
W = 512
C = 4
F = 8
ETA = 0.0

OUTPUT_DIR = "../sampling_test_output"


# ===============================
# UTIL FUNCTIONS
# ===============================

def load_model_from_config(config, ckpt):
    print(f"Loading model from {ckpt}")

    # Load checkpoint nhẹ RAM hơn
    pl_sd = torch.load(ckpt, map_location="cpu")

    sd = pl_sd["state_dict"]

    model = instantiate_from_config(config.model)

    # Load từng phần thay vì giữ nguyên dict lớn
    model.load_state_dict(sd, strict=False)

    # Giải phóng RAM ngay lập tức
    del pl_sd
    del sd
    torch.cuda.empty_cache()

    model.cuda()
    model.eval()
    return model


def load_img(path):
    image = Image.open(path).convert("RGB")
    image = transforms.CenterCrop(min(image.size))(image)
    image = image.resize((W, H), resample=Image.Resampling.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)
    return 2. * image - 1.


def adain(cnt_feat, sty_feat):
    cnt_mean = cnt_feat.mean(dim=[0, 2, 3], keepdim=True)
    cnt_std  = cnt_feat.std(dim=[0, 2, 3], keepdim=True)
    sty_mean = sty_feat.mean(dim=[0, 2, 3], keepdim=True)
    sty_std  = sty_feat.std(dim=[0, 2, 3], keepdim=True)
    return ((cnt_feat - cnt_mean) / (cnt_std + 1e-6)) * sty_std + sty_mean


# ===============================
# MAIN
# ===============================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    seed_everything(22)

    device = torch.device("cuda")

    # Load model
    config = OmegaConf.load(MODEL_CONFIG)
    model = load_model_from_config(config, CKPT_PATH)

    sampler = DDIMSampler(model)

    uc = model.get_learned_conditioning([""]).to(device)
    shape = [C, H // F, W // F]

    precision_scope = autocast

    print("Encoding style and content (only once)...")

    with torch.no_grad(), precision_scope("cuda"):
        # Encode style
        style_img = load_img(STYLE_PATH).to(device)
        style_latent = model.get_first_stage_encoding(
            model.encode_first_stage(style_img)
        )

        # Encode content
        content_img = load_img(CONTENT_PATH).to(device)
        content_latent = model.get_first_stage_encoding(
            model.encode_first_stage(content_img)
        )

        # Apply AdaIN once
        init_latent = adain(content_latent, style_latent)

    print("===================================")
    print("Start sampling benchmark")
    print("===================================")

    for steps in STEPS_LIST:

        sampler.make_schedule(
            ddim_num_steps=steps,
            ddim_eta=ETA,
            verbose=False
        )

        torch.cuda.empty_cache()

        start_time = time.time()

        with torch.no_grad(), precision_scope("cuda"):
            samples_ddim, _ = sampler.sample(
                S=steps,
                batch_size=1,
                shape=shape,
                verbose=False,
                unconditional_conditioning=uc,
                eta=ETA,
                x_T=init_latent,
                injected_features=None,  # no injection for pure sampling speed
                start_step=steps - 1
            )

        elapsed = time.time() - start_time

        # Decode
        x_samples = model.decode_first_stage(samples_ddim)
        x_samples = torch.clamp((x_samples + 1.0) / 2.0, 0.0, 1.0)
        x_samples = x_samples.cpu().permute(0, 2, 3, 1).numpy()
        img = (x_samples[0] * 255).astype(np.uint8)

        save_path = os.path.join(OUTPUT_DIR, f"result_{steps}_steps.png")
        Image.fromarray(img).save(save_path)

        print(f"Steps: {steps} | Time: {elapsed:.2f}s | Saved: {save_path}")

    print("Benchmark completed.")


if __name__ == "__main__":
    main()