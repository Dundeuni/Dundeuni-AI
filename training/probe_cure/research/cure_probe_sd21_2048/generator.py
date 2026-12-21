"""PROBE-paper-based SD2.1/CuRe pilot. Replayed stop-gradient DDIM VJPs.

No official PROBE training source is available. JPEG uses exact forward values
and a resize straight-through gradient, which is an explicit local adaptation.
"""

import argparse
import io

from common import (
    RUN_DIR,
    D,
    P,
    Path,
    W,
    checkpoint_blocks,
    cool,
    cure,
    digest,
    frozen,
    json,
    log,
    logits,
    np,
    preprocess_image,
    read,
    save,
    sha,
    time,
    torch,
)
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torchvision.models import vgg19
from transformers import CLIPTextModel, CLIPTokenizer


def image_array(x):
    return (
        (x.detach().float().cpu().clamp(0, 1)[0].permute(1, 2, 0).numpy() * 255)
        .round()
        .astype("uint8")
    )


def exact_preprocess_ste(x):
    # Use development labels only.
    import albumentations as A
    import cv2
    from albumentations.pytorch import ToTensorV2

    raw = image_array(x)
    buff = io.BytesIO()
    Image.fromarray(raw).save(buff, format="JPEG", quality=96)
    buff.seek(0)
    with Image.open(buff) as im:
        raw = np.asarray(im.convert("RGB"))
    p = A.Compose(
        [
            A.SmallestMaxSize(max_size=390, interpolation=cv2.INTER_CUBIC, p=1),
            A.CenterCrop(height=390, width=390, p=1),
            A.Resize(height=336, width=336, interpolation=cv2.INTER_CUBIC, p=1),
            A.ImageCompression(quality_range=(70, 70), p=1),
            A.Normalize(mean=(0.5,) * 3, std=(0.5,) * 3),
            ToTensorV2(),
        ]
    )
    exact = p(image=raw)["image"].unsqueeze(0).to(x.device)
    approx = (
        F.interpolate(x, size=(336, 336), mode="bicubic", align_corners=False) * 2 - 1
    )
    return approx + (exact - approx).detach()


def vgg_features(m, x):
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    x = (x - x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / x.new_tensor(
        [0.229, 0.224, 0.225]
    ).view(1, 3, 1, 1)
    values = []
    for i, layer in enumerate(m):
        x = layer(x)
        if i in [3, 8, 17, 26, 35]:
            values.append(x)
    return values


class Generator:
    def __init__(self):
        assert torch.cuda.is_available()
        self.unet = (
            UNet2DConditionModel.from_pretrained(
                W / "unet", local_files_only=True, use_safetensors=True
            )
            .float()
            .cuda()
        )
        self.unet.requires_grad_(False)
        self.unet.add_adapter(
            LoraConfig(
                r=128,
                lora_alpha=128,
                target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                init_lora_weights=True,
            )
        )
        self.unet.enable_gradient_checkpointing()
        self.unet.train()
        self.unet.set_attention_slice("auto")
        self.vae = (
            AutoencoderKL.from_pretrained(
                W / "vae", local_files_only=True, use_safetensors=True
            )
            .float()
            .cuda()
            .requires_grad_(False)
            .eval()
        )
        # Decoder training flag enables block recomputation only: no VAE weights train,
        # and this decoder has neither active dropout nor batch-normalization state.
        assert not any(
            isinstance(x, torch.nn.Dropout) and x.p > 0
            for x in self.vae.decoder.modules()
        )
        assert not any(
            isinstance(x, torch.nn.modules.batchnorm._BatchNorm)
            for x in self.vae.decoder.modules()
        )
        self.vae.enable_gradient_checkpointing()
        self.vae.decoder.train()
        self.scheduler = DDIMScheduler.from_pretrained(
            W / "scheduler", local_files_only=True
        )
        self.scheduler.set_timesteps(35, device="cuda")
        assert (
            self.scheduler.config.prediction_type == "epsilon"
            and not self.scheduler.config.clip_sample
        )
        self.critic = cure()
        checkpoint_blocks(self.critic)
        vm = vgg19(weights=None)
        vm.load_state_dict(
            torch.load(
                P / "weights/adaptation_SD14/vgg19-dcbb9e9d.pth",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.vgg = vm.features.cuda().requires_grad_(False).eval()
        del vm
        for layer in self.vgg:
            if isinstance(layer, torch.nn.ReLU):
                layer.inplace = False
        self.params = [p for p in self.unet.parameters() if p.requires_grad]

    def embeddings(self, prompts):
        cache = RUN_DIR / (
            "text_embeddings.pt"
            if len(prompts) == 2048
            else "preflight_text_embeddings.pt"
        )
        if cache.exists():
            return torch.load(cache, map_location="cpu", weights_only=True)
        tokenizer = CLIPTokenizer.from_pretrained(
            W / "tokenizer", local_files_only=True
        )
        text = (
            CLIPTextModel.from_pretrained(
                W / "text_encoder", local_files_only=True, use_safetensors=True
            )
            .float()
            .cuda()
            .eval()
        )
        result = []
        with torch.no_grad():
            tokens = tokenizer(
                [""],
                padding="max_length",
                max_length=tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            empty = text(tokens.input_ids.cuda())[0].cpu()
            for offset in range(0, len(prompts), 8):
                tokens = tokenizer(
                    [r["prompt"] for r in prompts[offset : offset + 8]],
                    padding="max_length",
                    max_length=tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                values = text(tokens.input_ids.cuda())[0].cpu()
                result.extend(torch.cat([empty, v.unsqueeze(0)]) for v in values)
                if offset % 64 == 0:
                    print("text embeddings", offset, "/", len(prompts), flush=True)
        result = torch.stack(result)
        torch.save(result, cache)
        return result

    def eps(self, x, t, emb):
        # Sequential CFG lowers peak activation memory; mathematical CFG is unchanged.
        a = self.unet(x, t, encoder_hidden_states=emb[0:1], return_dict=False)[0]
        b = self.unet(x, t, encoder_hidden_states=emb[1:2], return_dict=False)[0]
        return a + 7.5 * (b - a)

    def trajectory(self, seed, emb, reference=False, record=False):
        if reference:
            self.unet.disable_adapters()
        else:
            self.unet.enable_adapters()
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn((1, 4, 64, 64), generator=g, device="cuda")
        saved = []
        coeff = []
        parities = []
        with torch.no_grad():
            for _i, t in enumerate(self.scheduler.timesteps):
                eps = self.eps(x, t, emb)
                prev_t = (
                    int(t)
                    - self.scheduler.config.num_train_timesteps
                    // self.scheduler.num_inference_steps
                )
                at = self.scheduler.alphas_cumprod[int(t)].to(x.device)
                ap = (
                    self.scheduler.alphas_cumprod[prev_t]
                    if prev_t >= 0
                    else self.scheduler.final_alpha_cumprod
                ).to(x.device)
                a = (ap / at).sqrt()
                b = (1 - ap).sqrt() - a * (1 - at).sqrt()
                expected = a * x + b * eps
                new = self.scheduler.step(eps, t, x, eta=0, return_dict=False)[0]
                parities.append(float((expected - new).abs().max()))
                if record:
                    saved.append((x.detach().cpu(), t.detach().cpu(), float(b)))
                    coeff.append(float(a))
                x = new
        self.unet.enable_adapters()
        assert max(parities) < 5e-4, max(parities)
        return x, saved, coeff, max(parities)

    def decode(self, z):
        return (
            self.vae.decode(z / self.vae.config.scaling_factor, return_dict=False)[0]
            / 2
            + 0.5
        ).clamp(0, 1)

    def backward_one(self, r, emb, scale=1, save_image=None, require_nonzero=False):
        started = time.monotonic()
        cool()
        emb = emb.cuda()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            ref, _, _, _ = self.trajectory(r["seed"], emb, reference=True)
            refim = self.decode(ref)
            refv = vgg_features(self.vgg, refim)
            del ref, refim
        z, saved, coefs, parity = self.trajectory(r["seed"], emb, record=True)
        z = z.detach().requires_grad_(True)
        trajectory_peak = torch.cuda.max_memory_allocated() / 2**30
        # Recompute the VAE and critic for backward; no inference_mode wrappers.
        x = checkpoint(self.decode, z, use_reentrant=False)
        vv = checkpoint(
            lambda xx: tuple(vgg_features(self.vgg, xx)), x, use_reentrant=False
        )
        perceptual = sum(F.mse_loss(a, b) for a, b in zip(vv, refv))
        ll = logits(self.critic, exact_preprocess_ste(x))
        detect = F.cross_entropy(ll, torch.zeros(1, dtype=torch.long, device="cuda"))
        loss = detect + perceptual
        grad = torch.autograd.grad(loss, z)[0].detach() * scale
        assert torch.isfinite(grad).all()
        gradient_nonzero = bool(torch.count_nonzero(grad) > 0)
        if require_nonzero:
            assert gradient_nonzero
        if save_image:
            save_image = Path(save_image)
            save_image.parent.mkdir(exist_ok=True)
            Image.fromarray(image_array(x)).save(save_image)
        stats = {
            "seed": r["seed"],
            "coco_id": r["coco_id"],
            "detection_loss": float(detect.detach()),
            "perceptual_loss": float(perceptual.detach()),
            "initial_fake_score": float(ll.detach().softmax(-1)[0, 1]),
            "latent_gradient_norm": float(grad.norm()),
            "latent_gradient_nonzero": gradient_nonzero,
            "DDIM_coefficient_max_error": parity,
            "trajectory_peak_GiB": trajectory_peak,
            "decoder_critic_backward_peak_GiB": torch.cuda.max_memory_allocated()
            / 2**30,
        }
        del x, vv, ll, loss, detect, perceptual, refv, z
        # K=5 evenly spaced steps, start index5. Stop-gradient DDIM replay gives
        # d(x_final)/d(eps_i) = b_i * product_{j>i}(a_j). Check this on a toy chain.
        for i in [5, 12, 19, 26, 33]:
            xx, tt, b = saved[i]
            multiplier = b
            for a in coefs[i + 1 :]:
                multiplier *= a
            eps = self.eps(xx.cuda(), tt.cuda(), emb)
            torch.autograd.backward(eps, grad * multiplier)
            del eps
        finite = all(
            p.grad is None or torch.isfinite(p.grad).all() for p in self.params
        )
        assert finite
        if require_nonzero:
            assert any(
                p.grad is not None and torch.count_nonzero(p.grad) > 0
                for p in self.params
            )
        assert all(p.grad is None for p in self.critic.parameters())
        stats.update(
            seconds=time.monotonic() - started,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            finite_LoRA_gradients=True,
        )
        return stats


def toy_test():
    g = torch.Generator().manual_seed(10)
    aa = torch.rand(35, generator=g) + 0.8
    bb = torch.randn(35, generator=g)
    e = torch.randn(35, generator=g, requires_grad=True)
    x = torch.tensor(1.0)
    for a, b, y in zip(aa, bb, e):
        x = a * x + b * y
    actual = torch.autograd.grad(x, e)[0]
    pred = torch.stack([bb[i] * aa[i + 1 :].prod() for i in range(35)])
    assert torch.allclose(actual, pred, rtol=1e-5, atol=1e-5)
    return float((actual - pred).abs().max())


def main(preflight=False):
    torch.manual_seed(20261018)
    torch.set_num_threads(4)
    if (RUN_DIR / "prompt_manifest.json").exists():
        prompts = read(RUN_DIR / "prompt_manifest.json")
    elif preflight:
        a = read(D / "captions_train2014.json")["annotations"][0]
        prompts = [
            {"prompt": a["caption"], "coco_id": a["image_id"], "seed": 2026101800}
        ]
    else:
        raise FileNotFoundError("Audited prompt manifest required before training")
    if preflight:
        prompts = prompts[:1]
    m = Generator()
    emb = m.embeddings(prompts)
    original_fixed = frozen(m.critic)
    opt = torch.optim.AdamW(m.params, lr=1e-5, weight_decay=1e-6)
    if preflight:
        # Reserve Adam first/second moments while checking the steady-state peak.
        reserved_moments = [torch.zeros_like(p) for p in m.params for _ in range(2)]
        before = digest(get_peft_model_state_dict(m.unet))
        stats = m.backward_one(
            prompts[0],
            emb[0],
            save_image=RUN_DIR / "generator_preflight.png",
            require_nonzero=True,
        )
        with Image.open(RUN_DIR / "generator_preflight.png") as im:
            raw = (
                torch.tensor(
                    np.array(im).transpose(2, 0, 1), device="cuda", dtype=torch.float32
                ).unsqueeze(0)
                / 255
            )
        raw.requires_grad_(True)
        pre = exact_preprocess_ste(raw)
        official = (
            preprocess_image(RUN_DIR / ("generator_preflight.png")).unsqueeze(0).cuda()
        )
        prep_delta = float((pre - official).abs().max())
        assert prep_delta < 1e-6
        prep_grad = torch.autograd.grad(pre.sum(), raw)[0]
        assert torch.isfinite(prep_grad).all() and torch.count_nonzero(prep_grad) > 0
        stats.update(
            optimizer_steps=0,
            LoRA_weight_digest_unchanged=before
            == digest(get_peft_model_state_dict(m.unet)),
            frozen_CuRe_unchanged=original_fixed == frozen(m.critic),
            toy_replay_max_error=toy_test(),
            trainable_parameters=sum(p.numel() for p in m.params),
            reserved_optimizer_moment_bytes=sum(
                p.numel() * p.element_size() for p in reserved_moments
            ),
            attention_slicing="auto",
            JPEG_forward_exact_gradient_STE=True,
            official_preprocess_max_tensor_difference=prep_delta,
            selected_steps=[5, 12, 19, 26, 33],
        )
        save("generator_preflight.json", stats)
        print(json.dumps(stats), flush=True)
        return
    assert read(RUN_DIR / "generator_preflight.json")["finite_LoRA_gradients"]
    start = 0
    ck = RUN_DIR / "generator_resume.pt"
    if ck.exists():
        c = torch.load(ck, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(m.unet, c["adapter"])
        opt.load_state_dict(c["optimizer"])
        start = c["completed"]
        del c
    started = time.monotonic()
    for batch in range(start // 16, 128):
        opt.zero_grad(set_to_none=True)
        for idx in range(batch * 16, (batch + 1) * 16):
            stat = m.backward_one(
                prompts[idx],
                emb[idx],
                scale=1 / 16,
                save_image=D / "generated" / f"{idx:04d}.png",
            )
            log("generator_training.jsonl", {"index": idx, "update": batch + 1, **stat})
            save(
                "state.json",
                {
                    "phase": "generator_training",
                    "generated_images": idx + 1,
                    "total": 2048,
                    "completed_updates": batch,
                    "seconds_this_process": time.monotonic() - started,
                },
            )
            print(
                "generator sample",
                idx + 1,
                "/2048",
                round(stat["seconds"], 1),
                "seconds",
                flush=True,
            )
        torch.nn.utils.clip_grad_norm_(m.params, 1.0)
        opt.step()
        tmp = ck.with_suffix(".partial.pt")
        torch.save(
            {
                "adapter": get_peft_model_state_dict(m.unet),
                "optimizer": opt.state_dict(),
                "completed": (batch + 1) * 16,
            },
            tmp,
        )
        tmp.replace(ck)
    assert frozen(m.critic) == original_fixed
    torch.save(get_peft_model_state_dict(m.unet), RUN_DIR / "sd21_generator_lora.pt")
    save(
        "generator_complete.json",
        {
            "generated": 2048,
            "updates": 128,
            "effective_batch": 16,
            "seconds_this_process": time.monotonic() - started,
            "CuRe_frozen_digest": original_fixed,
            "checkpoint_sha256": sha(RUN_DIR / "sd21_generator_lora.pt"),
            "saved_samples_during_training_not_after_final_update": True,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    main(args.preflight)
