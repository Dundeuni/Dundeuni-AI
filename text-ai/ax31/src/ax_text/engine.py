"""Classification-only A.X31 loader with the original, unmerged LoRA arithmetic."""
from contextlib import nullcontext
import math

import torch
from torch import nn
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

from .artifacts import verify_assets
from .settings import Settings
from .windowing import combine, sigmoid, windows


class LoRALinear(nn.Module):
    def __init__(self, original, rank=16):
        super().__init__()
        self.original = original
        self.down = nn.Linear(original.in_features, rank, bias=False)
        self.up = nn.Linear(rank, original.out_features, bias=False)
        self.scale = 32 / rank

    def forward(self, hidden):
        return self.original(hidden) + self.up(self.down(hidden)) * self.scale


def select_device(requested):
    if requested == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        if requested == "cuda_bf16":
            raise RuntimeError("CUDA BF16 was requested but CUDA is unavailable")
        return torch.device("cpu")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 is unavailable; explicitly select cpu and revalidate")
    return torch.device("cuda:0")


class Classifier(nn.Module):
    def __init__(self, base, device):
        super().__init__()
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.encoder = AutoModel.from_pretrained(
            base, local_files_only=True, trust_remote_code=False,
            attn_implementation="sdpa", dtype=dtype, reference_compile=False,
        )
        self.encoder.requires_grad_(False)
        for layer in self.encoder.layers[-6:]:
            layer.attn.Wqkv = LoRALinear(layer.attn.Wqkv)
            layer.attn.Wo = LoRALinear(layer.attn.Wo)
        self.classifier = nn.Linear(768, 2)


class Engine:
    def __init__(self, settings=None):
        self.settings = settings or Settings.from_env()
        self.policy = self.settings.policy
        adapter = verify_assets(self.settings)
        torch.set_num_threads(self.policy["cpu_threads"])
        self.device = select_device(self.settings.device)
        self.model = Classifier(self.settings.base_dir, self.device)
        state = load_file(str(adapter), device="cpu")
        # The original adapter also contains explanation/evidence heads. Those
        # never influence classification and are deliberately not served.
        inference_state = {key: tensor for key, tensor in state.items()
                           if key.startswith(("encoder.", "classifier."))}
        expected = {key for key, value in self.model.named_parameters() if value.requires_grad}
        if set(inference_state) != expected:
            raise ValueError("Missing or unexpected inference tensors in the adapter")
        unknown = [key for key in state if key not in inference_state
                   and not key.startswith(("evidence.", "memory.", "embedding.", "position.", "decoder."))]
        if unknown:
            raise ValueError("Unexpected auxiliary adapter tensors")
        loaded = self.model.load_state_dict(inference_state, strict=False)
        if loaded.unexpected_keys or any(key in expected for key in loaded.missing_keys):
            raise ValueError("Incomplete inference weight loading")
        self.model.to(self.device).eval().requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(self.settings.base_dir, local_files_only=True,
                                                       trust_remote_code=False)
        probe = self.tokenizer("문자 입력 확인", return_special_tokens_mask=True)
        positions = [index for index, special in enumerate(probe["special_tokens_mask"]) if not special]
        self.prefix = probe["input_ids"][:positions[0]]
        self.suffix = probe["input_ids"][positions[-1] + 1:]
        if len(self.prefix) + len(self.suffix) != 2:
            raise ValueError("Unexpected tokenizer special tokens")
        self.predict("요청하신 예약 안내입니다.")

    @torch.inference_mode()
    def token_logits(self, inputs):
        if not inputs:
            return torch.empty((0, 2))
        width = max(map(len, inputs))
        ids = torch.tensor([row + [self.tokenizer.pad_token_id] * (width - len(row)) for row in inputs],
                           device=self.device)
        mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in inputs],
                            device=self.device)
        context = torch.autocast("cuda", dtype=torch.bfloat16) if self.device.type == "cuda" else nullcontext()
        with context:
            hidden = self.model.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
            pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
            logits = self.model.classifier(pooled).float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite model output")
        return logits

    @torch.inference_mode()
    def predict(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A nonempty text is required")
        if not any(character.isalnum() for character in text):
            return dict(decision="defer", score=None, margin=None, token_count=0, window_count=0,
                        reason_codes=["NO_ANALYZABLE_TEXT"])
        ids = self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        if not ids:
            return dict(decision="defer", score=None, margin=None, token_count=0, window_count=0,
                        reason_codes=["NO_ANALYZABLE_TEXT"])
        special = len(self.prefix) + len(self.suffix)
        limit = self.policy["short_limit"] if len(ids) + special <= self.policy["short_limit"] else self.policy["input_limit"]
        pieces = windows(ids, limit - special, self.policy["overlap"])
        if len(pieces) > self.policy["max_windows"]:
            raise ValueError("Input requires too many model windows")
        # One window at a time: a live request is never padded with another
        # user's text. No caller-provided text is normalized or rewritten.
        margins = []
        for piece in pieces:
            logits = self.token_logits([self.prefix + piece["token_ids"] + self.suffix])
            margins.append((logits[:, 1] - logits[:, 0]).double().item())
        margin = combine(margins, [piece["coverage_weight"] for piece in pieces])
        if not math.isfinite(margin):
            raise ValueError("Nonfinite aggregated score")
        return dict(decision="phishing" if margin > self.policy["warning_margin_boundary"] else "normal",
                    score=sigmoid(margin), margin=margin, token_count=len(ids), window_count=len(pieces),
                    reason_codes=[])
