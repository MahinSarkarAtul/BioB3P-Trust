#!/usr/bin/env python3
from __future__ import annotations

import csv, hashlib, json, math, os, random, shutil, signal, tempfile, time, subprocess, threading
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
STAGE = "stage5a_sequence_peft_v1"
ROOT = Path.home() / "BioB3P_Trust"
CACHE = ROOT / "cache" / STAGE
RESULTS = ROOT / "results" / STAGE
AUDITS = ROOT / "audits" / STAGE
LOCKS = ROOT / "locks" / STAGE
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"

BACKBONES = {
    "E2_150": {
        "repo": "facebook/esm2_t30_150M_UR50D",
        "kind": "esm2",
        "expected_hidden": 640,
        "official_weight": "model.safetensors",
    },
    "E2_650": {
        "repo": "facebook/esm2_t33_650M_UR50D",
        "kind": "esm2",
        "expected_hidden": 1280,
        "official_weight": "model.safetensors",
    },
}

# Pre-result technical exclusion. EC_300 remains scientifically interesting, but the
# exact official biohub/ESMC-300M checkpoint revision available during this stage uses
# Biohub-native fused parameter names that do not map losslessly into the pinned HF
# Transformers EsmcModel in the frozen Python-3.10 environment. We therefore exclude
# it BEFORE any Stage-5A performance result rather than train from partially random
# weights or introduce a second unsupported runtime into the same scientific stage.
TECHNICAL_EXCLUSIONS = {
    "EC_300": {
        "repo": "biohub/ESMC-300M",
        "status": "TECHNICAL_NO_GO_PRE_RESULT",
        "reason": "398 missing + 398 unexpected checkpoint keys under the tested HF-native EsmcForMaskedLM path; no lossless automatic mapping was demonstrated.",
        "expected_hidden": 960,
        "reconsideration_rule": "Only in a future separately versioned stage after an official/stable lossless loader is independently verified; never retroactively added to Stage 5A-1.",
    }
}


FROZEN_SEEDS = [101, 202, 303]
OUTER_FOLDS = 5
INNER_FOLDS = 3
THRESH_GRID = np.round(np.arange(0.05, 0.9501, 0.005), 3)

# Frozen-screen head settings. These are intentionally shared across backbones.
FROZEN_HEAD_CONFIG = {
    "epochs": 35,
    "batch_size": 64,
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "dropout": 0.20,
    "hidden_head": 256,
    "checkpoint_every_batches": 20,
}

# PEFT gate settings. Positive-recovery loss experiments are deliberately deferred to Stage 5B.
PEFT_CONFIG = {
    "screen_seed": 101,
    "confirmation_seeds": [202, 303],
    "ranks": [1, 4],
    "last_n_layers": 4,
    "lora_dropout": 0.05,
    "micro_batch": 8,
    "grad_accum": 4,
    "epochs": 8,
    "patience": 2,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "calibration_fraction": 0.15,
    "checkpoint_every_batches": 25,
    "max_grad_norm": 1.0,
}


def ensure_dirs() -> None:
    for p in [CACHE, RESULTS, AUDITS, LOCKS, TABLES, FIGURES]:
        p.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_torch_save(path: Path, obj) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Optional[Sequence[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def parse_fasta(path: Path) -> List[Tuple[str, str]]:
    out, header, seq = [], None, []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    out.append((header, "".join(seq).upper()))
                header = line[1:].strip()
                seq = []
            else:
                seq.append(line.replace(" ", ""))
        if header is not None:
            out.append((header, "".join(seq).upper()))
    return out


def canonical_sequence(seq: str) -> str:
    return "".join(seq.split()).upper()


def sequence_sha(seq: str) -> str:
    return sha256_text(canonical_sequence(seq))


def load_dev_manifest() -> List[Dict]:
    p = CACHE / "DEV_MANIFEST.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run 41_stage5a_build_dev_manifest_v1.py first.")
    with p.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["row_index"] = int(r["row_index"]); r["label"] = int(r["label"]); r["length"] = int(r["length"])
    return rows


def labels_from_manifest(rows: Sequence[Dict]) -> np.ndarray:
    return np.asarray([int(r["label"]) for r in rows], dtype=np.int64)


def residue_mask_from_tokens(input_ids, attention_mask, tokenizer):
    """Return True only for biological residue tokens.

    This is the single Stage 5A authority for residue accounting. Padding and
    every tokenizer-declared special token (CLS/EOS/PAD/MASK/etc.) are excluded.
    Callers must separately verify that the resulting per-row residue count
    equals the canonical sequence length.
    """
    import torch
    if input_ids.ndim != 2 or attention_mask.ndim != 2:
        raise ValueError("input_ids and attention_mask must be rank-2 [batch, tokens]")
    if tuple(input_ids.shape) != tuple(attention_mask.shape):
        raise ValueError("input_ids and attention_mask shape mismatch")
    mask = attention_mask.to(dtype=torch.bool).clone()
    special_ids = sorted({int(x) for x in getattr(tokenizer, "all_special_ids", []) if x is not None})
    if not special_ids:
        raise RuntimeError("Tokenizer exposes no all_special_ids; cannot prove residue accounting safely")
    for sid in special_ids:
        mask &= input_ids.ne(sid)
    return mask


def seed_everything(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=False)
        except Exception:
            pass
    except Exception:
        pass


def mcc_from_counts(tp: int, tn: int, fp: int, fn: int) -> float:
    den = (tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)
    if den <= 0:
        return 0.0
    return (tp*tn - fp*fn) / math.sqrt(den)


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
    y = np.asarray(y, dtype=int); p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(1, tp+fn); spec = tn / max(1, tn+fp)
    prec = tp / max(1, tp+fp); npv = tn / max(1, tn+fn)
    f1 = 2*prec*sens / max(1e-12, prec+sens)
    acc = (tp+tn) / max(1, len(y)); bacc = 0.5*(sens+spec)
    return {
        "mcc": float(mcc_from_counts(tp, tn, fp, fn)),
        "auprc": float(average_precision_score(y, p)),
        "auroc": float(roc_auc_score(y, p)),
        "balanced_accuracy": float(bacc),
        "sensitivity": float(sens), "specificity": float(spec),
        "precision": float(prec), "npv": float(npv), "f1": float(f1),
        "accuracy": float(acc), "brier": float(brier_score_loss(y, p)),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "threshold": float(threshold),
    }


def choose_threshold_mcc(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    best = None
    for t in THRESH_GRID:
        m = binary_metrics(y, p, float(t))["mcc"]
        key = (m, -abs(float(t)-0.5), -float(t))
        if best is None or key > best[0]:
            best = (key, float(t), float(m))
    return best[1], best[2]


def descriptive_ci(values: Sequence[float]) -> Tuple[float, float, float, float]:
    from scipy.stats import t
    x = np.asarray(values, dtype=float)
    mean = float(np.mean(x)); sd = float(np.std(x, ddof=1)) if len(x)>1 else float("nan")
    if len(x) < 2:
        return mean, sd, float("nan"), float("nan")
    half = float(t.ppf(0.975, len(x)-1) * sd / math.sqrt(len(x)))
    return mean, sd, mean-half, mean+half


def hms(seconds: float) -> str:
    seconds = int(max(0, seconds)); h, r = divmod(seconds, 3600); m, s = divmod(r, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


class GracefulStop:
    def __init__(self):
        self.stop = False
        self._old = {}
    def __enter__(self):
        def handler(sig, frame):
            self.stop = True
            print("\n[PAUSE REQUESTED] Will checkpoint at the next safe batch boundary...", flush=True)
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._old[sig] = signal.getsignal(sig); signal.signal(sig, handler)
        return self
    def __exit__(self, exc_type, exc, tb):
        for sig, old in self._old.items(): signal.signal(sig, old)


# ------------------------- Back-bone loading / ESMC compatibility -------------------------

def normalize_esmc300_legacy_config(raw: Dict, tokenizer=None) -> Dict:
    """Normalize the official ESMC-300M legacy Hub config into native EsmcConfig fields.

    This is deliberately fail-loudly. It is *not* a generic heuristic: it only accepts
    the exact 300M architecture identity frozen in BACKBONES["EC_300"].
    """
    spec = BACKBONES["EC_300"]
    expected = spec["legacy_config_expected"]
    # If Biohub updates the Hub config to native Transformers names, this function
    # should not be used; the caller will take the native path instead.
    for k, v in expected.items():
        if raw.get(k) != v:
            raise RuntimeError(f"EC_300 legacy config drift: {k}={raw.get(k)!r}, expected {v!r}")
    out = dict(spec["native_config"])
    # Prefer the tokenizer's actually registered IDs when available, but require
    # the known native ESMC tokenizer contract rather than silently accepting drift.
    if tokenizer is not None:
        pad = getattr(tokenizer, "pad_token_id", None)
        mask = getattr(tokenizer, "mask_token_id", None)
        if pad is not None and int(pad) != 1:
            raise RuntimeError(f"EC_300 tokenizer pad_token_id drift: {pad} != 1")
        if mask is not None and int(mask) != 32:
            raise RuntimeError(f"EC_300 tokenizer mask_token_id drift: {mask} != 32")
        if pad is not None: out["pad_token_id"] = int(pad)
        if mask is not None: out["mask_token_id"] = int(mask)
    return out


def load_backbone_config_tokenizer(backbone: str, local_files_only: bool = False):
    """Load tokenizer + validated config and return provenance.

    For EC_300, supports both a future native Hub config and the current legacy
    d_model/n_heads/n_layers serialization without changing the official weights.
    """
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer

    if backbone not in BACKBONES:
        raise KeyError(backbone)
    spec = BACKBONES[backbone]
    repo = spec["repo"]
    tok = AutoTokenizer.from_pretrained(repo, local_files_only=local_files_only)
    cfg_path = Path(hf_hub_download(repo, "config.json", local_files_only=local_files_only))
    raw = read_json(cfg_path)
    provenance = {
        "repo": repo,
        "hub_config_path": str(cfg_path),
        "hub_config_sha256": sha256_file(cfg_path),
        "hub_config_raw": raw,
        "config_mode": "native_hub",
    }

    if spec["kind"] == "esmc":
        # Native converted config: use it directly, but validate architecture.
        if "hidden_size" in raw:
            cfg = AutoConfig.from_pretrained(repo, local_files_only=local_files_only)
        else:
            # Current Biohub ESMC-300M Hub config uses legacy field names. Native
            # EsmcConfig defaults describe ESMC-6B, so AutoConfig alone would
            # incorrectly report hidden_size=2560. Normalize exact 300M values.
            from transformers import EsmcConfig
            native = normalize_esmc300_legacy_config(raw, tokenizer=tok)
            cfg = EsmcConfig(**native)
            provenance["config_mode"] = "legacy_biohub_normalized_to_native_esmc"
            provenance["normalized_native_config"] = native
    else:
        cfg = AutoConfig.from_pretrained(repo, local_files_only=local_files_only)

    hidden = int(getattr(cfg, "hidden_size", -1))
    if hidden != int(spec["expected_hidden"]):
        raise RuntimeError(f"{backbone}: hidden={hidden}, expected={spec['expected_hidden']}")
    if spec["kind"] == "esmc":
        checks = {"num_hidden_layers":30, "num_attention_heads":15, "intermediate_size":2560}
        for k,v in checks.items():
            got = int(getattr(cfg,k,-1))
            if got != v:
                raise RuntimeError(f"EC_300 normalized config drift: {k}={got}, expected={v}")
    provenance["resolved_config"] = {
        "config_class": cfg.__class__.__name__,
        "hidden_size": hidden,
        "num_hidden_layers": int(getattr(cfg,"num_hidden_layers",-1)),
        "num_attention_heads": int(getattr(cfg,"num_attention_heads",-1)),
        "intermediate_size": int(getattr(cfg,"intermediate_size",-1)),
        "vocab_size": int(getattr(cfg,"vocab_size",-1)),
    }
    return tok, cfg, provenance


def _audit_loading_info(backbone: str, info: Dict) -> Dict:
    """Fail loudly on checkpoint/architecture mismatch.

    ESM2 encoder-only loading intentionally drops the MLM head and creates an unused
    pooler; those two well-known key families are allowed. ESM-C is loaded through
    the official masked-LM class, so *no* missing/unexpected/mismatched keys are
    accepted. This prevents a random-initialized model from ever passing the gate.
    """
    missing = list(info.get("missing_keys") or [])
    unexpected = list(info.get("unexpected_keys") or [])
    mismatched = list(info.get("mismatched_keys") or [])
    errors = list(info.get("error_msgs") or [])
    if backbone.startswith("E2_"):
        bad_missing = [k for k in missing if not k.startswith("pooler.")]
        bad_unexpected = [k for k in unexpected if not k.startswith("lm_head.")]
        if bad_missing or bad_unexpected or mismatched or errors:
            raise RuntimeError(
                f"{backbone}: unsafe checkpoint load: bad_missing={bad_missing[:8]}, "
                f"bad_unexpected={bad_unexpected[:8]}, mismatched={mismatched[:4]}, errors={errors[:2]}"
            )
    else:
        if missing or unexpected or mismatched or errors:
            raise RuntimeError(
                f"{backbone}: checkpoint did not map cleanly into the official masked-LM architecture; "
                f"missing={missing[:8]} (n={len(missing)}), unexpected={unexpected[:8]} (n={len(unexpected)}), "
                f"mismatched={mismatched[:4]} (n={len(mismatched)}), errors={errors[:2]}"
            )
    return {
        "missing_keys_n": len(missing),
        "unexpected_keys_n": len(unexpected),
        "mismatched_keys_n": len(mismatched),
        "error_msgs_n": len(errors),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def load_backbone_model(backbone: str, *, dtype=None, local_files_only: bool = False, low_cpu_mem_usage: bool = False):
    """Load a checkpoint-proven backbone and return the encoder used by Stage 5A.

    ESM2 is intentionally loaded as the bare encoder. ESM-C is different: the
    official Biohub model card specifies the masked-LM class. We therefore load the
    full masked-LM checkpoint first (allowing Transformers' ESM-C checkpoint
    conversion machinery to run), require a clean key audit, then extract its
    pretrained ``.esmc`` encoder. Loading ESM-C directly with ``AutoModel`` is
    forbidden because it can bypass the checkpoint conversion and silently leave
    the native encoder randomly initialized.
    """
    from transformers import AutoModel, AutoModelForMaskedLM
    tok, cfg, provenance = load_backbone_config_tokenizer(backbone, local_files_only=local_files_only)
    kwargs = {
        "config": cfg,
        "local_files_only": local_files_only,
        "output_loading_info": True,
    }
    if dtype is not None: kwargs["dtype"] = dtype
    if low_cpu_mem_usage: kwargs["low_cpu_mem_usage"] = True

    if BACKBONES[backbone]["kind"] == "esmc":
        full_model, info = AutoModelForMaskedLM.from_pretrained(BACKBONES[backbone]["repo"], **kwargs)
        provenance["load_mode"] = "official_masked_lm_then_extract_esmc_encoder"
        provenance["loading_info"] = _audit_loading_info(backbone, info)
        if not hasattr(full_model, "esmc"):
            raise RuntimeError(f"{backbone}: masked-LM model exposes no .esmc encoder")
        model = full_model.esmc
    else:
        model, info = AutoModel.from_pretrained(BACKBONES[backbone]["repo"], **kwargs)
        provenance["load_mode"] = "bare_esm2_encoder"
        provenance["loading_info"] = _audit_loading_info(backbone, info)

    got = int(getattr(model.config, "hidden_size", -1))
    if got != int(BACKBONES[backbone]["expected_hidden"]):
        raise RuntimeError(f"{backbone}: loaded-model hidden-size drift {got}")
    return tok, model, cfg, provenance


# ------------------------- PyTorch model helpers -------------------------

def torch_required():
    import torch
    return torch


class SparsemaxFunction:
    @staticmethod
    def apply(x):
        import torch
        z = x - x.max(dim=-1, keepdim=True).values
        zs = torch.sort(z, dim=-1, descending=True).values
        range_ = torch.arange(1, z.size(-1)+1, device=z.device, dtype=z.dtype)
        shape = [1] * z.dim(); shape[-1] = -1
        range_ = range_.view(*shape)
        bound = 1 + range_ * zs
        cumsum = zs.cumsum(dim=-1)
        is_gt = bound > cumsum
        k = is_gt.sum(dim=-1, keepdim=True).clamp(min=1)
        taus = (cumsum.gather(-1, k-1) - 1) / k.to(z.dtype)
        return torch.clamp(z - taus, min=0)


def sparsemax(x):
    return SparsemaxFunction.apply(x)


def make_sparse_dual_pool_head(hidden_size: int, dropout: float = 0.2, hidden_head: int = 256):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_size = hidden_size
            self.norm = nn.LayerNorm(hidden_size)
            self.channel_logits = nn.Parameter(torch.zeros(hidden_size))
            self.attn = nn.Sequential(
                nn.Linear(hidden_size, max(64, hidden_size // 4)),
                nn.Tanh(),
                nn.Linear(max(64, hidden_size // 4), 1),
            )
            self.mlp = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_head), nn.GELU(),
                nn.Dropout(dropout), nn.LayerNorm(hidden_head),
                nn.Linear(hidden_head, 1),
            )
        def channel_weights(self):
            # sparsemax yields exact zeros; multiplying by D preserves average scale ~1.
            return sparsemax(self.channel_logits) * self.hidden_size
        def forward(self, x, mask):
            # x [B,L,H], mask [B,L] bool
            x = self.norm(x)
            gate = self.channel_weights().view(1,1,-1)
            x = x * gate
            mf = mask.unsqueeze(-1).to(x.dtype)
            mean = (x * mf).sum(1) / mf.sum(1).clamp_min(1.0)
            score = self.attn(x).squeeze(-1)
            score = score.masked_fill(~mask, -1e4)
            aw = torch.softmax(score, dim=1)
            att = torch.sum(x * aw.unsqueeze(-1), dim=1)
            logit = self.mlp(torch.cat([mean, att], dim=-1)).squeeze(-1)
            return logit, aw
    return Head()


def collate_cached(batch):
    import torch
    # each item = (embedding ndarray [L,H], y, row_index)
    maxlen = max(x[0].shape[0] for x in batch); h = batch[0][0].shape[1]
    xb = torch.zeros((len(batch), maxlen, h), dtype=torch.float32)
    mask = torch.zeros((len(batch), maxlen), dtype=torch.bool)
    y = torch.tensor([x[1] for x in batch], dtype=torch.float32)
    idx = torch.tensor([x[2] for x in batch], dtype=torch.long)
    for i, (arr, _, _) in enumerate(batch):
        a = torch.from_numpy(np.asarray(arr, dtype=np.float32)); L = a.shape[0]
        xb[i,:L] = a; mask[i,:L] = True
    return xb, mask, y, idx


class RaggedEmbeddingStore:
    def __init__(self, directory: Path):
        meta = read_json(directory / "CACHE_META.json")
        self.hidden = int(meta["hidden_size"])
        self.total_residues = int(meta["total_residues"])
        self.n = int(meta["n_sequences"])
        self.res = np.load(directory / "RESIDUES_FLOAT16.npy", mmap_mode="r")
        self.offsets = np.load(directory / "OFFSETS_INT64.npy")
        if self.res.shape != (self.total_residues, self.hidden):
            raise RuntimeError(f"Cache shape mismatch {self.res.shape}")
        if self.offsets.shape != (self.n+1,):
            raise RuntimeError(f"Offsets shape mismatch {self.offsets.shape}")
    def get(self, i: int) -> np.ndarray:
        a,b = int(self.offsets[i]), int(self.offsets[i+1]); return self.res[a:b]


def state_cpu(model) -> Dict[str, object]:
    return {k: v.detach().cpu() for k,v in model.state_dict().items()}


def current_cuda_peak_mib() -> float:
    try:
        import torch
        if torch.cuda.is_available(): return float(torch.cuda.max_memory_allocated()/1024**2)
    except Exception: pass
    return 0.0


def reset_cuda_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
    except Exception: pass



class ProcessGPUMonitor:
    """Best-effort nvidia-smi process-memory monitor. Scientific logic never depends on it."""
    def __init__(self, interval: float = 0.5):
        self.interval=interval; self.peak_mib=0.0; self._stop=threading.Event(); self._thread=None
    def _poll(self):
        pid=str(os.getpid())
        while not self._stop.is_set():
            try:
                out=subprocess.check_output([
                    'nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'
                ],stderr=subprocess.DEVNULL,text=True,timeout=2)
                total=0.0
                for line in out.splitlines():
                    parts=[x.strip() for x in line.split(',')]
                    if len(parts)>=2 and parts[0]==pid:
                        try: total += float(parts[1])
                        except Exception: pass
                self.peak_mib=max(self.peak_mib,total)
            except Exception:
                pass
            self._stop.wait(self.interval)
    def start(self):
        if self._thread is None:
            self._thread=threading.Thread(target=self._poll,daemon=True); self._thread.start()
        return self
    def close(self):
        self._stop.set()
        if self._thread is not None: self._thread.join(timeout=2)
        return self.peak_mib


def package_versions(names: Sequence[str]) -> Dict[str, str]:
    import importlib.metadata as md
    out = {}
    for n in names:
        try: out[n] = md.version(n)
        except Exception: out[n] = "NOT_INSTALLED"
    return out

