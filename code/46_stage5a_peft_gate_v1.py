#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from stage5a_common_v1 import *
import stage5a_peft_runtime_v1_1 as peft_rt
from stage5a_peft_runtime_v1_1 import *

RUNNER_REVISION = "1.1-factorial-depth-exact-resume"


def _paths() -> Tuple[Path, Path, Path]:
    runner = Path(__file__).resolve()
    runtime = Path(peft_rt.__file__).resolve()
    common = runner.parent / "stage5a_common_v1.py"
    return runner, runtime, common


def discover_qkv_last_layers(base_model, depth: int):
    """Discover exactly one Q, K and V Linear module in every selected final layer.

    The audit is intentionally strict.  A future Transformers rename must trigger a
    versioned patch rather than silently broadening the LoRA target set.
    """
    import torch.nn as nn

    depth = int(depth)
    n_layers = int(getattr(base_model.config, "num_hidden_layers", -1))
    if n_layers <= 0:
        raise RuntimeError(f"Cannot establish num_hidden_layers from {base_model.config.__class__.__name__}")
    if depth <= 0 or depth > n_layers:
        raise RuntimeError(f"Invalid LoRA depth={depth} for model with {n_layers} layers")

    role_map = {
        "query": "Q",
        "q_proj": "Q",
        "key": "K",
        "k_proj": "K",
        "value": "V",
        "v_proj": "V",
    }
    candidates: List[Tuple[str, int, str]] = []
    hints: List[str] = []
    for name, mod in base_model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        if leaf in role_map:
            mm = re.search(r"(?:^|\.)(?:layer|layers)\.(\d+)(?:\.|$)", name)
            if mm:
                candidates.append((name, int(mm.group(1)), role_map[leaf]))
            else:
                hints.append(name)
        elif any(tok in name.lower() for tok in ["query", "key", "value", "q_proj", "k_proj", "v_proj"]):
            hints.append(name)

    if not candidates:
        raise RuntimeError(f"No layer-indexed Q/K/V Linear modules found. Hints={hints[:40]}")

    all_layers = sorted(set(li for _, li, _ in candidates))
    expected_all = list(range(n_layers))
    if all_layers != expected_all:
        raise RuntimeError(
            f"Q/K/V layer-index coverage drift: discovered={all_layers[:8]}...{all_layers[-8:]} "
            f"expected=0..{n_layers-1}"
        )

    per_layer: Dict[int, Dict[str, List[str]]] = {
        li: {"Q": [], "K": [], "V": []} for li in expected_all
    }
    for name, li, role in candidates:
        per_layer[li][role].append(name)

    bad = {}
    for li, roles in per_layer.items():
        for role in ("Q", "K", "V"):
            if len(roles[role]) != 1:
                bad.setdefault(li, {})[role] = roles[role]
    if bad:
        raise RuntimeError(f"Q/K/V discovery is not exactly one module per role/layer: {bad}")

    keep_layers = list(range(n_layers - depth, n_layers))
    targets: List[str] = []
    for li in keep_layers:
        targets.extend([per_layer[li]["Q"][0], per_layer[li]["K"][0], per_layer[li]["V"][0]])

    if len(targets) != depth * 3 or len(set(targets)) != len(targets):
        raise RuntimeError(f"Unexpected target count for last{depth}: {len(targets)}")
    return targets, keep_layers, per_layer


def audit_peft_trainables(model) -> Dict[str, object]:
    model_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    bad = [n for n in model_trainable if "lora_" not in n.lower()]
    if bad:
        raise RuntimeError(f"Base-model parameters unexpectedly trainable outside LoRA: {bad[:20]}")
    return {
        "model_trainable_parameter_names_n": len(model_trainable),
        "model_trainable_parameter_names": model_trainable,
    }


def build_model(backbone: str, rank: int, depth: int, device, local_files_only: bool = False):
    import torch
    from peft import LoraConfig, get_peft_model

    if backbone not in SCIENTIFIC_SPEC["backbones"]:
        raise RuntimeError(f"Backbone outside frozen Stage 5A-2 search space: {backbone}")
    if int(rank) not in SCIENTIFIC_SPEC["ranks"]:
        raise RuntimeError(f"LoRA rank outside frozen search space: {rank}")
    if int(depth) not in SCIENTIFIC_SPEC["depths"]:
        raise RuntimeError(f"LoRA depth outside frozen search space: {depth}")

    spec = BACKBONES[backbone]
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok, base, resolved_cfg, config_provenance = load_backbone_model(
        backbone,
        dtype=dtype,
        local_files_only=local_files_only,
        low_cpu_mem_usage=True,
    )
    if int(base.config.hidden_size) != int(spec["expected_hidden"]):
        raise RuntimeError("Backbone hidden-size drift")

    targets, layers, per_layer = discover_qkv_last_layers(base, int(depth))
    cfg = LoraConfig(
        r=int(rank),
        lora_alpha=2 * int(rank),
        lora_dropout=float(SCIENTIFIC_SPEC["lora_dropout"]),
        bias="none",
        target_modules=targets,
    )
    peft_model = get_peft_model(base, cfg).to(device)
    trainable_audit = audit_peft_trainables(peft_model)

    head_cfg = SCIENTIFIC_SPEC["head"]
    head = make_sparse_dual_pool_head(
        int(base.config.hidden_size),
        dropout=float(head_cfg["dropout"]),
        hidden_head=int(head_cfg["hidden_head"]),
    ).to(device)

    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad) + sum(
        p.numel() for p in head.parameters() if p.requires_grad
    )
    total = sum(p.numel() for p in peft_model.parameters()) + sum(p.numel() for p in head.parameters())
    return {
        "tok": tok,
        "model": peft_model,
        "head": head,
        "targets": targets,
        "layers": layers,
        "trainable": int(trainable),
        "total": int(total),
        "dtype": dtype,
        "config_provenance": config_provenance,
        "trainable_audit": trainable_audit,
    }


def forward_logits(tok, model, head, seqs, device, dtype):
    import torch

    toks = tok(seqs, padding=True, truncation=False, return_tensors="pt")
    input_ids = toks["input_ids"].to(device)
    att = toks["attention_mask"].to(device)
    rmask = residue_mask_from_tokens(input_ids, att, tok)
    expected = torch.tensor([len(s) for s in seqs], device=device)
    if not torch.equal(rmask.sum(1), expected):
        raise RuntimeError(
            f"Residue-token mismatch: got {rmask.sum(1).tolist()} expected {expected.tolist()}"
        )
    with torch.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        out = model(input_ids=input_ids, attention_mask=att, return_dict=True)
        logits, _ = head(out.last_hidden_state, rmask)
    return logits


def optimizer_to(optimizer, device):
    import torch

    for state in optimizer.state.values():
        for k, v in state.items():
            if torch.is_tensor(v):
                state[k] = v.to(device)


def get_adapter_cpu(model):
    from peft import get_peft_model_state_dict

    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()}


def load_adapter(model, state):
    import torch
    from peft import set_peft_model_state_dict

    # PEFT loads adapter-only state with strict=False internally, so its returned
    # missing-key list can legitimately contain frozen base-model parameters.
    # Validate the adapter itself directly instead of misclassifying those base
    # keys as an error.
    set_peft_model_state_dict(model, state)
    after = get_adapter_cpu(model)
    if set(after) != set(state):
        raise RuntimeError(
            f"Adapter key-set mismatch after load: saved={len(state)} loaded={len(after)}"
        )
    bad = [k for k in state if not torch.equal(state[k].cpu(), after[k].cpu())]
    if bad:
        raise RuntimeError(f"Adapter tensor mismatch after load: {bad[:10]}")


def make_lr_lambda(total_updates, warmup_updates):
    def f(step):
        if step < warmup_updates:
            return max(1e-3, (step + 1) / max(1, warmup_updates))
        prog = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        return max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    return f


def _assert_nested_state_equal(a, b, path="state"):
    """Fail loudly unless nested checkpoint/state objects are exactly equal."""
    import torch

    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            raise RuntimeError(f"Nested state type mismatch at {path}")
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.cpu(), b.cpu()):
            raise RuntimeError(f"Nested tensor mismatch at {path}")
        return
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        if not (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)):
            raise RuntimeError(f"Nested NumPy type mismatch at {path}")
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b):
            raise RuntimeError(f"Nested NumPy mismatch at {path}")
        return
    if isinstance(a, dict) or isinstance(b, dict):
        if not (isinstance(a, dict) and isinstance(b, dict)) or set(a) != set(b):
            raise RuntimeError(f"Nested dict-key mismatch at {path}")
        for k in a:
            _assert_nested_state_equal(a[k], b[k], f"{path}.{k}")
        return
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))) or len(a) != len(b):
            raise RuntimeError(f"Nested sequence mismatch at {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_nested_state_equal(x, y, f"{path}[{i}]")
        return
    try:
        equal = bool(a == b)
    except Exception as e:
        raise RuntimeError(f"Nested equality error at {path}: {e}") from e
    if not equal:
        raise RuntimeError(f"Nested scalar mismatch at {path}: {a!r} != {b!r}")


def predict_sequences(tok, model, head, rows, indices, device, dtype, batch_size: int):
    import torch

    model.eval()
    head.eval()
    probs, ids = [], []
    with torch.inference_mode():
        for s in range(0, len(indices), int(batch_size)):
            sl = np.asarray(indices[s : s + int(batch_size)], dtype=int)
            seqs = [rows[int(i)]["sequence"] for i in sl]
            logits = forward_logits(tok, model, head, seqs, device, dtype)
            probs.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
            ids.extend(sl.tolist())
    return np.asarray(ids, dtype=int), np.asarray(probs, dtype=float)


def task_signature(
    *,
    execution_lock_sha: str,
    role: str,
    backbone: str,
    rank: int,
    depth: int,
    seed: int,
    train_idx: Sequence[int],
    cal_idx: Sequence[int],
    micro: int,
    accum: int,
) -> str:
    obj = {
        "runner_revision": RUNNER_REVISION,
        "scientific_spec_sha256": scientific_spec_sha256(),
        "execution_lock_sha256": execution_lock_sha,
        "role": role,
        "backbone": backbone,
        "rank": int(rank),
        "depth": int(depth),
        "seed": int(seed),
        "train_index_sha256": index_sha256(train_idx),
        "cal_index_sha256": index_sha256(cal_idx),
        "micro_batch": int(micro),
        "grad_accum": int(accum),
        "effective_batch": int(micro) * int(accum),
        "epochs": int(SCIENTIFIC_SPEC["epochs"]),
        "lr": float(SCIENTIFIC_SPEC["lr"]),
        "weight_decay": float(SCIENTIFIC_SPEC["weight_decay"]),
        "lora_dropout": float(SCIENTIFIC_SPEC["lora_dropout"]),
        "lora_alpha": 2 * int(rank),
        "head": SCIENTIFIC_SPEC["head"],
    }
    return canonical_json_sha256(obj)


def save_train_state(
    path: Path,
    *,
    signature: str,
    model,
    head,
    opt,
    sched,
    epoch: int,
    next_batch: int,
    history,
    best_ap: float,
    best_epoch: int,
    no_improve: int,
    loss_sum: float,
    seen: int,
    global_updates: int,
    completed: bool,
):
    atomic_torch_save(
        path,
        {
            "checkpoint_revision": RUNNER_REVISION,
            "task_signature": signature,
            "adapter": get_adapter_cpu(model),
            "head": state_cpu(head),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "rng_state": capture_rng_state(),
            "epoch": int(epoch),
            "next_batch": int(next_batch),
            "history": list(history),
            "best_ap": float(best_ap),
            "best_epoch": int(best_epoch),
            "no_improve": int(no_improve),
            "loss_sum": float(loss_sum),
            "seen": int(seen),
            "global_updates": int(global_updates),
            "completed": bool(completed),
        },
    )


def load_train_state(path: Path, *, signature: str, model, head, opt, sched, device):
    import torch

    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("checkpoint_revision") != RUNNER_REVISION:
        raise RuntimeError(
            f"Incompatible checkpoint revision: {st.get('checkpoint_revision')} != {RUNNER_REVISION}"
        )
    if st.get("task_signature") != signature:
        raise RuntimeError("Checkpoint task signature does not match the current locked task")
    load_adapter(model, st["adapter"])
    head.load_state_dict(st["head"], strict=True)
    opt.load_state_dict(st["optimizer"])
    optimizer_to(opt, device)
    sched.load_state_dict(st["scheduler"])
    restore_rng_state(st["rng_state"])
    return st


def _best_state_save(path: Path, signature: str, model, head, epoch: int, cal_auprc: float):
    atomic_torch_save(
        path,
        {
            "checkpoint_revision": RUNNER_REVISION,
            "task_signature": signature,
            "adapter": get_adapter_cpu(model),
            "head": state_cpu(head),
            "epoch": int(epoch),
            "cal_auprc": float(cal_auprc),
        },
    )


def _load_best(path: Path, signature: str, model, head):
    import torch

    if not path.exists():
        raise RuntimeError(f"Best-state checkpoint missing: {path}")
    best = torch.load(path, map_location="cpu", weights_only=False)
    if best.get("checkpoint_revision") != RUNNER_REVISION or best.get("task_signature") != signature:
        raise RuntimeError("BEST_STATE checkpoint is incompatible with the current locked task")
    load_adapter(model, best["adapter"])
    head.load_state_dict(best["head"], strict=True)
    return best


def _group_example_count(n_examples: int, micro: int, accum: int, batch_index: int) -> int:
    nb = math.ceil(n_examples / micro)
    group_start = (batch_index // accum) * accum
    group_end = min(nb, group_start + accum)
    ex_start = group_start * micro
    ex_end = min(n_examples, group_end * micro)
    return max(1, ex_end - ex_start)


def train_peft_fit(
    *,
    backbone: str,
    rank: int,
    depth: int,
    rows,
    y,
    train_idx,
    cal_idx,
    seed: int,
    task_ck: Path,
    stop,
    execution_lock_sha: str,
    role: str,
    micro: int,
    accum: int,
    offline: bool = False,
):
    import torch
    import torch.nn as nn

    strict_seed_everything(seed)
    device = torch.device("cuda")
    built = build_model(backbone, rank, depth, device, local_files_only=offline)
    tok, model, head, dtype = built["tok"], built["model"], built["head"], built["dtype"]

    npos = int(y[np.asarray(train_idx, dtype=int)].sum())
    nneg = len(train_idx) - npos
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([nneg / max(1, npos)], device=device))
    params = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(
        params,
        lr=float(SCIENTIFIC_SPEC["lr"]),
        weight_decay=float(SCIENTIFIC_SPEC["weight_decay"]),
    )
    epochs = int(SCIENTIFIC_SPEC["epochs"])
    nb0 = math.ceil(len(train_idx) / micro)
    updates_per_epoch = math.ceil(nb0 / accum)
    total_updates = updates_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        make_lr_lambda(total_updates, max(1, int(0.1 * total_updates))),
    )

    signature = task_signature(
        execution_lock_sha=execution_lock_sha,
        role=role,
        backbone=backbone,
        rank=rank,
        depth=depth,
        seed=seed,
        train_idx=train_idx,
        cal_idx=cal_idx,
        micro=micro,
        accum=accum,
    )

    task_ck.mkdir(parents=True, exist_ok=True)
    state_path = task_ck / "TRAIN_STATE.pt"
    best_path = task_ck / "BEST_STATE.pt"
    start_epoch, start_batch = 0, 0
    history: List[Dict[str, float]] = []
    best_ap, best_epoch, no_improve = -1.0, 0, 0
    partial_loss_sum, partial_seen, global_updates = 0.0, 0, 0
    completed_checkpoint = False

    if state_path.exists():
        st = load_train_state(
            state_path,
            signature=signature,
            model=model,
            head=head,
            opt=opt,
            sched=sched,
            device=device,
        )
        start_epoch = int(st["epoch"])
        start_batch = int(st["next_batch"])
        history = list(st["history"])
        best_ap = float(st["best_ap"])
        best_epoch = int(st["best_epoch"])
        no_improve = int(st["no_improve"])
        partial_loss_sum = float(st.get("loss_sum", 0.0))
        partial_seen = int(st.get("seen", 0))
        global_updates = int(st.get("global_updates", 0))
        completed_checkpoint = bool(st.get("completed", False))
        print(
            f"      RESUME {role}: epoch={start_epoch+1}/{epochs} batch={start_batch}/{nb0} "
            f"updates={global_updates} completed={completed_checkpoint}",
            flush=True,
        )

    reset_cuda_peak()
    t0 = time.time()
    gpu_mon = ProcessGPUMonitor().start()
    opt.zero_grad(set_to_none=True)

    if not completed_checkpoint:
        for epoch in range(start_epoch, epochs):
            rng = np.random.default_rng(seed * 1000003 + epoch * 7919)
            perm = np.asarray(train_idx, dtype=int).copy()
            rng.shuffle(perm)
            nb = math.ceil(len(perm) / micro)
            b0 = start_batch if epoch == start_epoch else 0
            if b0 % accum != 0:
                raise RuntimeError(f"Unsafe resume batch {b0}; must start at an accumulation-group boundary ({accum})")

            loss_sum = partial_loss_sum if (epoch == start_epoch and b0 > 0) else 0.0
            seen = partial_seen if (epoch == start_epoch and b0 > 0) else 0
            model.train()
            head.train()
            stop_after_epoch = False

            for bi in range(b0, nb):
                sl = perm[bi * micro : min(len(perm), (bi + 1) * micro)]
                seqs = [rows[int(i)]["sequence"] for i in sl]
                yy = torch.tensor(y[sl], dtype=torch.float32, device=device)
                logits = forward_logits(tok, model, head, seqs, device, dtype)
                raw_loss = criterion(logits, yy)

                # Exact per-example mean over the current accumulation group,
                # including a short final group or short final microbatch.
                group_n = _group_example_count(len(perm), micro, accum, bi)
                scaled_loss = raw_loss * (len(sl) / float(group_n))
                scaled_loss.backward()
                loss_sum += float(raw_loss.detach().float().cpu()) * len(sl)
                seen += len(sl)

                group_end = min(nb, ((bi // accum) + 1) * accum)
                boundary = (bi + 1) == group_end
                if not boundary:
                    continue

                torch.nn.utils.clip_grad_norm_(params, float(SCIENTIFIC_SPEC["max_grad_norm"]))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_updates += 1
                next_b = bi + 1

                if next_b < nb and (
                    global_updates % int(ENGINEERING_POLICY["checkpoint_every_updates"]) == 0 or stop.stop
                ):
                    save_train_state(
                        state_path,
                        signature=signature,
                        model=model,
                        head=head,
                        opt=opt,
                        sched=sched,
                        epoch=epoch,
                        next_batch=next_b,
                        history=history,
                        best_ap=best_ap,
                        best_epoch=best_epoch,
                        no_improve=no_improve,
                        loss_sum=loss_sum,
                        seen=seen,
                        global_updates=global_updates,
                        completed=False,
                    )

                if stop.stop:
                    if next_b < nb:
                        gpu_peak = gpu_mon.close()
                        print("      SAFE MID-EPOCH PAUSE CHECKPOINT WRITTEN", flush=True)
                        return None
                    stop_after_epoch = True

            # Complete epoch evaluation is allowed to finish even if Ctrl+C was
            # requested on the last optimizer boundary, so the epoch is never
            # silently skipped on resume.
            eval_batch = max(1, int(micro) * int(ENGINEERING_POLICY["eval_batch_multiplier"]))
            ids, cp = predict_sequences(tok, model, head, rows, cal_idx, device, dtype, eval_batch)
            from sklearn.metrics import average_precision_score

            ap = float(average_precision_score(y[ids], cp))
            train_loss = loss_sum / max(1, seen)
            history.append(
                {
                    "epoch": int(epoch + 1),
                    "train_loss": float(train_loss),
                    "cal_auprc": float(ap),
                    "lr": float(opt.param_groups[0]["lr"]),
                    "global_updates": int(global_updates),
                }
            )
            print(
                f"      {role} epoch {epoch+1}/{epochs}: train_loss={train_loss:.5f} "
                f"cal_AUPRC={ap:.5f} best={best_ap:.5f}",
                flush=True,
            )

            if ap > best_ap + 1e-6:
                best_ap, best_epoch, no_improve = ap, epoch + 1, 0
                _best_state_save(best_path, signature, model, head, best_epoch, best_ap)
            else:
                no_improve += 1

            early_stop = no_improve >= int(SCIENTIFIC_SPEC["early_stopping"]["patience"])
            is_last_epoch = (epoch + 1) >= epochs
            completed_now = bool(early_stop or is_last_epoch)
            save_train_state(
                state_path,
                signature=signature,
                model=model,
                head=head,
                opt=opt,
                sched=sched,
                epoch=epoch + 1,
                next_batch=0,
                history=history,
                best_ap=best_ap,
                best_epoch=best_epoch,
                no_improve=no_improve,
                loss_sum=0.0,
                seen=0,
                global_updates=global_updates,
                completed=completed_now,
            )
            start_batch = 0
            partial_loss_sum, partial_seen = 0.0, 0

            if early_stop:
                print(f"      early stop after epoch {epoch+1}; best epoch={best_epoch}", flush=True)
                break
            if stop_after_epoch:
                gpu_mon.close()
                print("      SAFE EPOCH-BOUNDARY PAUSE CHECKPOINT WRITTEN", flush=True)
                return None

    best = _load_best(best_path, signature, model, head)
    peak_alloc = current_cuda_peak_mib()
    peak_smi = gpu_mon.close()
    return {
        "model": model,
        "head": head,
        "tok": tok,
        "dtype": dtype,
        "device": device,
        "best_cal_auprc": float(best["cal_auprc"]),
        "best_epoch": int(best["epoch"]),
        "history": history,
        "peak_cuda_allocated_mib": float(peak_alloc),
        "peak_nvidia_smi_mib": float(peak_smi),
        "elapsed_seconds": float(time.time() - t0),
        "trainable_parameters": built["trainable"],
        "total_parameters": built["total"],
        "targets": built["targets"],
        "layers": built["layers"],
        "config_provenance": built["config_provenance"],
        "trainable_audit": built["trainable_audit"],
        "task_signature": signature,
    }


def split_fit_cal(indices, y, random_state: int):
    from sklearn.model_selection import StratifiedShuffleSplit

    indices = np.asarray(indices, dtype=int)
    frac = float(SCIENTIFIC_SPEC["early_stopping"]["calibration_fraction"])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=int(random_state))
    fit_rel, cal_rel = next(sss.split(np.zeros(len(indices)), y[indices]))
    return indices[fit_rel], indices[cal_rel]


def _release_fit(fit) -> None:
    if fit is None:
        return
    try:
        del fit["model"]
        del fit["head"]
        del fit["tok"]
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def _inner_dir(mode: str, outer_seed: int, outer_fold: int, backbone: str, rank: int, depth: int) -> Path:
    return PEFT_INNER_DIR / f"{mode}_seed{outer_seed}_fold{outer_fold}_{backbone}_r{rank}_d{depth}"


def inner_oof_threshold(
    *,
    mode: str,
    outer_seed: int,
    outer_fold: int,
    backbone: str,
    rank: int,
    depth: int,
    outer_train_idx,
    rows,
    y,
    stop,
    execution_lock_sha: str,
    micro: int,
    accum: int,
    offline: bool,
):
    from sklearn.model_selection import StratifiedKFold

    idir = _inner_dir(mode, outer_seed, outer_fold, backbone, rank, depth)
    idir.mkdir(parents=True, exist_ok=True)
    threshold_json = idir / "THRESHOLD.json"
    threshold_npz = idir / "INNER_OOF.npz"
    outer_train_idx = np.asarray(outer_train_idx, dtype=int)
    threshold_signature = canonical_json_sha256(
        {
            "revision": RUNNER_REVISION,
            "execution_lock_sha256": execution_lock_sha,
            "mode": mode,
            "outer_seed": int(outer_seed),
            "outer_fold": int(outer_fold),
            "backbone": backbone,
            "rank": int(rank),
            "depth": int(depth),
            "outer_train_sha256": index_sha256(outer_train_idx),
            "inner_folds": int(SCIENTIFIC_SPEC["inner_folds_for_threshold"]),
            "scientific_spec_sha256": scientific_spec_sha256(),
        }
    )

    if threshold_json.exists() or threshold_npz.exists():
        if not (threshold_json.exists() and threshold_npz.exists()):
            raise RuntimeError(f"Incomplete inner-OOF threshold artifact pair in {idir}")
        d = read_json(threshold_json)
        if d.get("threshold_signature") != threshold_signature or d.get("execution_lock_sha256") != execution_lock_sha:
            raise RuntimeError(f"Stale/incompatible inner threshold artifact: {threshold_json}")
        z = np.load(threshold_npz)
        if len(z["row_index"]) != len(outer_train_idx) or len(np.unique(z["row_index"])) != len(outer_train_idx):
            raise RuntimeError("Cached inner OOF does not cover each outer-training row exactly once")
        return float(d["threshold"]), float(d["inner_oof_mcc"]), d

    inner = StratifiedKFold(
        n_splits=int(SCIENTIFIC_SPEC["inner_folds_for_threshold"]),
        shuffle=True,
        random_state=derive_seed(outer_seed, outer_fold, 30303),
    )
    all_idx, all_prob = [], []
    for inner_fold, (itr_rel, iva_rel) in enumerate(
        inner.split(np.zeros(len(outer_train_idx)), y[outer_train_idx]), 1
    ):
        itr = outer_train_idx[itr_rel]
        iva = outer_train_idx[iva_rel]
        inner_json = idir / f"INNER{inner_fold}.json"
        inner_npz = idir / f"INNER{inner_fold}.npz"
        inner_sig = canonical_json_sha256(
            {
                "threshold_signature": threshold_signature,
                "inner_fold": inner_fold,
                "train_sha": index_sha256(itr),
                "val_sha": index_sha256(iva),
            }
        )
        if inner_json.exists() or inner_npz.exists():
            if not (inner_json.exists() and inner_npz.exists()):
                raise RuntimeError(f"Incomplete cached inner fold artifact: inner={inner_fold}")
            jj = read_json(inner_json)
            if jj.get("inner_signature") != inner_sig:
                raise RuntimeError(f"Stale inner-fold cache: {inner_json}")
            zz = np.load(inner_npz)
            all_idx.extend(zz["row_index"].astype(int).tolist())
            all_prob.extend(zz["prob"].astype(float).tolist())
            print(f"        INNER {inner_fold}/3 REUSE", flush=True)
            continue

        fit_idx, cal_idx = split_fit_cal(
            itr,
            y,
            derive_seed(outer_seed, outer_fold, inner_fold, 4141),
        )
        fit_seed = derive_seed(outer_seed, outer_fold, inner_fold, 5151)
        ck = PEFT_CKPT_DIR / idir.name / f"inner{inner_fold}"
        print(
            f"        INNER {inner_fold}/3 START fit={len(fit_idx)} cal={len(cal_idx)} val={len(iva)}",
            flush=True,
        )
        fit = train_peft_fit(
            backbone=backbone,
            rank=rank,
            depth=depth,
            rows=rows,
            y=y,
            train_idx=fit_idx,
            cal_idx=cal_idx,
            seed=fit_seed,
            task_ck=ck,
            stop=stop,
            execution_lock_sha=execution_lock_sha,
            role=f"{mode}:outer{outer_fold}:inner{inner_fold}",
            micro=micro,
            accum=accum,
            offline=offline,
        )
        if fit is None:
            return None
        eval_batch = max(1, micro * int(ENGINEERING_POLICY["eval_batch_multiplier"]))
        ids, prob = predict_sequences(
            fit["tok"], fit["model"], fit["head"], rows, iva, fit["device"], fit["dtype"], eval_batch
        )
        pos = {int(v): j for j, v in enumerate(ids)}
        pp = np.asarray([prob[pos[int(x)]] for x in iva], dtype=np.float32)
        np.savez_compressed(inner_npz, row_index=iva.astype(np.int64), y=y[iva].astype(np.int8), prob=pp)
        atomic_json(
            inner_json,
            {
                "inner_signature": inner_sig,
                "execution_lock_sha256": execution_lock_sha,
                "inner_fold": inner_fold,
                "n_fit": len(fit_idx),
                "n_cal": len(cal_idx),
                "n_val": len(iva),
                "best_epoch": fit["best_epoch"],
                "best_cal_auprc": fit["best_cal_auprc"],
                "protected_test_loaded": False,
            },
        )
        all_idx.extend(iva.astype(int).tolist())
        all_prob.extend(pp.astype(float).tolist())
        _release_fit(fit)
        if stop.stop:
            return None

    all_idx = np.asarray(all_idx, dtype=int)
    all_prob = np.asarray(all_prob, dtype=float)
    if len(all_idx) != len(outer_train_idx) or len(np.unique(all_idx)) != len(outer_train_idx):
        raise RuntimeError("Inner OOF construction failed exact one-time coverage of outer-training rows")
    expected = set(map(int, outer_train_idx.tolist()))
    if set(map(int, all_idx.tolist())) != expected:
        raise RuntimeError("Inner OOF row identity mismatch")
    order = np.argsort(all_idx)
    all_idx, all_prob = all_idx[order], all_prob[order]
    threshold, inner_mcc = choose_threshold_mcc(y[all_idx], all_prob)
    np.savez_compressed(
        threshold_npz,
        row_index=all_idx.astype(np.int64),
        y=y[all_idx].astype(np.int8),
        prob=all_prob.astype(np.float32),
    )
    obj = {
        "threshold_signature": threshold_signature,
        "execution_lock_sha256": execution_lock_sha,
        "threshold": float(threshold),
        "inner_oof_mcc": float(inner_mcc),
        "n_oof": int(len(all_idx)),
        "inner_folds": int(SCIENTIFIC_SPEC["inner_folds_for_threshold"]),
        "protected_test_loaded": False,
    }
    atomic_json(threshold_json, obj)
    print(f"        INNER OOF THRESHOLD={threshold:.3f} MCC={inner_mcc:.4f}", flush=True)
    return float(threshold), float(inner_mcc), obj


def task_result_paths(mode: str, seed: int, fold: int, backbone: str, rank: int, depth: int):
    PEFT_TASK_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{mode}_seed{seed}_fold{fold}_{backbone}_r{rank}_d{depth}"
    return (
        PEFT_TASK_DIR / f"{stem}.json",
        PEFT_TASK_DIR / f"{stem}.npz",
        PEFT_CKPT_DIR / stem,
    )


def _validate_existing_result(jp: Path, npz: Path, execution_lock_sha: str, branch_key: str):
    if jp.exists() or npz.exists():
        if not (jp.exists() and npz.exists()):
            raise RuntimeError(f"Incomplete result artifact pair: {jp} / {npz}")
        d = read_json(jp)
        if d.get("execution_lock_sha256") != execution_lock_sha:
            raise RuntimeError(f"Result belongs to a different execution lock: {jp}")
        if d.get("configuration_key") != branch_key:
            raise RuntimeError(f"Result configuration key mismatch: {jp}")
        z = np.load(npz)
        if len(z["row_index"]) != int(d["n_outer_val"]):
            raise RuntimeError(f"Result NPZ row count mismatch: {npz}")
        return True
    return False


def run_outer_evaluation(
    *,
    mode: str,
    seed: int,
    fold: int,
    backbone: str,
    rank: int,
    depth: int,
    tr,
    va,
    rows,
    y,
    stop,
    lock,
    offline: bool,
):
    execution_lock_sha = sha256_file(EXECUTION_LOCK)
    eng = lock["engineering_config"]
    micro, accum = int(eng["micro_batch"]), int(eng["grad_accum"])
    key = config_key(backbone, rank, depth)
    jp, npz, ck = task_result_paths(mode, seed, fold, backbone, rank, depth)
    if _validate_existing_result(jp, npz, execution_lock_sha, key):
        return "REUSE"

    threshold_info = inner_oof_threshold(
        mode=mode,
        outer_seed=seed,
        outer_fold=fold,
        backbone=backbone,
        rank=rank,
        depth=depth,
        outer_train_idx=tr,
        rows=rows,
        y=y,
        stop=stop,
        execution_lock_sha=execution_lock_sha,
        micro=micro,
        accum=accum,
        offline=offline,
    )
    if threshold_info is None:
        return "PAUSE"
    threshold, inner_mcc, threshold_audit = threshold_info
    if stop.stop:
        return "PAUSE"

    fit_idx, cal_idx = split_fit_cal(tr, y, derive_seed(seed, fold, 6161))
    fit_seed = derive_seed(seed, fold, 7171)
    fit = train_peft_fit(
        backbone=backbone,
        rank=rank,
        depth=depth,
        rows=rows,
        y=y,
        train_idx=fit_idx,
        cal_idx=cal_idx,
        seed=fit_seed,
        task_ck=ck / "outer_fit",
        stop=stop,
        execution_lock_sha=execution_lock_sha,
        role=f"{mode}:outer{fold}:finalfit",
        micro=micro,
        accum=accum,
        offline=offline,
    )
    if fit is None:
        return "PAUSE"

    eval_batch = max(1, micro * int(ENGINEERING_POLICY["eval_batch_multiplier"]))
    ids, p = predict_sequences(
        fit["tok"], fit["model"], fit["head"], rows, va, fit["device"], fit["dtype"], eval_batch
    )
    order = {int(v): j for j, v in enumerate(ids)}
    pp = np.asarray([p[order[int(x)]] for x in va], dtype=float)
    met = binary_metrics(y[va], pp, threshold)
    pred = (pp >= threshold).astype(np.int8)
    gate = fit["head"].channel_weights().detach().float().cpu().numpy()
    nz = int((gate > 1e-8).sum())
    top = np.argsort(-gate)[:50].astype(int).tolist()

    rr = {
        "stage": "5A-2",
        "runner_revision": RUNNER_REVISION,
        "mode": mode,
        "configuration_key": key,
        "backbone": backbone,
        "repo": BACKBONES[backbone]["repo"],
        "rank": int(rank),
        "depth": int(depth),
        "seed": int(seed),
        "fold": int(fold),
        "n_fit": int(len(fit_idx)),
        "n_cal": int(len(cal_idx)),
        "n_outer_train": int(len(tr)),
        "n_outer_val": int(len(va)),
        **met,
        "threshold_source": "3-fold inner OOF MCC",
        "inner_oof_mcc": float(inner_mcc),
        "best_cal_auprc": float(fit["best_cal_auprc"]),
        "best_epoch": int(fit["best_epoch"]),
        "gate_nonzero_channels": nz,
        "gate_top50_indices": json.dumps(top),
        "trainable_parameters": int(fit["trainable_parameters"]),
        "total_parameters": int(fit["total_parameters"]),
        "lora_layers": json.dumps(fit["layers"]),
        "n_lora_target_modules": int(len(fit["targets"])),
        "peak_cuda_allocated_mib": float(fit["peak_cuda_allocated_mib"]),
        "peak_nvidia_smi_mib": float(fit["peak_nvidia_smi_mib"]),
        "elapsed_seconds": float(fit["elapsed_seconds"]),
        "execution_lock_sha256": execution_lock_sha,
        "scientific_spec_sha256": scientific_spec_sha256(),
        "protected_test_loaded": False,
    }
    np.savez_compressed(
        npz,
        row_index=np.asarray(va, dtype=np.int64),
        y=y[va].astype(np.int8),
        prob=pp.astype(np.float32),
        pred=pred,
        gate=gate.astype(np.float32),
    )
    atomic_json(jp, rr)
    atomic_json(jp.with_name(jp.stem + "_OUTER_TRAIN_HISTORY.json"), fit["history"])
    print(
        f"PASS {backbone} r={rank} last{depth} MCC={met['mcc']:.4f} AUPRC={met['auprc']:.4f} "
        f"AUROC={met['auroc']:.4f} Sens={met['sensitivity']:.4f} Spec={met['specificity']:.4f} "
        f"threshold={threshold:.3f} best_epoch={fit['best_epoch']} CUDA={fit['peak_cuda_allocated_mib']:.0f} MiB",
        flush=True,
    )
    _release_fit(fit)
    return "PASS"


def aggregate_peft(lock=None):
    if lock is None:
        lock = validate_execution_lock(verify_weights=False)
    execution_lock_sha = sha256_file(EXECUTION_LOCK)
    rows, oof = [], []
    if not PEFT_TASK_DIR.exists():
        return
    for jp in sorted(PEFT_TASK_DIR.glob("*.json")):
        if jp.name.endswith("_OUTER_TRAIN_HISTORY.json"):
            continue
        d = read_json(jp)
        if d.get("execution_lock_sha256") != execution_lock_sha:
            raise RuntimeError(f"Foreign/stale result in v1.1 result directory: {jp}")
        npz = jp.with_suffix(".npz")
        if not npz.exists():
            raise RuntimeError(f"Missing NPZ partner for {jp}")
        rows.append(d)
        z = np.load(npz)
        for rid, yy, prob, pred in zip(z["row_index"], z["y"], z["prob"], z["pred"]):
            oof.append(
                {
                    "mode": d["mode"],
                    "configuration_key": d["configuration_key"],
                    "backbone": d["backbone"],
                    "rank": d["rank"],
                    "depth": d["depth"],
                    "seed": d["seed"],
                    "fold": d["fold"],
                    "row_index": int(rid),
                    "label": int(yy),
                    "prob": float(prob),
                    "pred": int(pred),
                    "threshold": d["threshold"],
                }
            )
    if rows:
        write_csv(PEFT_OUTER_METRICS, rows)
        write_csv(PEFT_OOF, oof)

    summary = []
    keys = sorted(
        set((r["mode"], r["backbone"], int(r["rank"]), int(r["depth"])) for r in rows)
    )
    for mode, b, rank, depth in keys:
        br = [
            r
            for r in rows
            if r["mode"] == mode
            and r["backbone"] == b
            and int(r["rank"]) == rank
            and int(r["depth"]) == depth
        ]
        row = {
            "mode": mode,
            "configuration_key": config_key(b, rank, depth),
            "backbone": b,
            "rank": rank,
            "depth": depth,
            "outer_evaluations": len(br),
        }
        for metric in [
            "mcc",
            "auprc",
            "auroc",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "brier",
            "threshold",
            "inner_oof_mcc",
            "best_epoch",
            "gate_nonzero_channels",
            "peak_cuda_allocated_mib",
            "peak_nvidia_smi_mib",
            "elapsed_seconds",
        ]:
            vals = [float(x[metric]) for x in br]
            mean, sd, lo, hi = descriptive_ci(vals)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_sd"] = sd
            row[f"{metric}_ci_lo"] = lo
            row[f"{metric}_ci_hi"] = hi
        summary.append(row)
    if summary:
        write_csv(PEFT_SUMMARY, summary)


def _current_source_hashes():
    runner, runtime, common = _paths()
    return source_hashes(runner, runtime, common)


def _verify_prelock_current():
    if not PRELOCK_SPEC.exists():
        raise RuntimeError("Missing pre-lock scientific specification. Run --preflight-only first.")
    obj = read_json(PRELOCK_SPEC)
    if obj.get("scientific_spec_sha256") != scientific_spec_sha256():
        raise RuntimeError("Pre-lock scientific specification does not match current Stage 5A-2 spec")
    hashes = _current_source_hashes()
    for k, v in hashes.items():
        if obj.get(k) != v:
            raise RuntimeError(f"Pre-lock spec code hash drift: {k}={obj.get(k)} current={v}")
    return obj


def _verify_preflight_current():
    if not PREFLIGHT_AUDIT.exists():
        raise RuntimeError("Missing current preflight audit. Run --preflight-only first.")
    d = read_json(PREFLIGHT_AUDIT)
    if d.get("status") != "PASS":
        raise RuntimeError("Preflight audit is not PASS")
    for k, v in _current_source_hashes().items():
        if d.get(k) != v:
            raise RuntimeError(f"Preflight code hash drift for {k}")
    if d.get("scientific_spec_sha256") != scientific_spec_sha256():
        raise RuntimeError("Preflight scientific spec SHA drift")
    return d


def validate_execution_lock(verify_weights: bool = True):
    assert_cublas_workspace()
    if not EXECUTION_LOCK.exists():
        raise RuntimeError("Missing Stage 5A-2 factorial execution lock. Run script 45 --lock after preflight + pilot.")
    lock = read_json(EXECUTION_LOCK)
    if lock.get("lock_version") != LOCK_VERSION:
        raise RuntimeError(f"Execution lock version mismatch: {lock.get('lock_version')}")
    if lock.get("scientific_spec_sha256") != scientific_spec_sha256():
        raise RuntimeError("Execution lock scientific specification drift")
    for k, v in _current_source_hashes().items():
        if lock.get(k) != v:
            raise RuntimeError(f"Execution lock code hash drift: {k}")
    if lock.get("prelock_spec_sha256") != sha256_file(PRELOCK_SPEC):
        raise RuntimeError("Execution lock no longer matches pre-lock scientific spec")
    if lock.get("preflight_audit_sha256") != sha256_file(PREFLIGHT_AUDIT):
        raise RuntimeError("Execution lock no longer matches preflight audit")
    if lock.get("pilot_audit_sha256") != sha256_file(PILOT_AUDIT):
        raise RuntimeError("Execution lock no longer matches technical pilot")
    eng = lock.get("engineering_config", {})
    if int(eng.get("micro_batch", 0)) * int(eng.get("grad_accum", 0)) != int(
        ENGINEERING_POLICY["effective_batch_size"]
    ):
        raise RuntimeError("Locked engineering config does not preserve effective batch size")
    strict_seed_everything(int(SCIENTIFIC_SPEC["screen_seed"]))
    runtime_fingerprint(strict=True)
    runner, runtime, common = _paths()
    assert_no_protected_test_paths([runner, runtime, common])
    if verify_weights:
        for b in SCIENTIFIC_SPEC["backbones"]:
            local_weight_sha256(b, local_files_only=True)
    return lock


def exact_resume_self_test() -> Dict[str, object]:
    """CPU synthetic test: uninterrupted and interrupted+resumed states must be bit-identical."""
    import copy
    import torch
    import torch.nn as nn

    device = torch.device("cpu")
    micro, accum = 2, 3
    n = 11
    x = torch.arange(n * 5, dtype=torch.float32).reshape(n, 5) / 37.0
    y = (torch.arange(n) % 2).float()

    def make_objects(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(5, 7), nn.GELU(), nn.Dropout(0.30), nn.Linear(7, 1)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
        return model, opt, sched

    def run(model, opt, sched, *, start=None, interrupt_after=None):
        if start is None:
            epoch0, batch0, updates0, loss0, seen0 = 0, 0, 0, 0.0, 0
        else:
            epoch0 = int(start["epoch"])
            batch0 = int(start["next_batch"])
            updates0 = int(start["updates"])
            loss0 = float(start["loss_sum"])
            seen0 = int(start["seen"])
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_seen = 0
        for epoch in range(epoch0, 2):
            rng = np.random.default_rng(9001 + epoch)
            perm = np.arange(n, dtype=int)
            rng.shuffle(perm)
            nb = math.ceil(n / micro)
            b0 = batch0 if epoch == epoch0 else 0
            loss_sum = loss0 if (epoch == epoch0 and b0 > 0) else 0.0
            seen = seen0 if (epoch == epoch0 and b0 > 0) else 0
            for bi in range(b0, nb):
                sl = perm[bi * micro : min(n, (bi + 1) * micro)]
                logits = model(x[sl]).squeeze(-1)
                raw = torch.nn.functional.binary_cross_entropy_with_logits(logits, y[sl])
                group_n = _group_example_count(n, micro, accum, bi)
                (raw * (len(sl) / float(group_n))).backward()
                loss_sum += float(raw.detach()) * len(sl)
                seen += len(sl)
                group_end = min(nb, ((bi // accum) + 1) * accum)
                if bi + 1 != group_end:
                    continue
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                updates0 += 1
                if interrupt_after is not None and updates0 == interrupt_after:
                    next_b = bi + 1
                    return {
                        "paused": True,
                        "epoch": epoch,
                        "next_batch": next_b,
                        "updates": updates0,
                        "loss_sum": loss_sum,
                        "seen": seen,
                        "model": copy.deepcopy(model.state_dict()),
                        "optimizer": copy.deepcopy(opt.state_dict()),
                        "scheduler": copy.deepcopy(sched.state_dict()),
                        "rng": capture_rng_state(),
                    }
            total_loss += loss_sum
            total_seen += seen
            batch0, loss0, seen0 = 0, 0.0, 0
        return {
            "paused": False,
            "model": copy.deepcopy(model.state_dict()),
            "optimizer": copy.deepcopy(opt.state_dict()),
            "scheduler": copy.deepcopy(sched.state_dict()),
            "mean_loss": total_loss / max(1, total_seen),
        }

    seed = 123456
    m1, o1, s1 = make_objects(seed)
    full = run(m1, o1, s1)

    m2, o2, s2 = make_objects(seed)
    paused = run(m2, o2, s2, interrupt_after=2)
    if not paused["paused"]:
        raise RuntimeError("Synthetic resume self-test failed to create interruption")

    # Rebuild objects (consumes RNG), then restore all serialized state followed by RNG.
    m3, o3, s3 = make_objects(seed)
    m3.load_state_dict(paused["model"], strict=True)
    o3.load_state_dict(paused["optimizer"])
    s3.load_state_dict(paused["scheduler"])
    restore_rng_state(paused["rng"])
    resumed = run(m3, o3, s3, start=paused)

    unequal = [k for k in full["model"] if not torch.equal(full["model"][k], resumed["model"][k])]
    if unequal:
        raise RuntimeError(f"Synthetic exact-resume model mismatch: {unequal}")
    _assert_nested_state_equal(full["optimizer"], resumed["optimizer"], "synthetic.optimizer")
    _assert_nested_state_equal(full["scheduler"], resumed["scheduler"], "synthetic.scheduler")
    return {
        "status": "PASS",
        "bit_exact_model_state": True,
        "bit_exact_optimizer_state": True,
        "bit_exact_scheduler_state": True,
        "interrupted_after_optimizer_updates": 2,
    }


def _write_or_verify_prelock_spec():
    runner, runtime, common = _paths()
    hashes = source_hashes(runner, runtime, common)
    frozen_lock = LOCKS / "STAGE5A_FROZEN_SCREEN_EXECUTION_LOCK_v1.0.json"
    frozen_summary = RESULTS / "STAGE5A1_FROZEN_SUMMARY.csv"
    if not frozen_lock.exists() or not frozen_summary.exists():
        raise RuntimeError("Stage 5A-1 frozen lock/summary missing")
    obj = {
        "stage": "5A-2",
        "name": "pre-lock scientific specification for full 2x2x2 PEFT factorial",
        "created_before_stage5a2_scientific_results": True,
        "scientific_protocol_changed_from_original_last4_plan": True,
        "change_reason": "Pre-result literature-backed bounded depth factor: last4 versus last16; no other PEFT expansion",
        "scientific_spec": SCIENTIFIC_SPEC,
        "scientific_spec_sha256": scientific_spec_sha256(),
        "frozen_screen_lock_sha256": sha256_file(frozen_lock),
        "frozen_summary_sha256": sha256_file(frozen_summary),
        "dev_manifest_sha256": sha256_file(CACHE / "DEV_MANIFEST.csv"),
        **hashes,
        "protected_test_loaded": False,
    }
    if PRELOCK_SPEC.exists():
        old = read_json(PRELOCK_SPEC)
        if old != obj:
            raise RuntimeError(
                f"Existing pre-lock scientific spec differs from current code/spec: {PRELOCK_SPEC}. "
                "Do not overwrite it silently; make a new versioned amendment."
            )
    else:
        atomic_json(PRELOCK_SPEC, obj)
    return obj


def run_preflight(offline: bool):
    assert_cublas_workspace()
    ensure_dirs(); ensure_runtime_dirs()
    if (LOCKS / "STAGE5A_PEFT_FINALISTS_EXECUTION_LOCK_v1.0.json").exists():
        raise RuntimeError("Legacy v1.0 PEFT lock exists. Do not mix it with the pre-result v1.1 factorial amendment.")
    strict_seed_everything(int(SCIENTIFIC_SPEC["screen_seed"]))
    fp = runtime_fingerprint(strict=True)
    runner, runtime, common = _paths()
    assert_no_protected_test_paths([runner, runtime, common])

    manifest = CACHE / "DEV_MANIFEST.csv"
    if sha256_file(manifest) != EXPECTED_DEV_MANIFEST_SHA256:
        raise RuntimeError("Development manifest SHA drift")
    rows = load_dev_manifest()
    y = labels_from_manifest(rows)
    if (len(y), int(y.sum())) != (7121, 341):
        raise RuntimeError("Development cohort drift")

    prelock = _write_or_verify_prelock_spec()
    self_test = exact_resume_self_test()

    module_audit = []
    import torch
    for b in SCIENTIFIC_SPEC["backbones"]:
        weight = local_weight_sha256(b, local_files_only=offline)
        tok, base, cfg, provenance = load_backbone_model(
            b,
            dtype=torch.bfloat16,
            local_files_only=offline,
            low_cpu_mem_usage=True,
        )
        n_layers = int(base.config.num_hidden_layers)
        for depth in SCIENTIFIC_SPEC["depths"]:
            targets, layers, per_layer = discover_qkv_last_layers(base, int(depth))
            module_audit.append(
                {
                    "backbone": b,
                    "repo": BACKBONES[b]["repo"],
                    "num_hidden_layers": n_layers,
                    "depth": int(depth),
                    "selected_layers": layers,
                    "n_targets": len(targets),
                    "targets": targets,
                    "weight_sha256": weight["sha256"],
                    "status": "PASS",
                }
            )
        del base, tok
        gc.collect()

    obj = {
        "status": "PASS",
        "runner_revision": RUNNER_REVISION,
        "scientific_spec_sha256": scientific_spec_sha256(),
        "prelock_spec_sha256": sha256_file(PRELOCK_SPEC),
        "runtime_fingerprint": fp,
        "exact_resume_self_test": self_test,
        "module_discovery_audit": module_audit,
        "dev_manifest_sha256": sha256_file(manifest),
        "dev_n": len(y),
        "dev_positive": int(y.sum()),
        **_current_source_hashes(),
        "protected_test_loaded": False,
    }
    atomic_json(PREFLIGHT_AUDIT, obj)
    print("=" * 116)
    print("STAGE 5A-2 FACTORIAL PEFT PREFLIGHT: PASS")
    print("=" * 116)
    print("Scientific spec SHA:", scientific_spec_sha256())
    print("Pre-lock spec       :", PRELOCK_SPEC)
    print("Preflight audit     :", PREFLIGHT_AUDIT)
    for r in module_audit:
        print(f"QKV PASS {r['backbone']} last{r['depth']}: layers={r['selected_layers'][0]}..{r['selected_layers'][-1]} targets={r['n_targets']}")
    print("Exact-resume self-test: PASS")
    print("Protected test: NOT LOADED / SEALED")
    return 0


def _pilot_checkpoint_roundtrip(model, head, opt, sched, tmp_path: Path, signature: str, device):
    import copy
    import random as pyrandom
    import torch

    saved_adapter = get_adapter_cpu(model)
    saved_head = state_cpu(head)
    saved_opt = copy.deepcopy(opt.state_dict())
    saved_sched = copy.deepcopy(sched.state_dict())
    saved_rng = capture_rng_state()
    save_train_state(
        tmp_path,
        signature=signature,
        model=model,
        head=head,
        opt=opt,
        sched=sched,
        epoch=0,
        next_batch=0,
        history=[],
        best_ap=-1.0,
        best_epoch=0,
        no_improve=0,
        loss_sum=0.0,
        seen=0,
        global_updates=2,
        completed=False,
    )

    # Deliberately perturb every major resumable state class; loading must restore
    # adapter/head/optimizer/scheduler/RNG exactly.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.125)
                break
        for p in head.parameters():
            p.add_(0.125)
            break
        perturbed_opt = False
        for st in opt.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    v.add_(1)
                    perturbed_opt = True
                    break
            if perturbed_opt:
                break
    # Scheduler and RNG perturbations.
    sched.step()
    _ = pyrandom.random()
    _ = np.random.random()
    _ = torch.rand(3)
    if torch.cuda.is_available():
        _ = torch.rand(3, device=device)

    load_train_state(tmp_path, signature=signature, model=model, head=head, opt=opt, sched=sched, device=device)
    after_adapter = get_adapter_cpu(model)
    after_head = state_cpu(head)
    after_opt = opt.state_dict()
    after_sched = sched.state_dict()
    after_rng = capture_rng_state()

    _assert_nested_state_equal(saved_adapter, after_adapter, "pilot.adapter")
    _assert_nested_state_equal(saved_head, after_head, "pilot.head")
    _assert_nested_state_equal(saved_opt, after_opt, "pilot.optimizer")
    _assert_nested_state_equal(saved_sched, after_sched, "pilot.scheduler")
    _assert_nested_state_equal(saved_rng, after_rng, "pilot.rng")
    return True


def load_pilot_sequences_without_labels():
    """Read only row_index/sequence/length fields for the technical pilot.

    The manifest file contains labels, but this function never reads the label
    field into the pilot data structure and no label-dependent operation is
    performed.
    """
    out = []
    manifest = CACHE / "DEV_MANIFEST.csv"
    with manifest.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"row_index", "sequence", "length"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise RuntimeError(f"Pilot manifest fields missing: {sorted(missing)}")
        for r in reader:
            out.append(
                {
                    "row_index": int(r["row_index"]),
                    "sequence": r["sequence"],
                    "length": int(r["length"]),
                }
            )
    if len(out) != 7121:
        raise RuntimeError(f"Pilot manifest row-count drift: {len(out)}")
    return out

def run_label_blind_pilot(offline: bool):
    assert_cublas_workspace()
    ensure_dirs(); ensure_runtime_dirs()
    if EXECUTION_LOCK.exists():
        raise RuntimeError("Execution lock already exists; technical pilot cannot change engineering parameters after lock")
    _verify_prelock_current()
    _verify_preflight_current()
    strict_seed_everything(888888)
    runtime_fingerprint(strict=True)

    # Build a pilot-only view containing sequence/length/row index, never labels.
    rows = load_pilot_sequences_without_labels()
    longest = sorted(rows, key=lambda r: (-int(r["length"]), int(r["row_index"])))
    pilot_rows = longest[: int(ENGINEERING_POLICY["pilot_sequence_count"])]
    seqs_all = [r["sequence"] for r in pilot_rows]

    branch = dict(ENGINEERING_POLICY["worst_case_branch"])
    effective = int(ENGINEERING_POLICY["effective_batch_size"])
    attempts = []
    selected = None

    import torch
    import torch.nn.functional as F

    for micro in ENGINEERING_POLICY["pilot_micro_batch_candidates"]:
        micro = int(micro)
        if effective % micro != 0:
            continue
        accum = effective // micro
        print(f"PILOT TRY {branch['backbone']} r={branch['rank']} last{branch['depth']} micro={micro} accum={accum}")
        built = None
        gpu_mon = None
        model = head = tok = opt = sched = params = None
        try:
            strict_seed_everything(888888)
            device = torch.device("cuda")
            reset_cuda_peak()
            gpu_mon = ProcessGPUMonitor().start()
            built = build_model(
                str(branch["backbone"]), int(branch["rank"]), int(branch["depth"]), device, local_files_only=offline
            )
            model, head, tok, dtype = built["model"], built["head"], built["tok"], built["dtype"]
            params = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=float(SCIENTIFIC_SPEC["lr"]), weight_decay=float(SCIENTIFIC_SPEC["weight_decay"]))
            total_updates = int(ENGINEERING_POLICY["pilot_optimizer_updates"])
            sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(total_updates, 1))
            opt.zero_grad(set_to_none=True)
            t0 = time.time()
            cursor = 0
            for upd in range(total_updates):
                group = seqs_all[cursor : cursor + effective]
                if len(group) < effective:
                    group = (group + seqs_all)[:effective]
                cursor = (cursor + effective) % max(1, len(seqs_all))
                for mi in range(0, effective, micro):
                    seqs = group[mi : mi + micro]
                    logits = forward_logits(tok, model, head, seqs, device, dtype)
                    # Synthetic targets only; true BBBP labels are never accessed.
                    target = (torch.arange(len(seqs), device=device, dtype=torch.float32) + mi + upd) % 2
                    raw = F.binary_cross_entropy_with_logits(logits.float(), target)
                    (raw * (len(seqs) / float(effective))).backward()
                torch.nn.utils.clip_grad_norm_(params, float(SCIENTIFIC_SPEC["max_grad_norm"]))
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

            elapsed = time.time() - t0
            peak_alloc = current_cuda_peak_mib()
            peak_smi = gpu_mon.close(); gpu_mon = None
            signature = canonical_json_sha256(
                {"pilot": branch, "micro": micro, "accum": accum, "runner": RUNNER_REVISION}
            )
            ck = AUDITS / "peft_pilot_v1_1" / "REAL_CHECKPOINT_ROUNDTRIP.pt"
            ck.parent.mkdir(parents=True, exist_ok=True)
            _pilot_checkpoint_roundtrip(model, head, opt, sched, ck, signature, device)

            attempt = {
                "status": "PASS",
                "micro_batch": micro,
                "grad_accum": accum,
                "effective_batch_size": effective,
                "peak_cuda_allocated_mib": float(peak_alloc),
                "peak_nvidia_smi_mib": float(peak_smi),
                "elapsed_seconds_for_updates": float(elapsed),
                "optimizer_updates": total_updates,
                "trainable_parameters": int(built["trainable"]),
                "total_parameters": int(built["total"]),
                "selected_layers": built["layers"],
                "n_target_modules": len(built["targets"]),
                "checkpoint_roundtrip": "PASS",
            }
            attempts.append(attempt)
            selected = attempt
            print(
                f"PILOT PASS micro={micro} accum={accum} allocated={peak_alloc:.0f} MiB "
                f"nvidia-smi={peak_smi:.0f} MiB trainable={built['trainable']:,}"
            )
            break
        except RuntimeError as e:
            is_oom = "out of memory" in str(e).lower()
            attempts.append(
                {
                    "status": "OOM" if is_oom else "ERROR",
                    "micro_batch": micro,
                    "grad_accum": accum,
                    "effective_batch_size": effective,
                    "error": str(e),
                }
            )
            if not is_oom:
                raise
            print(f"PILOT OOM micro={micro}; trying the next predeclared smaller microbatch", flush=True)
        finally:
            if gpu_mon is not None:
                gpu_mon.close()
            model = head = tok = opt = sched = params = None
            built = None
            gc.collect()
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    if selected is None:
        obj = {
            "status": "TECHNICAL_NO_GO",
            "true_labels_used": False,
            "label_dependent_operations": False,
            "worst_case_branch": branch,
            "attempts": attempts,
            "scientific_spec_sha256": scientific_spec_sha256(),
            "preflight_audit_sha256": sha256_file(PREFLIGHT_AUDIT),
            **_current_source_hashes(),
            "protected_test_loaded": False,
        }
        atomic_json(PILOT_AUDIT, obj)
        raise RuntimeError("Worst-case E2_650 r4 last16 did not fit under any predeclared microbatch candidate")

    obj = {
        "status": "PASS",
        "pilot_type": "label-blind worst-case technical feasibility",
        "true_labels_used": False,
        "label_dependent_operations": False,
        "selection_rule": "largest feasible predeclared microbatch while preserving effective batch size 32",
        "worst_case_branch": branch,
        "attempts": attempts,
        "selected_engineering_config": {
            "micro_batch": int(selected["micro_batch"]),
            "grad_accum": int(selected["grad_accum"]),
            "effective_batch_size": effective,
            "eval_batch_size": int(selected["micro_batch"]) * int(ENGINEERING_POLICY["eval_batch_multiplier"]),
        },
        "scientific_spec_sha256": scientific_spec_sha256(),
        "prelock_spec_sha256": sha256_file(PRELOCK_SPEC),
        "preflight_audit_sha256": sha256_file(PREFLIGHT_AUDIT),
        **_current_source_hashes(),
        "protected_test_loaded": False,
    }
    atomic_json(PILOT_AUDIT, obj)
    print("=" * 116)
    print("STAGE 5A-2 LABEL-BLIND WORST-CASE PEFT PILOT: PASS")
    print("=" * 116)
    print("Selected engineering:", obj["selected_engineering_config"])
    print("Pilot audit         :", PILOT_AUDIT)
    print("True BBBP labels used: NO")
    print("Protected test       : NOT LOADED / SEALED")
    return 0


def _load_and_validate_pilot_for_lock():
    if not PILOT_AUDIT.exists():
        raise RuntimeError("Missing technical pilot audit")
    d = read_json(PILOT_AUDIT)
    if (
        d.get("status") != "PASS"
        or d.get("true_labels_used") is not False
        or d.get("label_dependent_operations") is not False
    ):
        raise RuntimeError("Technical pilot is not a label-independent PASS")
    for k, v in _current_source_hashes().items():
        if d.get(k) != v:
            raise RuntimeError(f"Pilot code hash drift for {k}")
    return d


def run_scientific(mode: str, seeds, branches, offline: bool = False):
    from sklearn.model_selection import StratifiedKFold

    lock = validate_execution_lock(verify_weights=True)
    rows = load_dev_manifest()
    y = labels_from_manifest(rows)
    if (len(y), int(y.sum())) != (7121, 341):
        raise RuntimeError("Development cohort drift")
    expected_branches = {(b["backbone"], int(b["rank"]), int(b["depth"])) for b in lock["branches"]}
    requested_branches = {(b, int(r), int(d)) for b, r, d in branches}
    if mode == "screen" and requested_branches != expected_branches:
        raise RuntimeError("Screen branches do not equal the complete locked 2x2x2 factorial")

    requested = []
    for seed in seeds:
        outer = StratifiedKFold(
            n_splits=int(SCIENTIFIC_SPEC["outer_folds"]), shuffle=True, random_state=int(seed)
        )
        splits = list(outer.split(np.zeros(len(y)), y))
        for fold, (tr, va) in enumerate(splits, 1):
            for b, r, d in branches:
                requested.append((int(seed), fold, b, int(r), int(d), tr, va))

    pending = []
    execution_lock_sha = sha256_file(EXECUTION_LOCK)
    for x in requested:
        jp, npz, _ = task_result_paths(mode, x[0], x[1], x[2], x[3], x[4])
        if not _validate_existing_result(jp, npz, execution_lock_sha, config_key(x[2], x[3], x[4])):
            pending.append(x)
    print(
        f"Outer evaluations: {len(requested)} requested, {len(pending)} pending, "
        f"{len(requested)-len(pending)} reusable. Each new outer evaluation uses 3 inner threshold fits + 1 outer fit.",
        flush=True,
    )

    t0, new = time.time(), 0
    with GracefulStop() as stop:
        for ti, (seed, fold, b, r, d, tr, va) in enumerate(requested, 1):
            jp, npz, _ = task_result_paths(mode, seed, fold, b, r, d)
            if _validate_existing_result(jp, npz, execution_lock_sha, config_key(b, r, d)):
                print(f"[{ti:03d}/{len(requested):03d}] REUSE {mode} seed={seed} fold={fold} {b} r={r} last{d}")
                continue
            print("\n" + "-" * 116)
            print(
                f"[{ti:03d}/{len(requested):03d}] START {mode} seed={seed} fold={fold}/5 "
                f"backbone={b} rank={r} depth=last{d} train={len(tr)} val={len(va)}"
            )
            print("-" * 116)
            status = run_outer_evaluation(
                mode=mode,
                seed=seed,
                fold=fold,
                backbone=b,
                rank=r,
                depth=d,
                tr=tr,
                va=va,
                rows=rows,
                y=y,
                stop=stop,
                lock=lock,
                offline=offline,
            )
            if status == "PAUSE" or stop.stop:
                print(
                    "SAFE PAUSE COMPLETE. Re-run the same command; the current nested PEFT task resumes/reuses from its last safe artifact.",
                    flush=True,
                )
                return 130
            if status == "PASS":
                new += 1
                elapsed = time.time() - t0
                eta = (len(pending) - new) * (elapsed / max(1, new))
                print(f"GLOBAL elapsed={hms(elapsed)} | rough ETA={hms(eta)}", flush=True)

    aggregate_peft(lock)
    return 0


def create_confirm_lock():
    lock = validate_execution_lock(verify_weights=False)
    aggregate_peft(lock)
    if not PEFT_SUMMARY.exists():
        raise RuntimeError("No Stage 5A-2 factorial screen summary")
    with PEFT_SUMMARY.open() as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "screen"]
    expected_keys = {b["key"] for b in lock["branches"]}
    got_keys = {r["configuration_key"] for r in rows}
    if got_keys != expected_keys:
        raise RuntimeError(f"Screen configuration set incomplete/drifted: got={sorted(got_keys)} expected={sorted(expected_keys)}")
    if any(int(r["outer_evaluations"]) != 5 for r in rows):
        raise RuntimeError("Each of the eight screen configurations must have exactly five seed-101 outer evaluations")
    rows.sort(
        key=lambda r: (
            -float(r["mcc_mean"]),
            -float(r["auprc_mean"]),
            -float(r["auroc_mean"]),
            float(r["mcc_sd"]),
            r["configuration_key"],
        )
    )
    win = rows[0]
    if CONFIRMATION_LOCK.exists():
        raise RuntimeError(f"Confirmation lock already exists: {CONFIRMATION_LOCK}")
    obj = {
        "stage": "5A-2-confirm",
        "lock_version": LOCK_VERSION,
        "created_before_confirmation_results": True,
        "execution_lock_sha256": sha256_file(EXECUTION_LOCK),
        "screen_summary_sha256": sha256_file(PEFT_SUMMARY),
        "screen_outer_metrics_sha256": sha256_file(PEFT_OUTER_METRICS),
        "screen_oof_sha256": sha256_file(PEFT_OOF),
        "winner_rule": SCIENTIFIC_SPEC["selection_rule"],
        "screen_ranking": [dict(r) for r in rows],
        "winner": {
            "backbone": win["backbone"],
            "rank": int(win["rank"]),
            "depth": int(win["depth"]),
            "configuration_key": win["configuration_key"],
        },
        "confirmation_seeds": SCIENTIFIC_SPEC["confirmation_seeds"],
        "outer_folds": SCIENTIFIC_SPEC["outer_folds"],
        "scientific_spec_sha256": scientific_spec_sha256(),
        "protected_test_loaded": False,
    }
    atomic_json(CONFIRMATION_LOCK, obj)
    print("=" * 116)
    print("STAGE 5A-2 PEFT CONFIRMATION LOCK: PASS")
    print("=" * 116)
    print(
        "Seed-101 ranking:",
        [(r["configuration_key"], round(float(r["mcc_mean"]), 4)) for r in rows],
    )
    print("Winner       :", obj["winner"])
    print("Confirmation :", obj["confirmation_seeds"])
    print("Lock SHA256  :", sha256_file(CONFIRMATION_LOCK))
    print("Protected test: SEALED")
    return 0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preflight-only", action="store_true")
    g.add_argument("--pilot-only", action="store_true")
    g.add_argument("--screen", action="store_true")
    g.add_argument("--lock-confirmation", action="store_true")
    g.add_argument("--confirm", action="store_true")
    g.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    ensure_dirs(); ensure_runtime_dirs()

    if args.self_test_only:
        assert_cublas_workspace()
        strict_seed_everything(101)
        print(json.dumps(exact_resume_self_test(), indent=2))
        return 0
    if args.preflight_only:
        return run_preflight(args.offline)
    if args.pilot_only:
        return run_label_blind_pilot(args.offline)

    lock = validate_execution_lock(verify_weights=True)
    branches = [(b["backbone"], int(b["rank"]), int(b["depth"])) for b in lock["branches"]]
    print("=" * 116)
    print("STAGE 5A-2 FULL-FACTORIAL MODERN SEQUENCE PEFT GATE v1.1")
    print("=" * 116)
    print("Branches        :", [config_key(*x) for x in branches])
    print("Screen          : seed 101 × 5 outer folds = 40 outer evaluations")
    print("Threshold       : 3-fold inner OOF MCC inside each outer-training partition")
    print("Loss            : weighted BCE only")
    print("Engineering     :", lock["engineering_config"])
    print("Protected test  : NOT LOADED / no protected-test path exists in this runner")

    if args.screen:
        return run_scientific("screen", [int(SCIENTIFIC_SPEC["screen_seed"])], branches, args.offline)
    if args.lock_confirmation:
        return create_confirm_lock()
    if args.confirm:
        if not CONFIRMATION_LOCK.exists():
            raise RuntimeError("Run --lock-confirmation before confirmation")
        c = read_json(CONFIRMATION_LOCK)
        if c.get("execution_lock_sha256") != sha256_file(EXECUTION_LOCK):
            raise RuntimeError("Confirmation lock does not bind the current execution lock")
        win = c["winner"]
        return run_scientific(
            "confirm",
            [int(x) for x in c["confirmation_seeds"]],
            [(win["backbone"], int(win["rank"]), int(win["depth"]))],
            args.offline,
        )
    raise RuntimeError("Unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
