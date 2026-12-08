#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from stage5a_common_v1 import (
    BACKBONES,
    CACHE,
    GracefulStop,
    ProcessGPUMonitor,
    binary_metrics,
    choose_threshold_mcc,
    current_cuda_peak_mib,
    ensure_dirs,
    hms,
    labels_from_manifest,
    load_backbone_model,
    load_dev_manifest,
    make_sparse_dual_pool_head,
    reset_cuda_peak,
    residue_mask_from_tokens,
    sha256_file,
    state_cpu,
)
import stage5a3_exact_control_runtime_v1_1 as rt
from stage5a3_exact_control_runtime_v1_1 import *

RUNNER_REVISION = "1.1-exact-live-nolora-protocol-control"


def _paths() -> Tuple[Path, Path, Path]:
    runner = Path(__file__).resolve()
    runtime = Path(rt.__file__).resolve()
    common = runner.parent / "stage5a_common_v1.py"
    return runner, runtime, common


def _source_hashes() -> Dict[str, str]:
    runner, runtime, common = _paths()
    return {
        "runner_sha256": sha256_file(runner),
        "runtime_sha256": sha256_file(runtime),
        "common_sha256": sha256_file(common),
    }


def _assert_common_hash() -> None:
    got = sha256_file(_paths()[2])
    if got != EXPECTED_COMMON_SHA256:
        raise RuntimeError(f"Historical common helper SHA drift: {got} != {EXPECTED_COMMON_SHA256}")


def atomic_npz(path: Path, **arrays) -> None:
    """Crash-safe NPZ write: bytes are fsync'ed before atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def repair_orphan_pair(json_path: Path, npz_path: Path, label: str) -> None:
    """Delete only an incomplete artifact pair; never alter a complete scientific result."""
    if json_path.exists() == npz_path.exists():
        return
    orphan = json_path if json_path.exists() else npz_path
    print(f"      RECOVER incomplete {label}: removing orphan {orphan}", flush=True)
    orphan.unlink()


def _group_example_count(n_examples: int, micro: int, accum: int, batch_index: int) -> int:
    nb = math.ceil(n_examples / micro)
    group_start = (batch_index // accum) * accum
    group_end = min(nb, group_start + accum)
    count = 0
    for bi in range(group_start, group_end):
        a, b = bi * micro, min(n_examples, (bi + 1) * micro)
        count += max(0, b - a)
    if count <= 0:
        raise RuntimeError("Internal accumulation-group size invariant failed")
    return count


def make_lr_lambda(total_updates: int, warmup_updates: int):
    # Byte-for-byte mathematical form used by Stage 5A-2 v1.1.
    def f(step):
        if step < warmup_updates:
            return max(1e-3, (step + 1) / max(1, warmup_updates))
        prog = (step - warmup_updates) / max(1, total_updates - warmup_updates)
        return max(0.05, 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))
    return f


def split_fit_cal(indices, y, random_state: int):
    from sklearn.model_selection import StratifiedShuffleSplit
    indices = np.asarray(indices, dtype=int)
    frac = float(SCIENTIFIC_SPEC["early_stopping"]["calibration_fraction"])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=int(random_state))
    fit_rel, cal_rel = next(sss.split(np.zeros(len(indices)), y[indices]))
    fit_idx, cal_idx = indices[fit_rel], indices[cal_rel]
    if len(set(map(int, fit_idx)).intersection(map(int, cal_idx))) != 0:
        raise RuntimeError("fit/cal overlap")
    if len(fit_idx) + len(cal_idx) != len(indices):
        raise RuntimeError("fit/cal coverage mismatch")
    return fit_idx, cal_idx


def build_exact_nolora_control(backbone: str, device):
    """Match Stage5A2 live ESM2 path while removing only LoRA trainables."""
    import torch

    if backbone not in SCIENTIFIC_SPEC["backbones"]:
        raise RuntimeError(f"Backbone outside Stage 5A-3 diagnostic: {backbone}")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok, model, resolved_cfg, provenance = load_backbone_model(
        backbone,
        dtype=dtype,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    if int(model.config.hidden_size) != int(BACKBONES[backbone]["expected_hidden"]):
        raise RuntimeError(f"{backbone}: hidden-size drift")
    for p in model.parameters():
        p.requires_grad_(False)
    model = model.to(device)
    base_trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if base_trainable:
        raise RuntimeError(f"No-LoRA control has trainable backbone parameters: {base_trainable[:20]}")

    head_cfg = SCIENTIFIC_SPEC["head"]
    head = make_sparse_dual_pool_head(
        int(model.config.hidden_size),
        dropout=float(head_cfg["dropout"]),
        hidden_head=int(head_cfg["hidden_head"]),
    ).to(device)
    head_trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    if head_trainable <= 0:
        raise RuntimeError("Diagnostic head has no trainable parameters")

    return {
        "tok": tok,
        "model": model,
        "head": head,
        "dtype": dtype,
        "config_provenance": provenance,
        "base_trainable_parameters": 0,
        "head_trainable_parameters": int(head_trainable),
        "base_total_parameters": int(sum(p.numel() for p in model.parameters())),
    }


def forward_logits(tok, model, head, seqs, device, dtype):
    """Same token/mask/autocast path as Stage5A2; base has no trainable parameters."""
    import torch
    toks = tok(seqs, padding=True, truncation=False, return_tensors="pt")
    input_ids = toks["input_ids"].to(device)
    att = toks["attention_mask"].to(device)
    rmask = residue_mask_from_tokens(input_ids, att, tok)
    expected = torch.tensor([len(s) for s in seqs], device=device)
    if not torch.equal(rmask.sum(1), expected):
        raise RuntimeError(f"Residue-token mismatch: got {rmask.sum(1).tolist()} expected {expected.tolist()}")
    with torch.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
        # no_grad changes only graph construction; train/eval mode and stochastic
        # behavior remain exactly whatever the caller set on the frozen encoder.
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=att, return_dict=True)
        logits, _ = head(out.last_hidden_state, rmask)
    return logits


def predict_sequences(tok, model, head, rows, indices, device, dtype, batch_size=16):
    import torch
    model.eval(); head.eval(); probs, ids = [], []
    with torch.inference_mode():
        for s in range(0, len(indices), batch_size):
            sl = np.asarray(indices[s:s + batch_size], dtype=int)
            seqs = [rows[int(i)]["sequence"] for i in sl]
            logits = forward_logits(tok, model, head, seqs, device, dtype)
            probs.extend(torch.sigmoid(logits).float().cpu().numpy().tolist())
            ids.extend(sl.tolist())
    return np.asarray(ids, dtype=int), np.asarray(probs, dtype=float)


def _state_equal(a, b, path="state"):
    import torch
    if torch.is_tensor(a):
        if not torch.equal(a.cpu(), b.cpu()): raise RuntimeError(f"State mismatch at {path}")
        return
    if isinstance(a, dict):
        if set(a) != set(b): raise RuntimeError(f"State key mismatch at {path}")
        for k in a: _state_equal(a[k], b[k], f"{path}.{k}")
        return
    if isinstance(a, (list, tuple)):
        if len(a) != len(b): raise RuntimeError(f"State length mismatch at {path}")
        for i, (x, y) in enumerate(zip(a, b)): _state_equal(x, y, f"{path}[{i}]")
        return
    if isinstance(a, np.ndarray):
        if not np.array_equal(a, b): raise RuntimeError(f"NumPy state mismatch at {path}")
        return
    if a != b: raise RuntimeError(f"State mismatch at {path}: {a!r} != {b!r}")


def save_train_state(path: Path, *, signature: str, head, opt, sched, epoch, next_batch, history,
                     best_ap, best_epoch, no_improve, loss_sum, seen, global_updates, completed):
    atomic_torch_save(path, {
        "revision": RUNNER_REVISION,
        "signature": signature,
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
    })


def load_train_state(path: Path, *, signature: str, head, opt, sched, device):
    import torch
    st = torch.load(path, map_location="cpu", weights_only=False)
    if st.get("revision") != RUNNER_REVISION or st.get("signature") != signature:
        raise RuntimeError(f"Incompatible diagnostic checkpoint: {path}")
    head.load_state_dict(st["head"], strict=True)
    opt.load_state_dict(st["optimizer"])
    for state in opt.state.values():
        for k, v in state.items():
            if torch.is_tensor(v): state[k] = v.to(device)
    sched.load_state_dict(st["scheduler"])
    restore_rng_state(st["rng_state"])
    return st


def _best_save(path: Path, signature: str, head, epoch: int, ap: float):
    atomic_torch_save(path, {
        "revision": RUNNER_REVISION,
        "signature": signature,
        "head": state_cpu(head),
        "epoch": int(epoch),
        "cal_auprc": float(ap),
    })


def _best_load(path: Path, signature: str, head):
    import torch
    if not path.exists(): raise RuntimeError(f"Missing best-state checkpoint: {path}")
    d = torch.load(path, map_location="cpu", weights_only=False)
    if d.get("revision") != RUNNER_REVISION or d.get("signature") != signature:
        raise RuntimeError("Best-state signature/revision mismatch")
    head.load_state_dict(d["head"], strict=True)
    return d


def task_signature(*, execution_lock_sha, role, backbone, seed, train_idx, cal_idx):
    return canonical_json_sha256({
        "revision": RUNNER_REVISION,
        "execution_lock_sha256": execution_lock_sha,
        "role": role,
        "backbone": backbone,
        "model_weight_sha256": EXPECTED_MODEL_WEIGHT_SHA256[backbone],
        "seed": int(seed),
        "train_sha": index_sha256(train_idx),
        "cal_sha": index_sha256(cal_idx),
        "micro": int(SCIENTIFIC_SPEC["micro_batch"]),
        "accum": int(SCIENTIFIC_SPEC["grad_accum"]),
        "scientific_spec_sha256": scientific_spec_sha256(),
    })


def train_control_fit(*, backbone, rows, y, train_idx, cal_idx, seed, task_ck: Path, stop,
                      execution_lock_sha, role):
    import torch
    import torch.nn as nn
    from sklearn.metrics import average_precision_score

    strict_seed_everything(seed)
    device = torch.device("cuda")
    built = build_exact_nolora_control(backbone, device)
    tok, model, head, dtype = built["tok"], built["model"], built["head"], built["dtype"]
    params = [p for p in head.parameters() if p.requires_grad]

    train_idx = np.asarray(train_idx, dtype=int); cal_idx = np.asarray(cal_idx, dtype=int)
    npos = int(y[train_idx].sum()); nneg = len(train_idx) - npos
    if npos <= 0 or nneg <= 0:
        raise RuntimeError(f"Degenerate fit labels: npos={npos} nneg={nneg}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([nneg / npos], device=device))
    opt = torch.optim.AdamW(params, lr=float(SCIENTIFIC_SPEC["lr"]), weight_decay=float(SCIENTIFIC_SPEC["weight_decay"]))
    micro = int(SCIENTIFIC_SPEC["micro_batch"]); accum = int(SCIENTIFIC_SPEC["grad_accum"]); epochs = int(SCIENTIFIC_SPEC["epochs"])
    nb0 = math.ceil(len(train_idx) / micro); updates_per_epoch = math.ceil(nb0 / accum); total_updates = updates_per_epoch * epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(total_updates, max(1, int(0.1 * total_updates))))
    signature = task_signature(
        execution_lock_sha=execution_lock_sha, role=role, backbone=backbone, seed=seed,
        train_idx=train_idx, cal_idx=cal_idx,
    )

    task_ck.mkdir(parents=True, exist_ok=True)
    state_path = task_ck / "TRAIN_STATE.pt"; best_path = task_ck / "BEST_STATE.pt"
    start_epoch, start_batch = 0, 0
    history: List[Dict[str, float]] = []
    best_ap, best_epoch, no_improve = -1.0, 0, 0
    partial_loss_sum, partial_seen, global_updates = 0.0, 0, 0
    completed_checkpoint = False
    if state_path.exists():
        st = load_train_state(state_path, signature=signature, head=head, opt=opt, sched=sched, device=device)
        start_epoch = int(st["epoch"]); start_batch = int(st["next_batch"]); history = list(st["history"])
        best_ap = float(st["best_ap"]); best_epoch = int(st["best_epoch"]); no_improve = int(st["no_improve"])
        partial_loss_sum = float(st.get("loss_sum", 0.0)); partial_seen = int(st.get("seen", 0))
        global_updates = int(st.get("global_updates", 0)); completed_checkpoint = bool(st.get("completed", False))
        print(
            f"      RESUME {role}: epoch={start_epoch+1}/{epochs} batch={start_batch}/{nb0} "
            f"updates={global_updates} completed={completed_checkpoint}", flush=True
        )

    reset_cuda_peak(); t0 = time.time(); gpu_mon = ProcessGPUMonitor().start(); opt.zero_grad(set_to_none=True)
    try:
        if not completed_checkpoint:
            for epoch in range(start_epoch, epochs):
                rng = np.random.default_rng(seed * 1000003 + epoch * 7919)
                perm = train_idx.copy(); rng.shuffle(perm)
                nb = math.ceil(len(perm) / micro); b0 = start_batch if epoch == start_epoch else 0
                if b0 % accum != 0:
                    raise RuntimeError(f"Unsafe resume batch {b0}; must start at accumulation boundary ({accum})")
                loss_sum = partial_loss_sum if (epoch == start_epoch and b0 > 0) else 0.0
                seen = partial_seen if (epoch == start_epoch and b0 > 0) else 0
                model.train(); head.train(); stop_after_epoch = False

                for bi in range(b0, nb):
                    sl = perm[bi * micro:min(len(perm), (bi + 1) * micro)]
                    seqs = [rows[int(i)]["sequence"] for i in sl]
                    yy = torch.tensor(y[sl], dtype=torch.float32, device=device)
                    logits = forward_logits(tok, model, head, seqs, device, dtype)
                    raw_loss = criterion(logits, yy)
                    group_n = _group_example_count(len(perm), micro, accum, bi)
                    scaled_loss = raw_loss * (len(sl) / float(group_n))
                    scaled_loss.backward()
                    loss_sum += float(raw_loss.detach().float().cpu()) * len(sl); seen += len(sl)

                    group_end = min(nb, ((bi // accum) + 1) * accum)
                    if (bi + 1) != group_end:
                        continue
                    torch.nn.utils.clip_grad_norm_(params, float(SCIENTIFIC_SPEC["max_grad_norm"]))
                    opt.step(); sched.step(); opt.zero_grad(set_to_none=True); global_updates += 1
                    next_b = bi + 1
                    if next_b < nb and (global_updates % 25 == 0 or stop.stop):
                        save_train_state(
                            state_path, signature=signature, head=head, opt=opt, sched=sched,
                            epoch=epoch, next_batch=next_b, history=history, best_ap=best_ap,
                            best_epoch=best_epoch, no_improve=no_improve, loss_sum=loss_sum,
                            seen=seen, global_updates=global_updates, completed=False,
                        )
                    if stop.stop:
                        if next_b < nb:
                            gpu_mon.close()
                            print("      SAFE MID-EPOCH PAUSE CHECKPOINT WRITTEN", flush=True)
                            return None
                        stop_after_epoch = True

                ids, cp = predict_sequences(tok, model, head, rows, cal_idx, device, dtype, int(SCIENTIFIC_SPEC["eval_batch_size"]))
                ap = float(average_precision_score(y[ids], cp)); train_loss = loss_sum / max(1, seen)
                history.append({
                    "epoch": int(epoch + 1), "train_loss": float(train_loss), "cal_auprc": ap,
                    "lr": float(opt.param_groups[0]["lr"]), "global_updates": int(global_updates),
                })
                print(
                    f"      {role} epoch {epoch+1}/{epochs}: train_loss={train_loss:.5f} "
                    f"cal_AUPRC={ap:.5f} best={best_ap:.5f}", flush=True
                )
                if ap > best_ap + 1e-6:
                    best_ap, best_epoch, no_improve = ap, epoch + 1, 0
                    _best_save(best_path, signature, head, best_epoch, best_ap)
                else:
                    no_improve += 1
                early_stop = no_improve >= int(SCIENTIFIC_SPEC["early_stopping"]["patience"])
                is_last = (epoch + 1) >= epochs
                completed_now = bool(early_stop or is_last)
                save_train_state(
                    state_path, signature=signature, head=head, opt=opt, sched=sched,
                    epoch=epoch + 1, next_batch=0, history=history, best_ap=best_ap,
                    best_epoch=best_epoch, no_improve=no_improve, loss_sum=0.0, seen=0,
                    global_updates=global_updates, completed=completed_now,
                )
                start_batch = 0; partial_loss_sum, partial_seen = 0.0, 0
                if early_stop:
                    print(f"      early stop after epoch {epoch+1}; best epoch={best_epoch}", flush=True)
                    break
                if stop_after_epoch:
                    gpu_mon.close()
                    print("      SAFE EPOCH-BOUNDARY PAUSE CHECKPOINT WRITTEN", flush=True)
                    return None

        best = _best_load(best_path, signature, head)
        peak_alloc = current_cuda_peak_mib(); peak_smi = gpu_mon.close()
        return {
            "model": model, "head": head, "tok": tok, "device": device, "dtype": dtype,
            "best_cal_auprc": float(best["cal_auprc"]), "best_epoch": int(best["epoch"]),
            "history": history, "peak_cuda_allocated_mib": float(peak_alloc),
            "peak_nvidia_smi_mib": float(peak_smi), "elapsed_seconds": float(time.time() - t0),
            "base_trainable_parameters": int(built["base_trainable_parameters"]),
            "head_trainable_parameters": int(built["head_trainable_parameters"]),
            "base_total_parameters": int(built["base_total_parameters"]),
            "config_provenance": built["config_provenance"], "task_signature": signature,
        }
    except Exception:
        try: gpu_mon.close()
        except Exception: pass
        raise


def _release_fit(fit) -> None:
    if fit is None: return
    for key in ["model", "head", "tok"]:
        try: del fit[key]
        except Exception: pass
    gc.collect()
    try:
        import torch; torch.cuda.empty_cache()
    except Exception:
        pass


def _inner_dir(outer_seed, outer_fold, backbone):
    return INNER_DIR / f"seed{outer_seed}_fold{outer_fold}_{backbone}"


def inner_oof_threshold(*, outer_seed, outer_fold, backbone, outer_train_idx, rows, y, stop, execution_lock_sha):
    from sklearn.model_selection import StratifiedKFold
    idir = _inner_dir(outer_seed, outer_fold, backbone); idir.mkdir(parents=True, exist_ok=True)
    threshold_json = idir / "THRESHOLD.json"; threshold_npz = idir / "INNER_OOF.npz"
    repair_orphan_pair(threshold_json, threshold_npz, "inner-threshold pair")
    outer_train_idx = np.asarray(outer_train_idx, dtype=int)
    threshold_signature = canonical_json_sha256({
        "revision": RUNNER_REVISION, "execution_lock_sha256": execution_lock_sha,
        "outer_seed": int(outer_seed), "outer_fold": int(outer_fold), "backbone": backbone,
        "outer_train_sha256": index_sha256(outer_train_idx),
        "inner_folds": int(SCIENTIFIC_SPEC["inner_folds_for_threshold"]),
        "scientific_spec_sha256": scientific_spec_sha256(),
    })
    if threshold_json.exists():
        d = read_json(threshold_json); z = np.load(threshold_npz)
        if d.get("threshold_signature") != threshold_signature or d.get("execution_lock_sha256") != execution_lock_sha:
            raise RuntimeError(f"Stale threshold artifact: {threshold_json}")
        zi = z["row_index"].astype(np.int64)
        if len(zi) != len(outer_train_idx) or len(np.unique(zi)) != len(outer_train_idx):
            raise RuntimeError("Cached inner OOF coverage mismatch")
        if set(map(int, zi)) != set(map(int, outer_train_idx)):
            raise RuntimeError("Cached inner OOF row identity mismatch")
        print("        INNER OOF THRESHOLD REUSE", flush=True)
        return float(d["threshold"]), float(d["inner_oof_mcc"]), d

    inner = StratifiedKFold(
        n_splits=int(SCIENTIFIC_SPEC["inner_folds_for_threshold"]), shuffle=True,
        random_state=derive_seed(outer_seed, outer_fold, 30303),
    )
    all_idx, all_prob = [], []
    for inner_fold, (itr_rel, iva_rel) in enumerate(inner.split(np.zeros(len(outer_train_idx)), y[outer_train_idx]), 1):
        itr = outer_train_idx[itr_rel]; iva = outer_train_idx[iva_rel]
        inner_json = idir / f"INNER{inner_fold}.json"; inner_npz = idir / f"INNER{inner_fold}.npz"
        repair_orphan_pair(inner_json, inner_npz, f"inner-fold-{inner_fold} pair")
        inner_sig = canonical_json_sha256({
            "threshold_signature": threshold_signature, "inner_fold": int(inner_fold),
            "train_sha": index_sha256(itr), "val_sha": index_sha256(iva),
        })
        if inner_json.exists():
            jj = read_json(inner_json); zz = np.load(inner_npz)
            if jj.get("inner_signature") != inner_sig or jj.get("execution_lock_sha256") != execution_lock_sha:
                raise RuntimeError(f"Stale inner-fold artifact: {inner_json}")
            zi = zz["row_index"].astype(np.int64)
            if not np.array_equal(zi, iva.astype(np.int64)):
                raise RuntimeError(f"Cached inner-fold row order/identity mismatch: fold {inner_fold}")
            all_idx.extend(zi.astype(int).tolist()); all_prob.extend(zz["prob"].astype(float).tolist())
            print(f"        INNER {inner_fold}/3 REUSE", flush=True)
            continue

        fit_idx, cal_idx = split_fit_cal(itr, y, derive_seed(outer_seed, outer_fold, inner_fold, 4141))
        fit_seed = derive_seed(outer_seed, outer_fold, inner_fold, 5151)
        ck = CKPT_DIR / idir.name / f"inner{inner_fold}"
        print(f"        INNER {inner_fold}/3 START fit={len(fit_idx)} cal={len(cal_idx)} val={len(iva)}", flush=True)
        fit = train_control_fit(
            backbone=backbone, rows=rows, y=y, train_idx=fit_idx, cal_idx=cal_idx, seed=fit_seed,
            task_ck=ck, stop=stop, execution_lock_sha=execution_lock_sha,
            role=f"outer{outer_fold}:inner{inner_fold}",
        )
        if fit is None: return None
        ids, prob = predict_sequences(
            fit["tok"], fit["model"], fit["head"], rows, iva, fit["device"], fit["dtype"],
            int(SCIENTIFIC_SPEC["eval_batch_size"]),
        )
        if not np.array_equal(ids, iva.astype(int)):
            raise RuntimeError(f"Inner prediction row-order mismatch: fold {inner_fold}")
        pp = prob.astype(np.float32)
        atomic_npz(inner_npz, row_index=iva.astype(np.int64), y=y[iva].astype(np.int8), prob=pp)
        atomic_json(inner_json, {
            "inner_signature": inner_sig, "execution_lock_sha256": execution_lock_sha,
            "inner_fold": int(inner_fold), "n_fit": int(len(fit_idx)), "n_cal": int(len(cal_idx)),
            "n_val": int(len(iva)), "best_epoch": int(fit["best_epoch"]),
            "best_cal_auprc": float(fit["best_cal_auprc"]), "base_trainable_parameters": 0,
            "protected_test_loaded": False,
        })
        all_idx.extend(iva.astype(int).tolist()); all_prob.extend(pp.astype(float).tolist())
        _release_fit(fit)
        if stop.stop: return None

    all_idx = np.asarray(all_idx, dtype=int); all_prob = np.asarray(all_prob, dtype=float)
    if len(all_idx) != len(outer_train_idx) or len(np.unique(all_idx)) != len(outer_train_idx):
        raise RuntimeError("Inner OOF failed exact one-time outer-training coverage")
    if set(map(int, all_idx)) != set(map(int, outer_train_idx)):
        raise RuntimeError("Inner OOF outer-training row identity mismatch")
    order = np.argsort(all_idx); all_idx, all_prob = all_idx[order], all_prob[order]
    threshold, inner_mcc = choose_threshold_mcc(y[all_idx], all_prob)
    atomic_npz(threshold_npz, row_index=all_idx.astype(np.int64), y=y[all_idx].astype(np.int8), prob=all_prob.astype(np.float32))
    obj = {
        "threshold_signature": threshold_signature, "execution_lock_sha256": execution_lock_sha,
        "threshold": float(threshold), "inner_oof_mcc": float(inner_mcc), "n_oof": int(len(all_idx)),
        "inner_folds": int(SCIENTIFIC_SPEC["inner_folds_for_threshold"]), "protected_test_loaded": False,
    }
    atomic_json(threshold_json, obj)
    print(f"        INNER OOF THRESHOLD={threshold:.3f} MCC={inner_mcc:.4f}", flush=True)
    return float(threshold), float(inner_mcc), obj


def task_paths(seed, fold, backbone):
    stem = f"seed{seed}_fold{fold}_{backbone}"
    return TASK_DIR / f"{stem}.json", TASK_DIR / f"{stem}.npz", CKPT_DIR / stem


def _validate_existing_result(jp, npz, execution_lock_sha, backbone, seed, fold, expected_val_idx=None):
    repair_orphan_pair(jp, npz, "outer-result pair")
    if not jp.exists():
        return False
    d = read_json(jp)
    if (
        d.get("execution_lock_sha256") != execution_lock_sha
        or d.get("backbone") != backbone
        or int(d.get("seed", -1)) != int(seed)
        or int(d.get("fold", -1)) != int(fold)
        or d.get("protected_test_loaded") is not False
    ):
        raise RuntimeError(f"Result identity/lock mismatch: {jp}")
    z = np.load(npz); zi = z["row_index"].astype(np.int64)
    if len(zi) != int(d["n_outer_val"]) or len(np.unique(zi)) != len(zi):
        raise RuntimeError(f"Result row-count/uniqueness mismatch: {npz}")
    if expected_val_idx is not None and not np.array_equal(zi, np.asarray(expected_val_idx, dtype=np.int64)):
        raise RuntimeError(f"Result validation-row identity/order mismatch: {npz}")
    return True


def run_outer(*, seed, fold, backbone, tr, va, rows, y, stop, lock):
    execution_lock_sha = sha256_file(EXECUTION_LOCK); jp, npz, ck = task_paths(seed, fold, backbone)
    if _validate_existing_result(jp, npz, execution_lock_sha, backbone, seed, fold, va): return "REUSE"
    threshold_info = inner_oof_threshold(
        outer_seed=seed, outer_fold=fold, backbone=backbone, outer_train_idx=tr,
        rows=rows, y=y, stop=stop, execution_lock_sha=execution_lock_sha,
    )
    if threshold_info is None or stop.stop: return "PAUSE"
    threshold, inner_mcc, _ = threshold_info

    fit_idx, cal_idx = split_fit_cal(tr, y, derive_seed(seed, fold, 6161))
    fit_seed = derive_seed(seed, fold, 7171)
    fit = train_control_fit(
        backbone=backbone, rows=rows, y=y, train_idx=fit_idx, cal_idx=cal_idx,
        seed=fit_seed, task_ck=ck / "outer_fit", stop=stop,
        execution_lock_sha=execution_lock_sha, role=f"outer{fold}:finalfit",
    )
    if fit is None: return "PAUSE"
    ids, p = predict_sequences(
        fit["tok"], fit["model"], fit["head"], rows, va, fit["device"], fit["dtype"],
        int(SCIENTIFIC_SPEC["eval_batch_size"]),
    )
    if not np.array_equal(ids, np.asarray(va, dtype=int)):
        raise RuntimeError("Outer prediction row-order mismatch")
    pp = p.astype(float); met = binary_metrics(y[va], pp, threshold)
    pred = (pp >= threshold).astype(np.int8)
    gate = fit["head"].channel_weights().detach().float().cpu().numpy()
    rr = {
        "stage": "5A-3", "runner_revision": RUNNER_REVISION, "control": "EXACT_LIVE_NO_LORA",
        "backbone": backbone, "seed": int(seed), "fold": int(fold),
        "n_fit": int(len(fit_idx)), "n_cal": int(len(cal_idx)),
        "n_outer_train": int(len(tr)), "n_outer_val": int(len(va)), **met,
        "threshold_source": "3-fold inner OOF MCC", "inner_oof_mcc": float(inner_mcc),
        "best_cal_auprc": float(fit["best_cal_auprc"]), "best_epoch": int(fit["best_epoch"]),
        "gate_nonzero_channels": int((gate > 1e-8).sum()),
        "base_trainable_parameters": int(fit["base_trainable_parameters"]),
        "head_trainable_parameters": int(fit["head_trainable_parameters"]),
        "base_total_parameters": int(fit["base_total_parameters"]),
        "peak_cuda_allocated_mib": float(fit["peak_cuda_allocated_mib"]),
        "peak_nvidia_smi_mib": float(fit["peak_nvidia_smi_mib"]),
        "elapsed_seconds": float(fit["elapsed_seconds"]),
        "outer_val_sha256": index_sha256(va),
        "model_weight_sha256": EXPECTED_MODEL_WEIGHT_SHA256[backbone],
        "execution_lock_sha256": execution_lock_sha, "scientific_spec_sha256": scientific_spec_sha256(),
        "diagnostic_only": True, "protected_test_loaded": False,
    }
    atomic_npz(
        npz, row_index=np.asarray(va, dtype=np.int64), y=y[va].astype(np.int8),
        prob=pp.astype(np.float32), pred=pred, gate=gate.astype(np.float32),
    )
    atomic_json(jp, rr)
    atomic_json(jp.with_name(jp.stem + "_OUTER_TRAIN_HISTORY.json"), fit["history"])
    print(
        f"PASS NO-LORA {backbone} MCC={met['mcc']:.4f} AUPRC={met['auprc']:.4f} "
        f"AUROC={met['auroc']:.4f} Sens={met['sensitivity']:.4f} Spec={met['specificity']:.4f} "
        f"threshold={threshold:.3f} best_epoch={fit['best_epoch']} CUDA={fit['peak_cuda_allocated_mib']:.0f} MiB",
        flush=True,
    )
    _release_fit(fit); return "PASS"


def aggregate(lock):
    execution_lock_sha = sha256_file(EXECUTION_LOCK)
    rows = []
    for jp in sorted(TASK_DIR.glob("seed*_fold*_E2_*.json")):
        if jp.name.endswith("_OUTER_TRAIN_HISTORY.json"): continue
        d = read_json(jp)
        if d.get("execution_lock_sha256") != execution_lock_sha:
            continue
        rows.append(d)
    if not rows:
        return
    fields = [
        "stage", "runner_revision", "control", "backbone", "seed", "fold", "n_fit", "n_cal",
        "n_outer_train", "n_outer_val", "mcc", "auprc", "auroc", "balanced_accuracy",
        "sensitivity", "specificity", "precision", "npv", "f1", "accuracy", "brier",
        "tp", "tn", "fp", "fn", "threshold", "inner_oof_mcc", "best_cal_auprc", "best_epoch",
        "gate_nonzero_channels", "base_trainable_parameters", "head_trainable_parameters",
        "base_total_parameters", "peak_cuda_allocated_mib", "peak_nvidia_smi_mib", "elapsed_seconds",
        "outer_val_sha256", "model_weight_sha256", "execution_lock_sha256", "scientific_spec_sha256",
        "diagnostic_only", "protected_test_loaded",
    ]
    write_csv(
        OUTER_METRICS_CSV,
        [{k: r.get(k, "") for k in fields} for r in sorted(rows, key=lambda z: (z["backbone"], z["seed"], z["fold"]))],
        fields,
    )
    summary = []
    for b in SCIENTIFIC_SPEC["backbones"]:
        br = [r for r in rows if r["backbone"] == b]
        if not br: continue
        s = {"backbone": b, "outer_evaluations": len(br), "control": "EXACT_LIVE_NO_LORA"}
        for metric in ["mcc", "auprc", "auroc", "sensitivity", "specificity", "brier", "threshold", "best_epoch"]:
            x = np.asarray([float(r[metric]) for r in br], dtype=float)
            s[f"{metric}_mean"] = float(x.mean())
            s[f"{metric}_sd"] = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
        summary.append(s)
    write_csv(SUMMARY_CSV, summary)

    oof = []
    for r in rows:
        _, npz, _ = task_paths(int(r["seed"]), int(r["fold"]), r["backbone"])
        z = np.load(npz)
        for idx, yy, pp, pr in zip(z["row_index"], z["y"], z["prob"], z["pred"]):
            oof.append({
                "control": "EXACT_LIVE_NO_LORA", "backbone": r["backbone"], "seed": r["seed"],
                "fold": r["fold"], "row_index": int(idx), "y": int(yy), "prob": float(pp), "pred": int(pr),
            })
    write_csv(OOF_CSV, oof)


def exact_resume_self_test():
    """Synthetic exact-resume test for the serialized trainable state + RNG path."""
    import torch
    import torch.nn as nn
    n = 11; micro = 2; accum = 3
    x = torch.arange(n * 5, dtype=torch.float32).reshape(n, 5) / 37.0
    y = (torch.arange(n) % 2).float()

    def make(seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        m = nn.Sequential(nn.Linear(5, 7), nn.GELU(), nn.Dropout(.3), nn.Linear(7, 1))
        o = torch.optim.AdamW(m.parameters(), lr=1e-2)
        s = torch.optim.lr_scheduler.LambdaLR(o, lambda _: 1.0)
        return m, o, s

    def run(m, o, s, start=None, interrupt_after=None):
        if start is None: e0, b0, u0, ls0, se0 = 0, 0, 0, 0.0, 0
        else: e0, b0, u0, ls0, se0 = int(start["epoch"]), int(start["next_batch"]), int(start["updates"]), float(start["loss_sum"]), int(start["seen"])
        o.zero_grad(set_to_none=True)
        for e in range(e0, 2):
            rng = np.random.default_rng(9001 + e); perm = np.arange(n); rng.shuffle(perm)
            nb = math.ceil(n / micro); start_b = b0 if e == e0 else 0
            ls = ls0 if start_b else 0.0; seen = se0 if start_b else 0
            for bi in range(start_b, nb):
                sl = perm[bi * micro:min(n, (bi + 1) * micro)]
                raw = torch.nn.functional.binary_cross_entropy_with_logits(m(x[sl]).squeeze(-1), y[sl])
                gn = _group_example_count(n, micro, accum, bi)
                (raw * (len(sl) / gn)).backward(); ls += float(raw.detach()) * len(sl); seen += len(sl)
                ge = min(nb, ((bi // accum) + 1) * accum)
                if bi + 1 != ge: continue
                o.step(); s.step(); o.zero_grad(set_to_none=True); u0 += 1
                if interrupt_after is not None and u0 == interrupt_after:
                    return {
                        "paused": True, "epoch": e, "next_batch": bi + 1, "updates": u0,
                        "loss_sum": ls, "seen": seen, "model": copy.deepcopy(m.state_dict()),
                        "optimizer": copy.deepcopy(o.state_dict()), "scheduler": copy.deepcopy(s.state_dict()),
                        "rng": capture_rng_state(),
                    }
            b0, ls0, se0 = 0, 0.0, 0
        return {"paused": False, "model": copy.deepcopy(m.state_dict()), "optimizer": copy.deepcopy(o.state_dict()), "scheduler": copy.deepcopy(s.state_dict())}

    seed = 123456
    m1, o1, s1 = make(seed); full = run(m1, o1, s1)
    m2, o2, s2 = make(seed); paused = run(m2, o2, s2, interrupt_after=2)
    if not paused.get("paused"): raise RuntimeError("Synthetic self-test failed to interrupt")
    m3, o3, s3 = make(seed); m3.load_state_dict(paused["model"]); o3.load_state_dict(paused["optimizer"]); s3.load_state_dict(paused["scheduler"]); restore_rng_state(paused["rng"])
    resumed = run(m3, o3, s3, start=paused)
    _state_equal(full["model"], resumed["model"], "model")
    _state_equal(full["optimizer"], resumed["optimizer"], "optimizer")
    _state_equal(full["scheduler"], resumed["scheduler"], "scheduler")
    return {"status": "PASS", "bit_exact_model": True, "bit_exact_optimizer": True, "bit_exact_scheduler": True}


def _validate_early_snapshot():
    if not STAGE5A2_EARLY_CLOSE_LOCK.exists():
        raise RuntimeError("Close/snapshot Stage 5A-2 first with script 48 --close")
    d = read_json(STAGE5A2_EARLY_CLOSE_LOCK)
    if d.get("status") != "EARLY_TERMINATED_DEVELOPMENT_EXPERIMENT" or d.get("protected_test_loaded") is not False:
        raise RuntimeError("Stage 5A-2 early snapshot status/protected-test audit invalid")
    if not STAGE5A2_EXECUTION_LOCK.exists() or d.get("execution_lock_sha256") != sha256_file(STAGE5A2_EXECUTION_LOCK):
        raise RuntimeError("Stage 5A-2 early snapshot no longer binds the current v1.1 execution lock")
    if STAGE5A2_CONFIRMATION_LOCK.exists():
        raise RuntimeError("Stage 5A-2 confirmation lock exists; diagnostic state is inconsistent")
    return d


def write_prelock(stage5a1_ev, weights):
    obj = {
        "stage": "5A-3", "name": "pre-lock exact live no-LoRA Stage5A2-v1.1 protocol control",
        "scientific_spec": SCIENTIFIC_SPEC, "scientific_spec_sha256": scientific_spec_sha256(),
        "stage5a2_early_snapshot_sha256": sha256_file(STAGE5A2_EARLY_CLOSE_LOCK),
        "stage5a2_execution_lock_sha256": sha256_file(STAGE5A2_EXECUTION_LOCK),
        "stage5a1_evidence": stage5a1_ev, "model_weights": weights,
        "dev_manifest_sha256": sha256_file(CACHE / "DEV_MANIFEST.csv"), **_source_hashes(),
        "protected_test_loaded": False,
    }
    if PRELOCK_SPEC.exists():
        if read_json(PRELOCK_SPEC) != obj:
            raise RuntimeError("Existing Stage 5A-3 prelock differs; do not overwrite silently")
    else:
        atomic_json(PRELOCK_SPEC, obj)
    return obj


def run_preflight(offline: bool):
    import torch
    assert_cublas_workspace(); ensure_dirs(); ensure_runtime_dirs(); _assert_common_hash()
    if EXECUTION_LOCK.exists():
        raise RuntimeError("Stage 5A-3 execution lock already exists; preflight is immutable after lock")
    # No scientific outputs may predate this pre-result gate.
    pre_result_artifacts = list(TASK_DIR.glob("*.json")) + list(TASK_DIR.glob("*.npz")) + list(INNER_DIR.glob("**/THRESHOLD.json"))
    if pre_result_artifacts:
        raise RuntimeError(f"Stage 5A-3 scientific artifacts already exist before lock: {pre_result_artifacts[:5]}")

    _validate_early_snapshot()
    strict_seed_everything(int(SCIENTIFIC_SPEC["seed"])); fp = runtime_fingerprint(strict=True)
    runner, runtime, common = _paths(); reporter = runner.parent / "51_stage5a3_protocol_attribution_report_v1_1.py"
    if not reporter.exists(): raise RuntimeError(f"Missing prewritten attribution reporter: {reporter}")
    assert_no_protected_test_paths([runner, runtime, common, reporter])
    manifest = CACHE / "DEV_MANIFEST.csv"
    if sha256_file(manifest) != EXPECTED_DEV_MANIFEST_SHA256:
        raise RuntimeError("Development manifest SHA drift")
    rows = load_dev_manifest(); y = labels_from_manifest(rows)
    if (len(y), int(y.sum()), sum(int(r["length"]) for r in rows)) != (EXPECTED_N, EXPECTED_POSITIVES, EXPECTED_TOTAL_RESIDUES):
        raise RuntimeError("Development cohort/length drift")
    if any(len(r["sequence"]) != int(r["length"]) for r in rows):
        raise RuntimeError("Manifest sequence-length inconsistency")

    ev = validate_stage5a1_evidence(); weights = {}; model_load_audit = []
    device = torch.device("cuda")
    for b in SCIENTIFIC_SPEC["backbones"]:
        weights[b] = local_weight_sha256(b)
        strict_seed_everything(123000 + (150 if b == "E2_150" else 650))
        built = build_exact_nolora_control(b, device)
        # One real token/mask forward proves the exact live no-LoRA path works.
        built["model"].eval(); built["head"].eval()
        with torch.inference_mode():
            logits = forward_logits(built["tok"], built["model"], built["head"], [rows[0]["sequence"]], device, built["dtype"])
        if tuple(logits.shape) != (1,) or not bool(torch.isfinite(logits).all()):
            raise RuntimeError(f"{b}: preflight forward produced invalid logits")
        model_load_audit.append({
            "backbone": b, "hidden_size": int(built["model"].config.hidden_size),
            "base_trainable_parameters": int(built["base_trainable_parameters"]),
            "head_trainable_parameters": int(built["head_trainable_parameters"]),
            "weight_sha256": weights[b]["sha256"], "config_provenance": built["config_provenance"],
            "forward_status": "PASS",
        })
        _release_fit(built)

    pre = write_prelock(ev, weights); self_test = exact_resume_self_test()
    obj = {
        "status": "PASS", "runner_revision": RUNNER_REVISION,
        "scientific_spec_sha256": scientific_spec_sha256(), "prelock_spec_sha256": sha256_file(PRELOCK_SPEC),
        "runtime_fingerprint": fp, "exact_resume_self_test": self_test,
        "stage5a1_evidence": ev, "model_weights": weights, "model_load_audit": model_load_audit,
        "dev_n": len(y), "dev_positive": int(y.sum()), **_source_hashes(), "protected_test_loaded": False,
    }
    atomic_json(PREFLIGHT_AUDIT, obj)
    print("=" * 116); print("STAGE 5A-3 EXACT NO-LORA CONTROL PREFLIGHT: PASS"); print("=" * 116)
    for r in model_load_audit:
        print(f"{r['backbone']}: hidden={r['hidden_size']} base_trainable={r['base_trainable_parameters']} head_trainable={r['head_trainable_parameters']:,} forward=PASS")
    print("Exact-resume self-test: PASS")
    print("Protected test: NOT LOADED / SEALED")
    print("NEXT: python code/49_stage5a3_exact_nolora_control_v1_1.py --pilot-only --offline")
    return 0


def run_pilot(offline: bool):
    import torch
    import torch.nn.functional as F
    assert_cublas_workspace(); ensure_dirs(); ensure_runtime_dirs(); _assert_common_hash(); _validate_early_snapshot()
    if EXECUTION_LOCK.exists(): raise RuntimeError("Execution lock already exists; pilot cannot change after lock")
    if not PREFLIGHT_AUDIT.exists() or read_json(PREFLIGHT_AUDIT).get("status") != "PASS":
        raise RuntimeError("Run Stage 5A-3 preflight first")
    pf = read_json(PREFLIGHT_AUDIT)
    for k, v in _source_hashes().items():
        if pf.get(k) != v: raise RuntimeError(f"Preflight code hash drift: {k}")

    strict_seed_everything(888888); device = torch.device("cuda")
    built = build_exact_nolora_control("E2_650", device)
    tok, model, head, dtype = built["tok"], built["model"], built["head"], built["dtype"]
    params = [p for p in head.parameters() if p.requires_grad]
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Pilot found trainable backbone parameter")

    # Longest 96 sequences selected using row_index/sequence/length only; labels are never read.
    with (CACHE / "DEV_MANIFEST.csv").open(newline="", encoding="utf-8") as f:
        rr = list(csv.DictReader(f))
    longest = sorted(rr, key=lambda r: (-int(r["length"]), int(r["row_index"])))[:96]
    seqs_all = [r["sequence"] for r in longest]
    opt = torch.optim.AdamW(params, lr=float(SCIENTIFIC_SPEC["lr"]), weight_decay=float(SCIENTIFIC_SPEC["weight_decay"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(2, 1))
    reset_cuda_peak(); mon = ProcessGPUMonitor().start(); opt.zero_grad(set_to_none=True)
    try:
        model.train(); head.train()
        for upd in range(2):
            group = seqs_all[upd * 32:(upd + 1) * 32]
            for mi in range(0, 32, 8):
                seqs = group[mi:mi + 8]
                logits = forward_logits(tok, model, head, seqs, device, dtype)
                target = (torch.arange(len(seqs), device=device, dtype=torch.float32) + mi + upd) % 2
                raw = F.binary_cross_entropy_with_logits(logits.float(), target)
                (raw * (len(seqs) / 32.0)).backward()
            torch.nn.utils.clip_grad_norm_(params, float(SCIENTIFIC_SPEC["max_grad_norm"]))
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)

        # Prove optimizer contains only head parameters.
        opt_ids = {id(p) for g in opt.param_groups for p in g["params"]}
        head_ids = {id(p) for p in head.parameters() if p.requires_grad}
        if opt_ids != head_ids:
            raise RuntimeError("Pilot optimizer parameter set is not exactly the trainable head")
        if any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Frozen backbone unexpectedly accumulated gradients")

        saved_head = copy.deepcopy(state_cpu(head)); saved_opt = copy.deepcopy(opt.state_dict())
        saved_sched = copy.deepcopy(sched.state_dict()); saved_rng = capture_rng_state()
        tmp = AUDITS / "stage5a3_exact_nolora_pilot_roundtrip.pt"; sig = "stage5a3-exact-nolora-pilot"
        save_train_state(
            tmp, signature=sig, head=head, opt=opt, sched=sched, epoch=0, next_batch=0,
            history=[], best_ap=-1, best_epoch=0, no_improve=0, loss_sum=0, seen=0,
            global_updates=2, completed=False,
        )
        # Deliberately perturb every serialized class before restoring it.
        with torch.no_grad(): next(iter(head.parameters())).add_(0.125)
        perturbed = False
        for st in opt.state.values():
            for _, v in st.items():
                if torch.is_tensor(v): v.add_(1); perturbed = True; break
            if perturbed: break
        if not perturbed: raise RuntimeError("Pilot optimizer state was unexpectedly empty")
        sched.step(); _ = random.random(); _ = np.random.random(); _ = torch.rand(3); _ = torch.rand(3, device=device)
        load_train_state(tmp, signature=sig, head=head, opt=opt, sched=sched, device=device)
        _state_equal(saved_head, state_cpu(head), "pilot.head")
        _state_equal(saved_opt, opt.state_dict(), "pilot.optimizer")
        _state_equal(saved_sched, sched.state_dict(), "pilot.scheduler")
        _state_equal(saved_rng, capture_rng_state(), "pilot.rng")
        peak = current_cuda_peak_mib(); smi = mon.close()
    except Exception:
        try: mon.close()
        except Exception: pass
        raise
    finally:
        del model, head, tok, opt, sched, params, built
        gc.collect(); torch.cuda.empty_cache()

    obj = {
        "status": "PASS", "pilot_type": "label-blind live E2_650 exact no-LoRA technical pilot",
        "true_labels_used": False, "label_dependent_operations": False,
        "backbone": "E2_650", "micro_batch": 8, "grad_accum": 4, "effective_batch_size": 32,
        "optimizer_updates": 2, "backbone_trainable_parameters": 0,
        "optimizer_exactly_head_only": True, "checkpoint_roundtrip": "PASS",
        "peak_cuda_allocated_mib": float(peak), "peak_nvidia_smi_mib": float(smi),
        "scientific_spec_sha256": scientific_spec_sha256(),
        "preflight_audit_sha256": sha256_file(PREFLIGHT_AUDIT), **_source_hashes(),
        "protected_test_loaded": False,
    }
    atomic_json(PILOT_AUDIT, obj)
    print("=" * 116); print("STAGE 5A-3 LABEL-BLIND LIVE NO-LORA PILOT: PASS"); print("=" * 116)
    print(f"CUDA allocated={peak:.0f} MiB | nvidia-smi={smi:.0f} MiB")
    print("Backbone trainable parameters: 0")
    print("Optimizer = head only: PASS")
    print("Checkpoint roundtrip: PASS")
    print("True BBBP labels used: NO")
    print("NEXT: python code/50_stage5a3_lock_exact_nolora_control_v1_1.py --lock")
    return 0


def validate_execution_lock():
    assert_cublas_workspace(); _assert_common_hash(); _validate_early_snapshot()
    if not EXECUTION_LOCK.exists():
        raise RuntimeError("Missing Stage 5A-3 execution lock. Run script 50 --lock.")
    lock = read_json(EXECUTION_LOCK)
    if lock.get("lock_version") != LOCK_VERSION or lock.get("scientific_spec_sha256") != scientific_spec_sha256():
        raise RuntimeError("Stage 5A-3 execution lock spec/version drift")
    for k, v in _source_hashes().items():
        if lock.get(k) != v: raise RuntimeError(f"Execution lock code hash drift: {k}")
    if lock.get("preflight_audit_sha256") != sha256_file(PREFLIGHT_AUDIT):
        raise RuntimeError("Execution lock no longer binds preflight")
    if lock.get("pilot_audit_sha256") != sha256_file(PILOT_AUDIT):
        raise RuntimeError("Execution lock no longer binds pilot")
    for b in SCIENTIFIC_SPEC["backbones"]:
        if lock.get("model_weight_sha256", {}).get(b) != local_weight_sha256(b)["sha256"]:
            raise RuntimeError(f"Execution lock model-weight drift: {b}")
    strict_seed_everything(int(SCIENTIFIC_SPEC["seed"])); runtime_fingerprint(strict=True)
    runner, runtime, common = _paths(); assert_no_protected_test_paths([runner, runtime, common])
    return lock


def run_scientific():
    from sklearn.model_selection import StratifiedKFold
    lock = validate_execution_lock(); rows = load_dev_manifest(); y = labels_from_manifest(rows)
    if (len(y), int(y.sum())) != (EXPECTED_N, EXPECTED_POSITIVES):
        raise RuntimeError("Development cohort drift")
    seed = int(SCIENTIFIC_SPEC["seed"])
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(outer.split(np.zeros(len(y)), y)); requested = []
    for fold, (tr, va) in enumerate(splits, 1):
        for b in SCIENTIFIC_SPEC["backbones"]:
            requested.append((fold, b, tr, va))

    execution_lock_sha = sha256_file(EXECUTION_LOCK); pending = []
    for fold, b, tr, va in requested:
        jp, npz, _ = task_paths(seed, fold, b)
        if not _validate_existing_result(jp, npz, execution_lock_sha, b, seed, fold, va):
            pending.append((fold, b, tr, va))
    print(
        f"Outer evaluations: {len(requested)} requested, {len(pending)} pending, "
        f"{len(requested)-len(pending)} reusable. Each new outer evaluation uses 3 inner fits + 1 outer fit.",
        flush=True,
    )
    print("Control: live ESM2, exact Stage5A2-v1.1 protocol, LoRA absent, backbone trainable parameters = 0", flush=True)

    t0 = time.time(); new = 0
    with GracefulStop() as stop:
        for ti, (fold, b, tr, va) in enumerate(requested, 1):
            jp, npz, _ = task_paths(seed, fold, b)
            if _validate_existing_result(jp, npz, execution_lock_sha, b, seed, fold, va):
                print(f"[{ti:02d}/{len(requested):02d}] REUSE seed={seed} fold={fold} {b}")
                continue
            print("\n" + "-" * 116)
            print(f"[{ti:02d}/{len(requested):02d}] START seed={seed} fold={fold}/5 backbone={b} train={len(tr)} val={len(va)}")
            print("-" * 116)
            status = run_outer(seed=seed, fold=fold, backbone=b, tr=tr, va=va, rows=rows, y=y, stop=stop, lock=lock)
            if status == "PAUSE" or stop.stop:
                print("SAFE PAUSE COMPLETE. Re-run the identical --run --offline command to resume/reuse.", flush=True)
                return 130
            if status == "PASS":
                new += 1; elapsed = time.time() - t0
                eta = (len(pending) - new) * (elapsed / max(1, new))
                print(f"GLOBAL elapsed={hms(elapsed)} | rough ETA={hms(eta)}", flush=True)
    aggregate(lock)
    print("STAGE 5A-3 EXACT NO-LORA PROTOCOL CONTROL: COMPLETE")
    print("NEXT: python code/51_stage5a3_protocol_attribution_report_v1_1.py")
    return 0


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preflight-only", action="store_true")
    g.add_argument("--pilot-only", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Accepted for explicitness; all model loads are local-only regardless.")
    args = ap.parse_args(); ensure_dirs(); ensure_runtime_dirs()
    if args.self_test_only:
        print(json.dumps(exact_resume_self_test(), indent=2)); return 0
    if args.preflight_only: return run_preflight(args.offline)
    if args.pilot_only: return run_pilot(args.offline)
    if args.run: return run_scientific()
    raise RuntimeError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
