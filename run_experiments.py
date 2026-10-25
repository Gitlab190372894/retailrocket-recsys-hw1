"""Полный воспроизводимый эксперимент. Test читается для метрик только после всех настроек."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")

import argparse
import gc
import importlib.metadata
import json
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch

from models.item_knn import ItemKNN
from models.ials import ImplicitALS
from models.ease import EASE
from models.fm import FactorizationMachine
from models.custom_als import PlaytimeALS
from recsys.data import (download, prepare, interaction_matrices, relevance, metadata,
                         save_json)
from recsys.evaluation import evaluate, bootstrap_mean, Popularity

SEED = 42
PRIMARY = "NDCG@10"
GRIDS = {
    "ItemKNN": [{"neighbors": k, "shrink": s} for k in [50, 150] for s in [0.0, 20.0]],
    "iALS": [dict(factors=f, regularization=r, alpha=a, iterations=12)
             for f, r, a in [(32, 1.0, 10.0), (32, 10.0, 40.0), (64, 1.0, 40.0), (64, 10.0, 10.0)]],
    "EASE": [{"regularization": r} for r in [10.0, 50.0, 200.0, 1000.0]],
    "FM": [dict(factors=f, learning_rate=lr, epochs=e, weight_decay=1e-4, negatives=4)
           for f, lr, e in [(32, .005, 8), (32, .01, 12), (64, .005, 12), (64, .01, 8)]],
}
GRIDS["PlaytimeALS"] = [dict(p, playtime_scale=ceiling) for p in GRIDS["iALS"] for ceiling in [120, 600]]
CLASSES = {"ItemKNN": ItemKNN, "iALS": ImplicitALS, "EASE": EASE,
           "FM": FactorizationMachine, "PlaytimeALS": PlaytimeALS,
           "Popularity": Popularity, "FM_ID_only": FactorizationMachine,
           "PlaytimeALS_matched": PlaytimeALS}


def reset(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def fit_model(name, params, frame, shape, meta, device):
    reset()
    binary, counts, custom = interaction_matrices(frame, shape, params.get("playtime_scale", 600))
    model = CLASSES[name](**params, device=device, seed=SEED)
    started = time.perf_counter()
    model.fit(binary, counts=counts, custom_targets=custom, metadata=meta)
    if device == "cuda":
        torch.cuda.synchronize()
    return model, time.perf_counter() - started


def main(device="auto", out="results"):
    started = time.perf_counter()
    out = Path(out)
    out.mkdir(exist_ok=True)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна. Установите CUDA-сборку torch или выберите --device cpu")
    torch.set_num_threads(8)
    reset()
    versions = {name: importlib.metadata.version(name) for name in
                ["numpy", "scipy", "pandas", "torch", "matplotlib", "nbformat", "nbclient"]}
    environment = {"device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
                   "versions": versions, "seed": SEED, "primary_metric": PRIMARY,
                   "torch_threads": 8, "deterministic_algorithms": True, "tf32": False}
    save_json(out / "environment.json", environment)
    print(environment, flush=True)
    manifest = download()
    save_json(out / "data_manifest.json", manifest)
    data = prepare()
    save_json(out / "data_stats.json", data["stats"])
    print(data["stats"], flush=True)
    train_meta = metadata(data["item_ids"])
    final_meta = train_meta
    save_json(out / "metadata_stats.json", {
        stage: {k: v for k, v in m.items() if k not in ["category", "parent"]}
        for stage, m in [("train", train_meta), ("train_validation", final_meta)]})
    val_users, val_relevant, val_seen = relevance(data["validation"], data["train"], data["shape"])
    save_json(out / "protocol.json", {"primary_metric": PRIMARY, "k": 10,
        "split": "independent random pair holdout 80/10/10, seed=42; no interaction timestamps",
        "relevance": "held-out played game (minutes>0), absent from known library",
        "candidates": "full frozen train catalog minus all known interactions",
        "validation_users": len(val_users), "search_space": GRIDS,
        "cold_start": "warm-start cohort fixed from train; unknown users/items excluded and counted",
        "selection": data["stats"]["selection"], "tie_break": "ascending item ID"})
    rows = []
    best = {}
    # Только validation. До окончания цикла настройки доступа к test-метрикам нет.
    for name, grid in GRIDS.items():
        best_score = -1
        for trial, params in enumerate(grid):
            print(f"VALIDATION {name} {trial+1}/{len(grid)} {params}", flush=True)
            model, fit_seconds = fit_model(name, params, data["train"], data["shape"], train_meta, device)
            metrics, _, _ = evaluate(model, val_users, val_relevant, val_seen)
            row = dict(model=name, trial=trial, params=json.dumps(params, sort_keys=True),
                       fit_seconds=fit_seconds, **metrics)
            rows.append(row)
            pd.DataFrame(rows).to_csv(out / "validation.csv", index=False)
            print(metrics, "fit_seconds", round(fit_seconds, 2), flush=True)
            if metrics[PRIMARY] > best_score:
                best_score = metrics[PRIMARY]
                best[name] = params.copy()
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
        save_json(out / "best_params.json", best)
    # Дополнительные контроли используют выбранные настройки, без поиска по test.
    best["Popularity"] = {}
    best["FM_ID_only"] = dict(best["FM"], use_metadata=False)
    best["PlaytimeALS_matched"] = dict(best["iALS"], playtime_scale=best["PlaytimeALS"]["playtime_scale"])
    save_json(out / "best_params.json", best)
    final_train = pd.concat([data["train"], data["validation"]], ignore_index=True)
    test_users, test_relevant, test_seen = relevance(data["test"], final_train, data["shape"])
    test_rows, per_user, examples = [], {}, []
    for name, params in best.items():
        print(f"FINAL TEST {name}: {params}", flush=True)
        model, fit_seconds = fit_model(name, params, final_train, data["shape"], final_meta, device)
        metrics, values, ranked = evaluate(model, test_users, test_relevant, test_seen)
        ci = bootstrap_mean(values[:, 1])
        test_rows.append(dict(model=name, params=json.dumps(params, sort_keys=True),
                              fit_seconds=fit_seconds, ndcg_ci_low=ci[0], ndcg_ci_high=ci[1], **metrics))
        per_user[name] = values
        for pos in range(min(3, len(test_users))):
            user = int(test_users[pos])
            truth = test_relevant.indices[test_relevant.indptr[user]:test_relevant.indptr[user + 1]]
            examples.append({"model": name, "internal_user_id": user,
                             "history_size": int(test_seen[user].nnz),
                             "recommended_internal_items": ranked[pos].tolist(), "recommended_titles": [final_meta["titles"][i] for i in ranked[pos]], "relevant_internal_items": truth.tolist()})
        pd.DataFrame(test_rows).to_csv(out / "test.csv", index=False)
        print(metrics, "fit_seconds", round(fit_seconds, 2), flush=True)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    np.savez_compressed(out / "per_user_metrics.npz", users=test_users, **per_user)
    save_json(out / "recommendation_examples.json", examples)
    comparisons = {}
    for new, old in [("FM", "FM_ID_only"), ("PlaytimeALS", "iALS"), ("PlaytimeALS_matched", "iALS")]:
        difference = per_user[new][:, 1] - per_user[old][:, 1]
        comparisons[f"{new} minus {old}"] = {"mean_ndcg_difference": float(difference.mean()),
                                                "paired_bootstrap_95_ci": bootstrap_mean(difference)}
    save_json(out / "comparisons.json", comparisons)
    protocol = json.loads((out / "protocol.json").read_text(encoding="utf-8"))
    protocol.update({"test_users": len(test_users), "test_relevant_pairs": int(test_relevant.nnz),
                     "validation_relevant_pairs": int(val_relevant.nnz), "refit": "train+validation",
                     "total_seconds": time.perf_counter() - started})
    save_json(out / "protocol.json", protocol)
    print(pd.DataFrame(test_rows).to_string(index=False), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    main(args.device, args.out)
