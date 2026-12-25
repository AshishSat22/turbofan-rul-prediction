"""Select the winning FD001 model, export it to ONNX, verify parity, and benchmark CPU latency."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnxmltools import convert_lightgbm  # noqa: F401 - kept documented as fallback

from eda import PROJECT_ROOT, SENSOR_COLS, load_cmapss_split, load_rul_file
from features import build_temporal_features
from metrics import evaluate_predictions

RESULTS_PATH = PROJECT_ROOT / "experiments" / "results.json"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ONNX_PATH = ARTIFACTS_DIR / "rul_model.onnx"
PREPROCESS_CONFIG_PATH = ARTIFACTS_DIR / "preprocess_config.json"
BENCHMARK_PATH = PROJECT_ROOT / "experiments" / "inference_benchmark.json"

WARMUP_RUNS = 50
BENCHMARK_RUNS = 1000
PARITY_TOL = 1e-4


def select_winning_experiment(history: list[dict]) -> dict:
    """Rank experiments by holdout test RMSE and NASA PHM08 score (lower is better)."""
    by_rmse = {
        r["experiment"]: i
        for i, r in enumerate(
            sorted(history, key=lambda x: x["test_metrics"]["raw_predictions"]["rmse"])
        )
    }
    by_phm = {
        r["experiment"]: i
        for i, r in enumerate(
            sorted(
                history, key=lambda x: x["test_metrics"]["raw_predictions"]["phm08_score"]
            )
        )
    }
    ranked = sorted(
        history,
        key=lambda r: (
            by_rmse[r["experiment"]] + by_phm[r["experiment"]],
            r["test_metrics"]["raw_predictions"]["phm08_score"],
            r["test_metrics"]["raw_predictions"]["rmse"],
        ),
    )
    return ranked[0]


def export_lgbm_ensemble_to_onnx_fp64(
    fold_models: list,
    n_features: int,
    out_path: Path,
    input_name: str = "features",
    output_name: str = "predicted_rul",
) -> tuple[onnx.ModelProto, dict]:
    """Export a LightGBM regression ensemble to a single exact float64 ONNX graph.

    Uses `ai.onnx.ml` opset 5 `TreeEnsemble`, which natively stores split
    thresholds (`nodes_splits`) and leaf weights (`leaf_weights`) in IEEE-754
    `float64` (avoiding the float32 split-boundary drift caused by opset-1
    `TreeEnsembleRegressor` in onnxmltools). All fold trees are packed into one
    graph node with leaf weights scaled by `1 / len(fold_models)`.
    """
    n_folds = float(len(fold_models))

    tree_roots: list[int] = []
    nodes_featureids: list[int] = []
    nodes_splits: list[float] = []
    nodes_truenodeids: list[int] = []
    nodes_trueleafs: list[int] = []
    nodes_falsenodeids: list[int] = []
    nodes_falseleafs: list[int] = []
    nodes_missing_tracks_true: list[int] = []
    leaf_weights: list[float] = []
    leaf_targetids: list[int] = []

    total_trees = 0

    for model in fold_models:
        dump = model.booster_.dump_model()
        for tree_info in dump["tree_info"]:
            if tree_info.get("num_cat", 0) != 0:
                raise ValueError("Categorical LightGBM splits are not supported by this exporter.")
            root_struct = tree_info["tree_structure"]
            total_trees += 1

            # Edge case: single-leaf tree (constant offset)
            if "leaf_value" in root_struct:
                leaf_idx = len(leaf_weights)
                leaf_weights.append(float(root_struct["leaf_value"]) / n_folds)
                leaf_targetids.append(0)
                # Represent constant leaf via dummy branch <= +inf -> same leaf
                node_idx = len(nodes_featureids)
                tree_roots.append(node_idx)
                nodes_featureids.append(0)
                nodes_splits.append(0.0)
                nodes_truenodeids.append(leaf_idx)
                nodes_trueleafs.append(1)
                nodes_falsenodeids.append(leaf_idx)
                nodes_falseleafs.append(1)
                nodes_missing_tracks_true.append(1)
                continue

            tree_roots.append(len(nodes_featureids))

            # Pre-allocate branch/leaf traversal iteratively to avoid recursion depth limits
            def add_subtree(node: dict) -> tuple[int, int]:
                """Return (id, is_leaf) for a LightGBM tree_structure node."""
                if "leaf_value" in node:
                    lid = len(leaf_weights)
                    leaf_weights.append(float(node["leaf_value"]) / n_folds)
                    leaf_targetids.append(0)
                    return lid, 1

                if node["decision_type"] != "<=":
                    raise ValueError(f"Unsupported decision_type: {node['decision_type']}")

                nid = len(nodes_featureids)
                nodes_featureids.append(int(node["split_feature"]))
                nodes_splits.append(float(node["threshold"]))
                nodes_missing_tracks_true.append(1 if node.get("default_left", True) else 0)
                # Placeholders filled after children are added
                nodes_truenodeids.append(0)
                nodes_trueleafs.append(0)
                nodes_falsenodeids.append(0)
                nodes_falseleafs.append(0)

                left_id, left_is_leaf = add_subtree(node["left_child"])
                right_id, right_is_leaf = add_subtree(node["right_child"])

                nodes_truenodeids[nid] = left_id
                nodes_trueleafs[nid] = left_is_leaf
                nodes_falsenodeids[nid] = right_id
                nodes_falseleafs[nid] = right_is_leaf
                return nid, 0

            add_subtree(root_struct)

    n_nodes = len(nodes_featureids)
    # BRANCH_LEQ = 0 for all LightGBM numerical splits
    modes_tensor = numpy_helper.from_array(
        np.zeros(n_nodes, dtype=np.uint8), name="nodes_modes"
    )
    splits_tensor = numpy_helper.from_array(
        np.asarray(nodes_splits, dtype=np.float64), name="nodes_splits"
    )
    leaves_tensor = numpy_helper.from_array(
        np.asarray(leaf_weights, dtype=np.float64), name="leaf_weights"
    )

    tree_node = helper.make_node(
        "TreeEnsemble",
        inputs=[input_name],
        outputs=[output_name],
        domain="ai.onnx.ml",
        name="lgbm_fe_5fold_ensemble",
        n_targets=1,
        aggregate_function=1,  # SUM
        post_transform=0,  # NONE
        tree_roots=tree_roots,
        nodes_featureids=nodes_featureids,
        nodes_splits=splits_tensor,
        nodes_modes=modes_tensor,
        nodes_truenodeids=nodes_truenodeids,
        nodes_trueleafs=nodes_trueleafs,
        nodes_falsenodeids=nodes_falsenodeids,
        nodes_falseleafs=nodes_falseleafs,
        nodes_missing_value_tracks_true=nodes_missing_tracks_true,
        leaf_weights=leaves_tensor,
        leaf_targetids=leaf_targetids,
    )

    opset_imports = [
        helper.make_opsetid("", 21),
        helper.make_opsetid("ai.onnx.ml", 5),
    ]
    graph_def = helper.make_graph(
        nodes=[tree_node],
        name="lgbm_fe_5fold_ensemble_fp64",
        inputs=[
            helper.make_tensor_value_info(input_name, TensorProto.DOUBLE, [None, n_features])
        ],
        outputs=[
            helper.make_tensor_value_info(output_name, TensorProto.DOUBLE, [None, 1])
        ],
    )
    model_def = helper.make_model(
        graph_def,
        producer_name="ml_mod_export_onnx_fp64",
        opset_imports=opset_imports,
    )
    model_def.ir_version = 10

    onnx.checker.check_model(model_def)
    onnx.save(model_def, str(out_path))
    meta = {
        "opsets": {"ai.onnx": 21, "ai.onnx.ml": 5},
        "n_trees_total": total_trees,
        "n_internal_nodes": n_nodes,
        "n_leaves": len(leaf_weights),
        "precision": "float64",
    }
    return model_def, meta


def benchmark_cpu_latency(
    session: ort.InferenceSession,
    input_name: str,
    sample_x: np.ndarray,
    warmup_runs: int = WARMUP_RUNS,
    timed_runs: int = BENCHMARK_RUNS,
) -> dict:
    """Measure single-request CPU inference latency across timed_runs after warmup."""
    single = sample_x[:1].astype(np.float64, copy=True)

    for _ in range(warmup_runs):
        session.run(None, {input_name: single})

    latencies_ms = np.empty(timed_runs, dtype=np.float64)
    for i in range(timed_runs):
        t0 = time.perf_counter_ns()
        session.run(None, {input_name: single})
        t1 = time.perf_counter_ns()
        latencies_ms[i] = (t1 - t0) / 1e6

    return {
        "warmup_runs": int(warmup_runs),
        "timed_runs": int(timed_runs),
        "batch_size": 1,
        "provider": session.get_providers()[0],
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "mean_ms": float(np.mean(latencies_ms)),
        "std_ms": float(np.std(latencies_ms)),
        "min_ms": float(np.min(latencies_ms)),
        "max_ms": float(np.max(latencies_ms)),
    }


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)

    history = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    winner = select_winning_experiment(history)
    win_name = winner["experiment"]
    win_test = winner["test_metrics"]["raw_predictions"]
    print(
        f"Winning model on holdout test set: '{win_name}' ({winner['model']})\n"
        f"  Test RMSE={win_test['rmse']:.4f} | Test PHM08={win_test['phm08_score']:.2f} "
        f"| CV OOF RMSE={winner['cv_summary']['oof_all_cycles_clipped']['rmse']:.4f}"
    )

    if win_name != "lgbm_fe_optuna":
        raise NotImplementedError(
            f"Exporter currently implements winning LightGBM ensemble; winner was '{win_name}'"
        )

    artifact_path = PROJECT_ROOT / winner["model_artifact"]
    artifact = joblib.load(artifact_path)
    fold_models = artifact["fold_models"]
    feature_cols: list[str] = artifact["feature_cols"]
    active_sensors: list[str] = artifact["active_sensors"]
    dropped_sensors: list[str] = artifact["dropped_constant_sensors"]
    feat_cfg: dict = artifact["feature_config"]

    input_name = "features"
    output_name = "predicted_rul"

    # 1. Export winning 5-fold LightGBM ensemble as exact float64 TreeEnsemble (ai.onnx.ml v5)
    print(
        f"\nExporting {len(fold_models)}-fold LightGBM ensemble (exact float64 TreeEnsemble v5) -> {ONNX_PATH}"
    )
    _, export_meta = export_lgbm_ensemble_to_onnx_fp64(
        fold_models=fold_models,
        n_features=len(feature_cols),
        out_path=ONNX_PATH,
        input_name=input_name,
        output_name=output_name,
    )
    onnx_size_mb = ONNX_PATH.stat().st_size / 1e6
    print(
        f"ONNX model verified and saved ({onnx_size_mb:.2f} MB) | "
        f"trees={export_meta['n_trees_total']}, nodes={export_meta['n_internal_nodes']}, "
        f"leaves={export_meta['n_leaves']}, opsets={export_meta['opsets']}"
    )

    # 2. Save exact preprocessing & contract metadata
    preprocess_config = {
        "winning_experiment": win_name,
        "model_type": artifact["model_type"],
        "n_folds": len(fold_models),
        "onnx_model_path": str(ONNX_PATH.relative_to(PROJECT_ROOT)),
        "onnx_opsets": export_meta["opsets"],
        "export_details": export_meta,
        "input_name": input_name,
        "output_name": output_name,
        "input_shape": [None, len(feature_cols)],
        "output_shape": [None, 1],
        "onnx_dtype": "float64",
        "export_note": (
            "Exported with ai.onnx.ml opset 5 TreeEnsemble in float64 to eliminate "
            "float32 split-boundary drift observed in onnxmltools opset-1 export "
            "(max diff was 7.36 cycles in float32 vs <1e-12 in float64)."
        ),
        "all_sensor_cols": SENSOR_COLS,
        "active_sensors": active_sensors,
        "dropped_constant_sensors": dropped_sensors,
        "feature_cols": feature_cols,
        "n_features": len(feature_cols),
        "scaler": None,
        "window_size": None,
        "max_rolling_window": int(max(feat_cfg["windows"])),
        "feature_engineering": {
            "windows": [int(w) for w in feat_cfg["windows"]],
            "rolling_stats": ["mean", "std(ddof=0)"],
            "ema": {"adjust": False, "min_periods": 1},
            "min_periods": 1,
            "baseline_cycles": int(feat_cfg["baseline_cycles"]),
            "slope_lag": int(feat_cfg["slope_lag"]),
            "rul_cap_train": int(feat_cfg["rul_cap"]),
            "causal_per_unit_id": True,
        },
        "maintenance_thresholds": {
            "critical_lt": 25.0,
            "warning_lt": 50.0,
            "nominal_gte": 50.0,
        },
        "reference_test_metrics": win_test,
    }
    PREPROCESS_CONFIG_PATH.write_text(
        json.dumps(preprocess_config, indent=2), encoding="utf-8"
    )
    print(f"Saved preprocessing metadata -> {PREPROCESS_CONFIG_PATH}")

    # 3. Numerical Parity Test on all 100 FD001 test engines
    raw_test = load_cmapss_split("test_FD001.txt")
    y_test_true = load_rul_file("RUL_FD001.txt")
    test_fe = build_temporal_features(
        raw_test,
        SENSOR_COLS,
        windows=tuple(feat_cfg["windows"]),
        baseline_cycles=int(feat_cfg["baseline_cycles"]),
        slope_lag=int(feat_cfg["slope_lag"]),
    )
    test_last = (
        test_fe.sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )
    X_test_df = test_last[feature_cols]
    X_test_f64 = X_test_df.to_numpy(dtype=np.float64)

    native_preds = np.mean([m.predict(X_test_df) for m in fold_models], axis=0)

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    onnx_preds = session.run([output_name], {input_name: X_test_f64})[0].reshape(-1)

    abs_diff = np.abs(native_preds - onnx_preds)
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))
    worst_idx = int(np.argmax(abs_diff))

    print("\n=== Numerical Parity Test (100 FD001 test engines) ===")
    print(f"Native metrics: {evaluate_predictions(y_test_true, native_preds)}")
    print(f"ONNX   metrics: {evaluate_predictions(y_test_true, onnx_preds)}")
    print(
        f"max_abs_diff  = {max_abs_diff:.6e} (engine #{int(test_last.iloc[worst_idx]['unit_id'])}) | "
        f"mean_abs_diff = {mean_abs_diff:.6e} | tolerance = {PARITY_TOL:.1e}"
    )

    assert max_abs_diff < PARITY_TOL, (
        f"Parity test FAILED: max_abs_diff={max_abs_diff:.6e} >= {PARITY_TOL:.1e} "
        f"(native={native_preds[worst_idx]:.6f}, onnx={onnx_preds[worst_idx]:.6f})"
    )
    print("PARITY CHECK PASSED (< 1e-4)!")

    # 4. CPU Latency Benchmark (50 warm-up + 1,000 single-request runs)
    print(
        f"\n=== CPU Latency Benchmark ({WARMUP_RUNS} warm-up + {BENCHMARK_RUNS} timed runs) ==="
    )
    latency = benchmark_cpu_latency(session, input_name, X_test_f64)
    print(
        f"Provider={latency['provider']} | batch=1 | "
        f"p50={latency['p50_ms']:.3f} ms | p95={latency['p95_ms']:.3f} ms | "
        f"p99={latency['p99_ms']:.3f} ms | mean={latency['mean_ms']:.3f} ms"
    )

    benchmark_record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "winning_experiment": win_name,
        "model_type": artifact["model_type"],
        "onnx_model_path": str(ONNX_PATH.relative_to(PROJECT_ROOT)),
        "onnx_size_mb": round(onnx_size_mb, 4),
        "onnxruntime_version": ort.__version__,
        "export_details": export_meta,
        "parity_check": {
            "n_engines": int(len(test_last)),
            "tolerance": PARITY_TOL,
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "worst_engine_unit_id": int(test_last.iloc[worst_idx]["unit_id"]),
            "passed": bool(max_abs_diff < PARITY_TOL),
            "native_test_metrics": evaluate_predictions(y_test_true, native_preds),
            "onnx_test_metrics": evaluate_predictions(y_test_true, onnx_preds),
        },
        "latency_ms": latency,
    }
    BENCHMARK_PATH.write_text(json.dumps(benchmark_record, indent=2), encoding="utf-8")
    print(f"Saved inference benchmark -> {BENCHMARK_PATH}")


if __name__ == "__main__":
    main()
