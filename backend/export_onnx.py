"""
Convert GestureCast Keras BiGRU/GRU word model (.keras) to lightweight ONNX (.onnx)
and verify numerical parity against Keras on both full and zero-padded sequences.

Usage:
    python backend/export_onnx.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_KERAS_PATH = BASE_DIR / "models" / "gesturecast_words.keras"
DEFAULT_ONNX_PATH = BASE_DIR / "models" / "gesturecast_words.onnx"


def _gru_tensors(gru_layer: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Extract ONNX-formatted W, R, B and linear_before_reset from a Keras GRU layer."""
    weights = gru_layer.get_weights()
    kernel = weights[0].astype(np.float32)  # (input_dim, 3*H)
    rec_kernel = weights[1].astype(np.float32)  # (H, 3*H)
    units = rec_kernel.shape[0]
    reset_after = bool(getattr(gru_layer, "reset_after", True))

    W = kernel.T  # (3*H, input_dim)
    R = rec_kernel.T  # (3*H, H)

    if len(weights) >= 3:
        bias = weights[2].astype(np.float32)
        if bias.ndim == 2 and bias.shape[0] == 2:
            B = np.concatenate([bias[0], bias[1]], axis=0)  # (6*H,)
        else:
            B = np.concatenate(
                [bias.reshape(-1), np.zeros((3 * units,), dtype=np.float32)], axis=0
            )
    else:
        B = np.zeros((6 * units,), dtype=np.float32)

    return W, R, B, (1 if reset_after else 0)


def _build_masked_gru_loop(
    x_tbf: str,
    mask_tb1: str,
    w_mat: np.ndarray,
    r_mat: np.ndarray,
    b_vec: np.ndarray,
    linear_before_reset: int,
    reverse: bool,
    seq_len: int,
    next_name: Any,
    add_init: Any,
    nodes: list[onnx.NodeProto],
) -> tuple[str, str]:
    """
    Build an ONNX Loop implementing Keras's exact masked GRU step:
      - If mask_t is True:  h_next = h_cand, y_t = h_cand
      - If mask_t is False: h_next = h_prev, y_t = 0.0
    Returns (y_tbh, h_final_bh) where y_tbh is aligned in forward time order [T, B, H].
    """
    hidden_size = r_mat.shape[1]
    # Keras weights: W is (3*H, I) -> transpose back to (I, 3*H) for X @ W_T
    w_i3h = add_init(next_name("mgru_W"), w_mat.T.astype(np.float32))
    r_h3h = add_init(next_name("mgru_R"), r_mat.T.astype(np.float32))
    b_in = add_init(next_name("mgru_Wb"), b_vec[: 3 * hidden_size].astype(np.float32))
    b_rec = add_init(next_name("mgru_Rb"), b_vec[3 * hidden_size :].astype(np.float32))
    split_sizes = add_init(
        next_name("mgru_split"),
        np.array([hidden_size, hidden_size, hidden_size], dtype=np.int64),
    )
    one_const = add_init(next_name("mgru_one"), np.array(1.0, dtype=np.float32))
    zero_const = add_init(next_name("mgru_zero"), np.array(0.0, dtype=np.float32))
    seq_len_const = add_init(next_name("mgru_T"), np.array(seq_len, dtype=np.int64))
    cond_init = add_init(next_name("mgru_cond"), np.array(True, dtype=np.bool_))

    if reverse:
        rev_idx = add_init(
            next_name("mgru_rev_idx"),
            np.arange(seq_len - 1, -1, -1, dtype=np.int64),
        )
        x_scan = next_name("mgru_x_rev")
        m_scan = next_name("mgru_m_rev")
        nodes.append(helper.make_node("Gather", [x_tbf, rev_idx], [x_scan], axis=0))
        nodes.append(helper.make_node("Gather", [mask_tb1, rev_idx], [m_scan], axis=0))
    else:
        x_scan = x_tbf
        m_scan = mask_tb1

    # Precompute X @ W + Wb for all timesteps at once: [T, B, 3*H]
    x_proj_mm = next_name("mgru_xproj_mm")
    x_proj = next_name("mgru_xproj")
    nodes.append(helper.make_node("MatMul", [x_scan, w_i3h], [x_proj_mm]))
    nodes.append(helper.make_node("Add", [x_proj_mm, b_in], [x_proj]))

    # Build initial h_0 of shape [B, H] dynamically from x_tbf's batch dimension
    x_shape = next_name("mgru_xshape")
    idx_1 = add_init(next_name("mgru_idx1"), np.array([1], dtype=np.int64))
    b_dim = next_name("mgru_bdim")
    h_dim = add_init(next_name("mgru_hdim"), np.array([hidden_size], dtype=np.int64))
    h0_shape = next_name("mgru_h0shape")
    h0 = next_name("mgru_h0")
    nodes.append(helper.make_node("Shape", [x_tbf], [x_shape]))
    nodes.append(helper.make_node("Gather", [x_shape, idx_1], [b_dim], axis=0))
    nodes.append(helper.make_node("Concat", [b_dim, h_dim], [h0_shape], axis=0))
    nodes.append(
        helper.make_node(
            "ConstantOfShape",
            [h0_shape],
            [h0],
            value=numpy_helper.from_array(np.array([0.0], dtype=np.float32)),
        )
    )

    # Loop body graph
    bnodes: list[onnx.NodeProto] = []
    iter_in = helper.make_tensor_value_info("iter_num", TensorProto.INT64, [])
    cond_in = helper.make_tensor_value_info("cond_in", TensorProto.BOOL, [])
    h_prev_in = helper.make_tensor_value_info("h_prev", TensorProto.FLOAT, ["batch", hidden_size])

    bnodes.append(helper.make_node("Gather", [x_proj, "iter_num"], ["xt_3h"], axis=0))
    bnodes.append(helper.make_node("Gather", [m_scan, "iter_num"], ["mt_b1"], axis=0))
    bnodes.append(helper.make_node("Split", ["xt_3h", split_sizes], ["x_z", "x_r", "x_h"], axis=1))

    if linear_before_reset:
        # Keras reset_after=True: rec = h_prev @ R + Rb -> split into [r_z, r_r, r_h]
        bnodes.append(helper.make_node("MatMul", ["h_prev", r_h3h], ["rec_mm"]))
        bnodes.append(helper.make_node("Add", ["rec_mm", b_rec], ["rec_3h"]))
        bnodes.append(helper.make_node("Split", ["rec_3h", split_sizes], ["rec_z", "rec_r", "rec_h"], axis=1))
        bnodes.append(helper.make_node("Add", ["x_z", "rec_z"], ["z_pre"]))
        bnodes.append(helper.make_node("Sigmoid", ["z_pre"], ["z"]))
        bnodes.append(helper.make_node("Add", ["x_r", "rec_r"], ["r_pre"]))
        bnodes.append(helper.make_node("Sigmoid", ["r_pre"], ["r"]))
        bnodes.append(helper.make_node("Mul", ["r", "rec_h"], ["r_rec_h"]))
        bnodes.append(helper.make_node("Add", ["x_h", "r_rec_h"], ["hh_pre"]))
        bnodes.append(helper.make_node("Tanh", ["hh_pre"], ["hh"]))
    else:
        # Keras reset_after=False
        bnodes.append(helper.make_node("MatMul", ["h_prev", r_h3h], ["rec_mm"]))
        bnodes.append(helper.make_node("Split", ["rec_mm", split_sizes], ["rec_z", "rec_r", "_rec_unused"], axis=1))
        bnodes.append(helper.make_node("Add", ["x_z", "rec_z"], ["z_pre"]))
        bnodes.append(helper.make_node("Sigmoid", ["z_pre"], ["z"]))
        bnodes.append(helper.make_node("Add", ["x_r", "rec_r"], ["r_pre"]))
        bnodes.append(helper.make_node("Sigmoid", ["r_pre"], ["r"]))
        bnodes.append(helper.make_node("Mul", ["r", "h_prev"], ["r_h"]))
        bnodes.append(helper.make_node("MatMul", ["r_h", r_h3h], ["rh_mm"]))
        bnodes.append(helper.make_node("Split", ["rh_mm", split_sizes], ["_u1", "_u2", "rec_h"], axis=1))
        bnodes.append(helper.make_node("Add", ["x_h", "rec_h"], ["hh_pre"]))
        bnodes.append(helper.make_node("Tanh", ["hh_pre"], ["hh"]))

    # h_cand = z * h_prev + (1 - z) * hh
    bnodes.append(helper.make_node("Sub", [one_const, "z"], ["one_minus_z"]))
    bnodes.append(helper.make_node("Mul", ["z", "h_prev"], ["zh"]))
    bnodes.append(helper.make_node("Mul", ["one_minus_z", "hh"], ["omz_hh"]))
    bnodes.append(helper.make_node("Add", ["zh", "omz_hh"], ["h_cand"]))

    # Apply mask: h_next = where(mt, h_cand, h_prev); y_t = where(mt, h_cand, 0.0)
    bnodes.append(helper.make_node("Where", ["mt_b1", "h_cand", "h_prev"], ["h_next"]))
    bnodes.append(helper.make_node("Where", ["mt_b1", "h_cand", zero_const], ["y_t"]))
    bnodes.append(helper.make_node("Identity", ["cond_in"], ["cond_out"]))

    cond_out = helper.make_tensor_value_info("cond_out", TensorProto.BOOL, [])
    h_next_out = helper.make_tensor_value_info("h_next", TensorProto.FLOAT, ["batch", hidden_size])
    y_t_out = helper.make_tensor_value_info("y_t", TensorProto.FLOAT, ["batch", hidden_size])

    body_graph = helper.make_graph(
        nodes=bnodes,
        name=next_name("mgru_body"),
        inputs=[iter_in, cond_in, h_prev_in],
        outputs=[cond_out, h_next_out, y_t_out],
    )

    h_final = next_name("mgru_h_final")
    y_scan = next_name("mgru_y_scan")
    nodes.append(
        helper.make_node(
            "Loop",
            inputs=[seq_len_const, cond_init, h0],
            outputs=[h_final, y_scan],
            body=body_graph,
        )
    )

    if reverse:
        y_fwd_order = next_name("mgru_y_fwd_order")
        nodes.append(
            helper.make_node("Gather", [y_scan, rev_idx], [y_fwd_order], axis=0)
        )
        return y_fwd_order, h_final

    return y_scan, h_final


def export_keras_to_onnx(
    keras_path: Path = DEFAULT_KERAS_PATH,
    onnx_path: Path = DEFAULT_ONNX_PATH,
    verify: bool = True,
) -> Path:
    import tensorflow as tf

    model = tf.keras.models.load_model(keras_path, compile=False)

    input_shape = model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    seq_len = int(input_shape[1])
    num_features = int(input_shape[2])

    output_shape = model.output_shape
    if isinstance(output_shape, list):
        output_shape = output_shape[0]
    num_classes = int(output_shape[-1])

    initializers: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    counter = 0

    def next_name(prefix: str) -> str:
        nonlocal counter
        counter += 1
        return f"{prefix}_{counter}"

    def add_init(name: str, arr: np.ndarray) -> str:
        initializers.append(numpy_helper.from_array(arr, name=name))
        return name

    cur = "input_sequence"
    cur_rank = 3  # (batch, seq_len, features)
    active_mask_tb1: str | None = None

    for layer in model.layers:
        cls_name = layer.__class__.__name__

        if cls_name in ("InputLayer", "Dropout"):
            continue

        if cls_name == "Masking":
            mask_val = float(getattr(layer, "mask_value", 0.0))
            mv_const = add_init(
                next_name("mask_val"), np.array(mask_val, dtype=np.float32)
            )
            neq = next_name("mask_neq")
            neq_f = next_name("mask_neq_f")
            any_f = next_name("mask_any_f")
            zero_f = add_init(next_name("mask_zero_f"), np.array(0.0, dtype=np.float32))
            mask_bt1 = next_name("mask_bt1")
            mask_tb1 = next_name("mask_tb1")
            axes_2 = add_init(next_name("mask_axes"), np.array([2], dtype=np.int64))

            # mask_bt1[b, t, 0] = any(x[b, t, :] != mask_value)
            nodes.append(helper.make_node("Equal", [cur, mv_const], [neq]))
            nodes.append(helper.make_node("Not", [neq], [neq_f + "_bool"]))
            nodes.append(
                helper.make_node(
                    "Cast", [neq_f + "_bool"], [neq_f], to=TensorProto.FLOAT
                )
            )
            nodes.append(
                helper.make_node("ReduceSum", [neq_f, axes_2], [any_f], keepdims=1)
            )
            nodes.append(helper.make_node("Greater", [any_f, zero_f], [mask_bt1]))
            nodes.append(
                helper.make_node("Transpose", [mask_bt1], [mask_tb1], perm=[1, 0, 2])
            )
            active_mask_tb1 = mask_tb1
            continue

        if cls_name == "Bidirectional":
            fwd = layer.forward_layer
            bwd = layer.backward_layer
            if fwd.__class__.__name__ != "GRU" or bwd.__class__.__name__ != "GRU":
                raise ValueError(
                    f"Unsupported Bidirectional inner layer: {fwd.__class__.__name__}"
                )

            w_f, r_f, b_f, lbr_f = _gru_tensors(fwd)
            w_b, r_b, b_b, lbr_b = _gru_tensors(bwd)
            if lbr_f != lbr_b:
                raise ValueError("Mismatched reset_after in Bidirectional GRU")

            hidden_size = r_f.shape[1]
            return_sequences = bool(getattr(fwd, "return_sequences", False))

            # Transpose [B, T, F] -> [T, B, F]
            x_tbf = next_name("x_tbf")
            nodes.append(
                helper.make_node("Transpose", [cur], [x_tbf], perm=[1, 0, 2])
            )

            if active_mask_tb1 is not None:
                y_fwd, h_fwd = _build_masked_gru_loop(
                    x_tbf,
                    active_mask_tb1,
                    w_f,
                    r_f,
                    b_f,
                    lbr_f,
                    reverse=False,
                    seq_len=seq_len,
                    next_name=next_name,
                    add_init=add_init,
                    nodes=nodes,
                )
                y_bwd, h_bwd = _build_masked_gru_loop(
                    x_tbf,
                    active_mask_tb1,
                    w_b,
                    r_b,
                    b_b,
                    lbr_b,
                    reverse=True,
                    seq_len=seq_len,
                    next_name=next_name,
                    add_init=add_init,
                    nodes=nodes,
                )
                # Keras 3 Bidirectional consumes the mask and does not forward it to downstream layers
                active_mask_tb1 = None

                if return_sequences:
                    y_tb2h = next_name("mbigru_tb2h")
                    out = next_name("mbigru_seq_out")
                    nodes.append(
                        helper.make_node("Concat", [y_fwd, y_bwd], [y_tb2h], axis=2)
                    )
                    nodes.append(
                        helper.make_node("Transpose", [y_tb2h], [out], perm=[1, 0, 2])
                    )
                    cur = out
                    cur_rank = 3
                else:
                    out = next_name("mbigru_out")
                    nodes.append(
                        helper.make_node("Concat", [h_fwd, h_bwd], [out], axis=1)
                    )
                    cur = out
                    cur_rank = 2
            else:
                W = np.stack([w_f, w_b], axis=0)  # (2, 3*H, I)
                R = np.stack([r_f, r_b], axis=0)  # (2, 3*H, H)
                B = np.stack([b_f, b_b], axis=0)  # (2, 6*H)

                w_name = add_init(next_name("gru_W"), W)
                r_name = add_init(next_name("gru_R"), R)
                b_name = add_init(next_name("gru_B"), B)

                y_all = next_name("gru_Y")
                y_h = next_name("gru_Yh")
                nodes.append(
                    helper.make_node(
                        "GRU",
                        inputs=[x_tbf, w_name, r_name, b_name],
                        outputs=[y_all, y_h],
                        direction="bidirectional",
                        hidden_size=hidden_size,
                        linear_before_reset=lbr_f,
                    )
                )

                if return_sequences:
                    y_bt2h = next_name("y_bt2h")
                    nodes.append(
                        helper.make_node(
                            "Transpose", [y_all], [y_bt2h], perm=[2, 0, 1, 3]
                        )
                    )
                    shape_const = add_init(
                        next_name("shape_bt2h"),
                        np.array([0, seq_len, 2 * hidden_size], dtype=np.int64),
                    )
                    out = next_name("bigru_seq_out")
                    nodes.append(
                        helper.make_node("Reshape", [y_bt2h, shape_const], [out])
                    )
                    cur = out
                    cur_rank = 3
                else:
                    y_b2h = next_name("y_b2h")
                    nodes.append(
                        helper.make_node("Transpose", [y_h], [y_b2h], perm=[1, 0, 2])
                    )
                    shape_const = add_init(
                        next_name("shape_b2h"),
                        np.array([0, 2 * hidden_size], dtype=np.int64),
                    )
                    out = next_name("bigru_out")
                    nodes.append(
                        helper.make_node("Reshape", [y_b2h, shape_const], [out])
                    )
                    cur = out
                    cur_rank = 2

        elif cls_name == "GRU":
            w_f, r_f, b_f, lbr_f = _gru_tensors(layer)
            hidden_size = r_f.shape[1]
            return_sequences = bool(getattr(layer, "return_sequences", False))

            w_name = add_init(next_name("gru_W"), w_f[None, ...])
            r_name = add_init(next_name("gru_R"), r_f[None, ...])
            b_name = add_init(next_name("gru_B"), b_f[None, ...])

            x_tbf = next_name("x_tbf")
            nodes.append(
                helper.make_node("Transpose", [cur], [x_tbf], perm=[1, 0, 2])
            )

            y_all = next_name("gru_Y")
            y_h = next_name("gru_Yh")
            nodes.append(
                helper.make_node(
                    "GRU",
                    inputs=[x_tbf, w_name, r_name, b_name],
                    outputs=[y_all, y_h],
                    direction="forward",
                    hidden_size=hidden_size,
                    linear_before_reset=lbr_f,
                )
            )

            if return_sequences:
                y_bt1h = next_name("y_bt1h")
                nodes.append(
                    helper.make_node(
                        "Transpose", [y_all], [y_bt1h], perm=[2, 0, 1, 3]
                    )
                )
                shape_const = add_init(
                    next_name("shape_bth"),
                    np.array([0, seq_len, hidden_size], dtype=np.int64),
                )
                out = next_name("gru_seq_out")
                nodes.append(
                    helper.make_node("Reshape", [y_bt1h, shape_const], [out])
                )
                cur = out
                cur_rank = 3
            else:
                y_b1h = next_name("y_b1h")
                nodes.append(
                    helper.make_node("Transpose", [y_h], [y_b1h], perm=[1, 0, 2])
                )
                shape_const = add_init(
                    next_name("shape_bh"),
                    np.array([0, hidden_size], dtype=np.int64),
                )
                out = next_name("gru_out")
                nodes.append(
                    helper.make_node("Reshape", [y_b1h, shape_const], [out])
                )
                cur = out
                cur_rank = 2

        elif cls_name == "BatchNormalization":
            gamma, beta, mean, var = [w.astype(np.float32) for w in layer.get_weights()]
            eps = float(getattr(layer, "epsilon", 1e-3))
            scale = gamma / np.sqrt(var + eps)
            shift = beta - mean * scale

            scale_name = add_init(next_name("bn_scale"), scale)
            shift_name = add_init(next_name("bn_shift"), shift)

            scaled = next_name("bn_mul")
            out = next_name("bn_out")
            nodes.append(helper.make_node("Mul", [cur, scale_name], [scaled]))
            nodes.append(helper.make_node("Add", [scaled, shift_name], [out]))
            cur = out

        elif cls_name == "Dense":
            weights = layer.get_weights()
            W = weights[0].astype(np.float32)
            b = weights[1].astype(np.float32) if len(weights) > 1 else None

            w_name = add_init(next_name("dense_W"), W)
            mm = next_name("dense_mm")
            nodes.append(helper.make_node("MatMul", [cur, w_name], [mm]))

            if b is not None:
                b_name = add_init(next_name("dense_b"), b)
                pre_act = next_name("dense_add")
                nodes.append(helper.make_node("Add", [mm, b_name], [pre_act]))
            else:
                pre_act = mm

            act_fn = getattr(layer, "activation", None)
            act_name = getattr(act_fn, "__name__", "linear")
            if act_name == "relu":
                out = next_name("relu_out")
                nodes.append(helper.make_node("Relu", [pre_act], [out]))
                cur = out
            elif act_name == "softmax":
                out = next_name("softmax_out")
                nodes.append(
                    helper.make_node("Softmax", [pre_act], [out], axis=cur_rank - 1)
                )
                cur = out
            elif act_name == "linear":
                cur = pre_act
            else:
                raise ValueError(f"Unsupported Dense activation: {act_name}")

        else:
            raise ValueError(f"Unsupported Keras layer type: {cls_name}")

    # Rename final output tensor cleanly to "probabilities"
    nodes[-1].output[0] = "probabilities"

    graph = helper.make_graph(
        nodes=nodes,
        name="gesturecast_words_bigru",
        inputs=[
            helper.make_tensor_value_info(
                "input_sequence", TensorProto.FLOAT, ["batch", seq_len, num_features]
            )
        ],
        outputs=[
            helper.make_tensor_value_info(
                "probabilities", TensorProto.FLOAT, ["batch", num_classes]
            )
        ],
        initializer=initializers,
    )

    onnx_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    onnx.checker.check_model(onnx_model)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, str(onnx_path))

    if verify:
        import onnxruntime as ort

        sess = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        rng = np.random.default_rng(42)

        # Test 1: Random normalized sequence
        x_full = rng.normal(0.0, 0.5, size=(4, seq_len, num_features)).astype(np.float32)
        # Test 2: Leading zero-padded sequence (first 10 frames all zero)
        x_lead = x_full.copy()
        x_lead[:, :10, :] = 0.0
        # Test 3: Middle zero-padded sequence (frames 10..15 all zero)
        x_mid = x_full.copy()
        x_mid[:, 10:15, :] = 0.0
        # Test 4: All-zeros input
        x_zero = np.zeros((1, seq_len, num_features), dtype=np.float32)

        for label, batch in (
            ("full", x_full),
            ("leading_zero_padded", x_lead),
            ("middle_zero_padded", x_mid),
            ("all_zeros", x_zero),
        ):
            keras_out = np.asarray(model(batch, training=False).numpy(), dtype=np.float32)
            ort_out = np.asarray(
                sess.run(["probabilities"], {"input_sequence": batch})[0],
                dtype=np.float32,
            )
            max_diff = float(np.max(np.abs(keras_out - ort_out)))
            argmax_match = bool(
                np.all(np.argmax(keras_out, axis=-1) == np.argmax(ort_out, axis=-1))
            )
            print(
                f"[ONNX Verify:{label}] max_abs_diff={max_diff:.2e} argmax_match={argmax_match}"
            )
            if max_diff > 1e-4 or not argmax_match:
                raise RuntimeError(
                    f"ONNX parity check failed on {label}: max_diff={max_diff}"
                )

    print(
        f"[ONNX Export] Saved {onnx_path} ({onnx_path.stat().st_size / 1024 / 1024:.2f} MB)"
    )
    return onnx_path


if __name__ == "__main__":
    export_keras_to_onnx()
