from __future__ import annotations

from qfast.runtime.decode_strategy import build_decode_strategy, configure_default_decode_env


def test_default_decode_strategy(monkeypatch):
    for name in (
        "QFAST_QKVZ_GROUPED_DECODE",
        "QFAST_MLP_DECODE_MODE",
        "QFAST_MLP_DOWN_MODE",
        "QFAST_MLP_GATE_UP_DECODE_KERNEL",
        "QFAST_LINEAR_PROJ_DECODE_PROFILE",
        "QFAST_FULL_ATTN_SPLITSEQ_MIN_SEQ",
        "QFAST_FULL_ATTN_SPLITSEQ_TILE",
    ):
        monkeypatch.delenv(name, raising=False)
    configure_default_decode_env()

    strategy = build_decode_strategy(kv_len=2048)

    assert strategy.is_default_fast_path
    assert strategy.execution == "normal_loop"
    assert strategy.full_attention_path == "splitseq_tile64"
    assert strategy.linear_attention_input_projection == "decode_qkv_z_a_b_fused_default"
    assert strategy.mlp_gate_up_path == "dual_gemv_silu_fused"
    assert strategy.mlp_down_path == "down_gemv_residual_fused"
    assert strategy.experimental_paths == ()


def test_experimental_decode_strategy_is_explicit(monkeypatch):
    monkeypatch.setenv("QFAST_QKVZ_GROUPED_DECODE", "v2")
    monkeypatch.setenv("QFAST_MLP_DOWN_MODE", "split")
    monkeypatch.setenv("QFAST_LINEAR_PROJ_DECODE_PROFILE", "split")

    strategy = build_decode_strategy(kv_len=4096, use_graph=True)

    assert not strategy.is_default_fast_path
    assert "graph_device_seq" in strategy.experimental_paths
    assert "qkvz_grouped_v2" in strategy.experimental_paths
    assert "linear_projection_split_profile" in strategy.experimental_paths
    assert "mlp_down_residual_split_profile" in strategy.experimental_paths


def test_mlp_gate_up_kernel_experiment_is_explicit(monkeypatch):
    monkeypatch.setenv("QFAST_MLP_GATE_UP_DECODE_KERNEL", "fastsilu")

    strategy = build_decode_strategy(kv_len=2048)

    assert not strategy.is_default_fast_path
    assert strategy.mlp_gate_up_path == "dual_gemv_fast_silu_fused"
    assert "mlp_gate_up_fastsilu_kernel" in strategy.experimental_paths
