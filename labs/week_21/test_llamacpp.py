import json
import socket

import pytest

from labs.week_21 import llamacpp as lc

QUANTIZE_LOG = """
[ 231/ 272] blk.9.ffn_up.weight - [ 576, 1536, 1, 1], type = f16, converting to q5_0 size = 1.69 MiB -> 0.58 MiB
llama_model_quantize_impl: model size  =   256.63 MiB (16.0042 BPW)
llama_model_quantize_impl: quant size  =    87.48 MiB ( 5.4551 BPW)
llama_model_quantize_impl: WARNING: 180 of 272 tensor(s) required fallback quantization
"""

PPL_LOG = """
[1]17.2533,[2]20.1150,[3]19.6619,[4]19.9416,
Final estimate: PPL = 23.2834 +/- 1.08716
"""

HELLASWAG_LOG = """
task	acc_norm	95% confidence interval
1	100.00000000%	[20.6549%, 100.0000%]
2	100.00000000%	[34.2380%, 100.0000%]
39	82.05128205%	[67.3320%, 91.0227%]
40	82.50000000%	[68.0500%, 91.2546%]
"""


def test_parse_quantize_log():
    info = lc.parse_quantize_log(QUANTIZE_LOG)
    assert info == {
        "model_size_mib": 256.63,
        "model_size_bpw": 16.0042,
        "quant_size_mib": 87.48,
        "quant_size_bpw": 5.4551,
        "fallback_tensors": 180,
    }


def test_parse_perplexity_and_hellaswag():
    assert lc.parse_perplexity(PPL_LOG) == (23.2834, 1.08716)
    assert lc.parse_hellaswag(HELLASWAG_LOG) == pytest.approx(0.825)
    with pytest.raises(ValueError):
        lc.parse_perplexity("no estimate here")


def test_parse_bench_json():
    rows = [
        {
            "n_prompt": 256,
            "n_gen": 0,
            "avg_ts": 566.9361,
            "stddev_ts": 12.04,
            "model_type": "llama 256M Q8_0",
        },
        {
            "n_prompt": 0,
            "n_gen": 64,
            "avg_ts": 171.25,
            "stddev_ts": 7.0,
            "model_type": "llama 256M Q8_0",
        },
    ]
    assert lc.parse_bench_json(json.dumps(rows)) == {
        "pp_tps": 566.9,
        "pp_tps_std": 12.0,
        "tg_tps": 171.2,
        "tg_tps_std": 7.0,
        "model_type": "llama 256M Q8_0",
    }


def test_hellaswag_file_format(output_dir):
    rows = [
        {
            "prompt": "The capital of France is",
            "choices": ["Paris", "Rome", "Oslo", "Bern"],
            "answer": 0,
        }
    ]
    lines = lc.write_hellaswag_file(rows, output_dir / "hs.txt").read_text().splitlines()
    assert lines == ["The capital of France is", "0", "Paris", "Rome", "Oslo", "Bern"]
    with pytest.raises(ValueError):
        lc.write_hellaswag_file([{**rows[0], "choices": ["a", "b"]}], output_dir / "bad.txt")


def test_free_port_skips_busy_ports():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        busy = s.getsockname()[1]
        assert lc.free_port(busy, busy + 20) != busy


@pytest.mark.skipif(not (lc.bin_dir() / "llama-cli").exists(), reason="llama.cpp not downloaded")
def test_release_binary_reports_pinned_build():
    assert f"build {lc.TAG.lstrip('b')}" in lc.version()
