import os
from collections import Counter

import pytest
import torch
from transformers import AutoConfig

from experiments.security.attacks import classifier, token_f1
from experiments.security.run_security import main, FAMILIES
from lotus.qwen3.modeling_qwen3 import Qwen3DecoderLayer, SecureQwen3DecoderLayerV3


@pytest.mark.parametrize("flags", [[], ["--smoke"]])
def test_checkpoint_and_splits_required(tmp_path, flags, capsys):
    report = tmp_path / "report.json"
    with pytest.raises(SystemExit):
        main([*flags, "--output", str(report)])
    error = capsys.readouterr().err
    assert all(flag in error for flag in ("--model", "--train-file", "--test-file"))
    assert not report.exists()


def test_no_fallback_to_random_weights(tmp_path):
    report = tmp_path / "report.json"
    (tmp_path / "config.json").write_text('{"model_type":"llama"}')
    with pytest.raises(ValueError, match="Qwen3"):
        main(["--smoke", "--offline", "--model", str(tmp_path),
              "--train-file", "train.txt", "--test-file", "test.txt",
              "--output", str(report)])
    assert not report.exists()


def test_six_families_and_masks(tmp_path):
    paths = [os.getenv("LOTUS_TEST_" + key) for key in ("MODEL", "TRAIN", "TEST")]
    if not all(paths):
        pytest.skip("set LOTUS_TEST_MODEL, LOTUS_TEST_TRAIN and LOTUS_TEST_TEST for real inference")
    model, train, test = paths
    depth = AutoConfig.from_pretrained(model, local_files_only=True).num_hidden_layers
    calls = Counter()

    def count_last_block(module, inp, out):
        if isinstance(module, (Qwen3DecoderLayer, SecureQwen3DecoderLayerV3)):
            if module.layer_idx == depth - 1:
                calls[type(module)] += 1

    with torch.nn.modules.module.register_module_forward_hook(count_last_block):
        result = main(["--smoke", "--offline", "--model", model,
                       "--train-file", train, "--test-file", test,
                       "--output", str(tmp_path / "report.json")])
    assert result["run"] == "checkpoint-smoke"
    assert result["checkpoint"]["layers"] == depth
    assert calls == {Qwen3DecoderLayer: 5, SecureQwen3DecoderLayerV3: 10}
    assert len(set(result["split_sha256"])) == 2
    assert set(result["variants"]) == {"none", "beta", "lotus"}
    for name, variant in result["variants"].items():
        assert set(variant["attacks"]) == set(FAMILIES)
        assert variant["max_f1_pct"] == max(x["token_f1_pct"] for x in variant["attacks"].values())
        if name != "lotus":
            assert variant["delta_align_pct"] == pytest.approx(100, abs=0.1)


def test_repeated_tokens_and_semi():
    assert token_f1(torch.tensor([[2, 2, 1]]), torch.tensor([[2, 1, 3]])) == pytest.approx(2/3)
    with pytest.raises(ValueError, match="ground truth"):
        classifier(None, None, torch.tensor([1]), None, "SEMI", 1)
