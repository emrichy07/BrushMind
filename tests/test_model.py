"""Unit tests for src/brushmind/model.py (untrained weights, so no download needed)."""
import torch

from src.brushmind.model import build_model, load_checkpoint, set_backbone_trainable


def test_build_model_output_shape():
    model = build_model(5, pretrained=False)
    model.eval()
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 5)


def test_freezing_backbone_leaves_only_classifier_trainable():
    model = build_model(5, pretrained=False)
    set_backbone_trainable(model, False)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(name.startswith("fc.") for name in trainable)


def test_unfreezing_backbone_makes_everything_trainable():
    model = build_model(5, pretrained=False)
    set_backbone_trainable(model, False)
    set_backbone_trainable(model, True)
    assert all(p.requires_grad for p in model.parameters())


def test_last_block_only_trains_layer4_and_classifier():
    model = build_model(5, pretrained=False)
    set_backbone_trainable(model, True, last_block_only=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith(("layer4.", "fc.")) for n in trainable)
    assert any(n.startswith("layer4.") for n in trainable)


def test_checkpoint_round_trip(tmp_path):
    model = build_model(3, pretrained=False)
    model.eval()
    path = tmp_path / "model.pt"
    torch.save({"model_state": model.state_dict(),
                "class_names": ["a", "b", "c"]}, path)

    loaded, class_names = load_checkpoint(path)
    assert class_names == ["a", "b", "c"]
    x = torch.randn(1, 3, 224, 224)
    assert torch.allclose(model(x), loaded(x), atol=1e-6)