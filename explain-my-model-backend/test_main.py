"""Run with: python test_main.py (no weights are downloaded)."""
import torch
import torchvision.models as models
from PIL import Image

import main


def heatmap(width, height):
    model = models.resnet18(weights=None).eval()
    image = Image.effect_noise((width, height), 80).convert("RGB")
    tensor = main.transform(image).unsqueeze(0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    layer = main.get_gradcam_heatmap(model, tensor, image, "resnet18", "layer4")
    return model, before, layer


def test_heatmap_leaves_the_model_unchanged():
    model, before, _ = heatmap(300, 300)
    assert not model.training
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name


def test_heatmap_covers_only_what_the_model_saw():
    _, _, layer = heatmap(800, 400)
    assert layer.shape == (400, 800, 4)
    rows, cols = layer[..., 3].nonzero()
    assert (cols.min(), cols.max() + 1) == (225, 575)
    assert (rows.min(), rows.max() + 1) == (25, 375)


if __name__ == "__main__":
    test_heatmap_leaves_the_model_unchanged()
    test_heatmap_covers_only_what_the_model_saw()
    print("ok")
