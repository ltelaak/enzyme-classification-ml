"""Check that the shipped checkpoints load and that all model interfaces work.

Uses synthetic inputs, so this is an interface and integrity check, not a
performance evaluation. Reported scores come from scripts/validate_checkpoints.py.
"""

from pathlib import Path
import numpy as np
import torch
from pca_transform import NpzPCA
from task_1.src.models import build_model as build_task1
from task_1.src.models import build_model_from_pretrained as load_task1
from task_2.src.models import build_model as build_task2
from task_2.src.models import build_model_from_pretrained as load_task2
from task_3.src.models import Task3Model


def main():
    root = Path(__file__).resolve().parents[1]
    torch.manual_seed(42)

    first = build_task1(root / "configs/task1.yaml").eval()
    second = build_task2(root / "configs/task2.yaml").eval()
    device = next(first.parameters()).device

    with torch.no_grad():
        out_one = first(torch.zeros(4, 128, device=device))
        out_two = second(torch.zeros(4, 128, device=device))

        assert out_one.shape == (4, 1)
        assert out_two.shape == (4, 7)
        assert torch.isfinite(out_one).all()
        assert torch.isfinite(out_two).all()

    # Load the trained checkpoints and confirm they carry learned weights.
    trained_one = load_task1().eval()
    trained_two = load_task2().eval()

    with torch.no_grad():
        probe = torch.zeros(4, 128, device=device)
        trained_out_one = trained_one(probe)
        trained_out_two = trained_two(probe)

        assert trained_out_one.shape == (4, 1)
        assert trained_out_two.shape == (4, 7)
        assert torch.isfinite(trained_out_one).all()
        assert torch.isfinite(trained_out_two).all()

        # A reloaded checkpoint must give bit-identical output.
        assert torch.equal(trained_out_one, load_task1().eval()(probe))
        assert torch.equal(trained_out_two, load_task2().eval()(probe))

        # Trained weights must differ from the freshly initialized networks.
        assert not torch.allclose(trained_out_one, out_one)
        assert not torch.allclose(trained_out_two, out_two)

    # Load the PCA transforms.
    pca_one = NpzPCA(root / "checkpoints/pca/task1_pca_reconstructed.npz")
    pca_two = NpzPCA(root / "checkpoints/pca/task2_pca_original.npz")

    # Check PCA transformations for numerical validity.
    test_input = torch.randn(4, 1024)

    for pca in (pca_one, pca_two):
        transformed = pca.transform(test_input.numpy())
        assert transformed.shape == (4, 128)
        assert np.isfinite(transformed).all()

    # Check the combined classification pipeline.
    pipeline = Task3Model(trained_one, trained_two, pca_one, pca_two)
    output = pipeline(test_input)

    assert output.shape == (4,)
    assert torch.isfinite(output).all()
    assert ((output >= 0) & (output <= 7)).all()

    print("Smoke test passed: checkpoints load, interfaces work (synthetic inputs only).")


if __name__ == "__main__":
    main()
