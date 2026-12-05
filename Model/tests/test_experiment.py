from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from src.data import ReconstructionDataset
from src.experiment import load_checkpoint, run_epoch, save_checkpoint
from src.models import UnrolledReconstructor


class TinyCompleteDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, index):
        generator = torch.Generator().manual_seed(index)
        kspace = torch.complex(torch.randn(16, 20, generator=generator), torch.randn(16, 20, generator=generator))
        return {"kspace": kspace, "target": None, "volume": f"v{index}.h5", "slice": 0}


def test_training_epoch_and_checkpoint_resume(tmp_path: Path):
    loader = DataLoader(ReconstructionDataset(TinyCompleteDataset(), center_fraction=0.1), batch_size=1)
    model = UnrolledReconstructor(cascades=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_loss = run_epoch(model, loader, torch.device("cpu"), optimizer)
    validation_loss = run_epoch(model, loader, torch.device("cpu"))
    assert train_loss > 0 and validation_loss > 0
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(checkpoint, model, optimizer, 3, {"seed": 42}, validation_loss)
    restored = UnrolledReconstructor(cascades=1)
    restored_optimizer = torch.optim.Adam(restored.parameters())
    state = load_checkpoint(checkpoint, restored, restored_optimizer)
    assert state["epoch"] == 3
    for expected, actual in zip(model.parameters(), restored.parameters()):
        assert torch.equal(expected, actual)


def test_cropped_target_drives_loss_on_central_region():
    dataset = ReconstructionDataset(TinyCompleteDataset(), center_fraction=0.1, crop_size=(8, 10))
    sample = dataset[0]
    assert sample["target"].shape == (8, 10)
    assert sample["measured_kspace"].shape == (16, 20)
    loader = DataLoader(dataset, batch_size=1)
    model = UnrolledReconstructor(cascades=1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    assert run_epoch(model, loader, torch.device("cpu"), optimizer) > 0
