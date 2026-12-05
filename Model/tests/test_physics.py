import torch

from src.masks import apply_mask, cartesian_mask, effective_acceleration
from src.models.data_consistency import DataConsistency
from src.transforms import chan_to_complex, complex_to_chan, fft2c, ifft2c


def random_complex(*shape):
    return torch.complex(torch.randn(*shape), torch.randn(*shape))


def test_fft_round_trip():
    image = random_complex(2, 31, 40)
    assert torch.allclose(ifft2c(fft2c(image)), image, atol=1e-5, rtol=1e-5)


def test_complex_channel_round_trip():
    image = random_complex(3, 17, 19)
    assert torch.equal(chan_to_complex(complex_to_chan(image)), image)


def test_mask_acceleration_and_center():
    mask = cartesian_mask(32, 100, acceleration=4, center_fraction=0.08, seed=7)
    assert effective_acceleration(mask) == 4.0
    assert mask[:, 46:54].all()
    assert torch.equal(mask, cartesian_mask(32, 100, 4, 0.08, 7))


def test_data_consistency_preserves_acquired_coefficients():
    full = random_complex(2, 32, 40)
    mask = cartesian_mask(32, 40, acceleration=4, center_fraction=0.1)
    measured = apply_mask(full, mask)
    proposal = random_complex(2, 32, 40)
    output = DataConsistency()(proposal, measured, mask)
    output_kspace = fft2c(output)
    assert torch.allclose(output_kspace[:, mask], measured[:, mask], atol=1e-5, rtol=1e-5)



def test_center_crop_matches_fastmri_offsets():
    from src.transforms import center_crop

    image = torch.arange(640 * 368, dtype=torch.float32).reshape(640, 368)
    cropped = center_crop(image, (320, 320))
    assert cropped.shape == (320, 320)
    # fastMRI convention: offset = (full - crop) // 2 on each axis.
    assert cropped[0, 0] == image[160, 24]
    odd = center_crop(torch.zeros(2, 640, 372), (320, 320))
    assert odd.shape == (2, 320, 320)
    complex_input = random_complex(3, 40, 44)
    assert torch.equal(center_crop(complex_input, (20, 20)), complex_input[:, 10:30, 12:32])


def test_center_crop_rejects_oversized_region():
    import pytest

    from src.transforms import center_crop

    with pytest.raises(ValueError):
        center_crop(torch.zeros(16, 16), (32, 8))
