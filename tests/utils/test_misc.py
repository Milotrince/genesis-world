import torch

from genesis.utils.misc import tensor_to_array

from .assertions import assert_allclose


def test_tensor_to_array_requires_grad():
    x = torch.ones(3, requires_grad=True)
    assert_allclose(tensor_to_array(2.0 * x), 2.0, tol=0.0)
