import torch
from typing import Tuple
import torch.nn.functional as F


def get_gaussian_1d(window_size: int, sigma: float):
    """
    Returns a 1 dimensional Gaussian
    """
    x = torch.arange(window_size) - window_size // 2
    if window_size % 2 == 0:
        x = x + 0.5
    gauss = torch.exp((-x.pow(2.0) / (2 * sigma ** 2)))
    return gauss / gauss.sum()


def get_gaussian_2d(window_size: Tuple[int, int], sigma: Tuple[float, float]):
    """
    Returns a 2 dimensional Gaussian and makes use of the fact that
    gaussian filters in 2 orthogonal dimensions are the
    outer products of the gaussian filters in each dimension
    """
    window_x, window_y = window_size
    sigma_x, sigma_y = sigma
    window_x = get_gaussian_1d(window_x, sigma_x)
    window_y = get_gaussian_1d(window_y, sigma_y)
    return torch.outer(window_x, window_y)


class GaussianBlur2d(torch.nn.Module):
    """
    Base classs for initializing a Gaussian Filter.
    """

    def __init__(self, window_size: Tuple[int, int], sigma: Tuple[float, float]):
        super(GaussianBlur2d, self).__init__()

        self.window_size = window_size
        self.sigma = sigma

        # get weights for the filter
        weight = get_gaussian_2d(self.window_size, self.sigma)

        # align shape to shape of PyTorch's system
        weight = weight.view(1, 1, *weight.size())
        # copy weights to each dimension
        weight_r = weight.repeat(3, *[1] * (weight.dim() - 1))

        # calculate padding to be used for the filter
        self.padding = int((weight_r.shape[-1] - 1)/2)

        # store the weights
        self.register_buffer('weight', weight_r)

    def forward(self, input):
        """
        Apply reflective padding to input and apply the Gaussian filter
        """
        output = F.conv2d(F.pad(input, ((self.padding,)*4),
                          'reflect'), weight=self.weight, groups=3)
        return output
