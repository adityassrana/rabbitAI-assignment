import torch
import torchvision
import kornia
import matplotlib.pyplot as plt
import argparse
import sys
import time
import logging
from utils import EarlyStopping


def parse_args(args=sys.argv[1:]):
    """
    Utility function for parsing command line arguments
    """
    parser = argparse.ArgumentParser(
        description='A simple script for finding the standard deviation of the Gaussian filter used to blur an image')

    parser.add_argument(
        "--original", default="input.png", help="path to the original image")
    parser.add_argument(
        "--blurred", default="blurred.png", help="path to the blurred image")
    parser.add_argument("--lr", type=float, default=0.1,
                        help="base learning rate to use for gradient descent")
    args = parser.parse_args(args)
    return args


def get_optimal_window_size(sigma: float):
    """
    Returns the optimal window size for a Gaussian filter
    which is equal to six times the standard deviation of the filter.
    Also ensures that the window size is odd.
    """
    window_size = int(6*sigma)
    if window_size % 2 == 1:
        return window_size
    else:
        return window_size - 1


def optimize(x_original, x_blur, lr, early_stopping, device):
    """
    Returns most likely value of sigma by optimizing for the Mean Square Error(MSE)
    between the given blurred image and the blurred image generated from the
    parametrized filter.
    """

    # Create a sigma parameter for the Gaussian filter
    sigma_model = torch.nn.Parameter(torch.Tensor([1.0]))
    sigma_model = sigma_model
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam([sigma_model], lr=lr)

    iterations = 0
    losses = []

    x_original, x_blur = x_original.to(device), x_blur.to(device)

    while True:

        # get optimal window size for Gaussian kernel
        optimal_window_size = get_optimal_window_size(sigma_model.item())
        # create parametrized Gaussian kernel
        gauss_model = kornia.filters.GaussianBlur2d(
            (optimal_window_size, optimal_window_size), (sigma_model, sigma_model))
        # generate blurred image
        x_blur_model = gauss_model(x_original.float())
        # compare generated blurred image with provided blurred image
        loss = criterion(x_blur.float(), x_blur_model.float())*255*255
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        # increase counter
        iterations += 1
        losses.append(loss.item())
        early_stopping(loss.item())

        if early_stopping.early_stop:
            print("Early stopping")
            break

    print(
        f"Iterations:{iterations} sigma_model:{sigma_model.item():}, MSE Loss: {loss.item()}")
    print(f"The value of sigma is {sigma_model.item()}")
    plt.plot(losses)
    plt.savefig('loss_curve.png')
    return sigma_model.item()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO,
                        format='[%(levelname)s] - %(message)s')

    args = parse_args()
    logging.info(args)

    # Run script on GPU if available
    if torch.cuda.is_available():
        logging.info('GPU is available, setting device to CUDA')
    else:
        logging.warning('No GPU found. Running on CPU')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    x = torchvision.io.read_image(args.original).unsqueeze(0).float()/255
    x_blur = torchvision.io.read_image(args.blurred).unsqueeze(0).float()/255

    # Setup parameters for terminating condition for optimization
    early_stopping = EarlyStopping(
        patience=40, verbose=True, delta=0.0001, trace_func=logging.info)

    start_time = time.time()
    # Run optimization
    optimize(x, x_blur, lr=args.lr,
             early_stopping=early_stopping, device=device)
    print("--- %s seconds ---" % (time.time() - start_time))
