# Find the Gaussian

A simple script for finding the standard deviation of the Gaussian filter used to blur an image.
A sample usage of the Gaussian filter implemented along with the loss functions can be found in `sample_usage.ipynb`

## Results

The value of $\sigma$ used for blurring the image is 2.604 as per my experiments.

## Implementation Details

- Reflective padding is used for padding the input before applying the Gaussian filter
- The window size of the gaussian filter for a given std $\sigma$, is automatically chosen to be int($6\sigma$). This is the optimal size as values outside of $3\sigma$ on each side of a Gaussian distribution do not contribute much. For implementation convenience, the window size is readjusted to be an odd number in all cases. The function for this can be found in `utils.py`
- The value of sigma is initialized as 1.0
- The loss function used for minimization used is Mean Squared Error (MSE) along with Adam Optimizer with a `learning rate` of 0.1
- The optimization is run until there is no more improvement in the MSE objective. This is implemented using an EarlyStopping object that can be found in `utils.py`. The values used are `delta=1e-4`, which is the minimum change in the monitored quantity to qualify as an improvement and `patience=40`, which controls the number of iterations the program will wait since the last time validation loss improved

## Script Usage

The optimization can be run using the command below. If a GPU is available, it will be used by default. It also saves a plot of the loss_curve as `loss_curve.png`

````
$ python find_sigma.py
````

### Full Script Usage

````
$ python find_sigma_pytorch.py -h
usage: find_sigma_pytorch.py [-h] [--original ORIGINAL] [--blurred BLURRED] [--lr LR]

A simple script for finding the standard deviation of the Gaussian filter used to blur an image

optional arguments:
  -h, --help           show this help message and exit
  --original ORIGINAL  path to the original image
  --blurred BLURRED    path to the blurred image
  --lr LR              base learning rate to use for gradient descent
````