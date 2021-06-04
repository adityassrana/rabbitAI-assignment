# Report

The report for the task can be found in `LOG.md`

# Task Description

The goal is to create a differentiable [gaussian blur](https://en.wikipedia.org/wiki/Gaussian_blur) filter for pytorch and use it to estimate the amount of blur on the provided images.

Gaussian blur (also called gaussian filtering) is a [2d convolution](https://homepages.inf.ed.ac.uk/rbf/HIPR2/gsmooth.htm) hence a pytorchs Conv2d would be appropriate to use.
Note that you do not want to estimate a full (arbitrary) 2D convolution kernel but just the blur amount, which is given by sigma. Hence torch.nn.functional.conv2d() should be used, where the weights are defined by the gaussian kernel.

Please implement, in pytorch:

- a gaussian blur function
- apply this function to the included input.png image with some sigma, to check that it indeed blurs the image
- calculate the loss between the blurred.png image and the blur you apply to input.png
- make certain that the function is differentiable with respect to the blur strength (sigma) by checking the gradient for the sigma parameter is non-zero when doing backpropagation on the loss calculated above
- estimate the correct sigma which was used to generate blur.png from input.png, by optimizing sigma using e.g. Adam or SGD

While doing this please:

- please **frequently** commit meaningful intermediate steps and mention (e.g. in the commit message) or document (e.g. in a markdown log file) issues you found, or whenever you solved a bug
- if you can't solve some step, please write down what you think where the problem likely is and how you would proceed solving it (e.g. researching some topic, trying out certain experiments)
- you may use **any** method and shortcut to solve this task that you would also use at work (e.g. searching google, stackoverflow), but you **must** implement the function yourself