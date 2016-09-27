# Multiple Features

Linear regression can also have multiple variables. Each input vector would have n dimensions.

x_n refers to the nth feature of the input feature vector. Also, remember that x^(i) refers to the i-th input vector in the data.

x^(3)_2 refers to the 2nd feature of the 3rd example input vector.

## Hypothesis for multiple features

h_theta(x) = theta_0 + (theta_1 * x_1) + ... + (theta_n * x_n)

To simplify,

x_0 = 1, which means x^(i)_0 = 1. This allows us to have 0-indexed input vectors, as well as a 0-indexed parameter vector theta.

h_theta(x) = (theta_0 * x_0) + ... + (theta_n * x_n)

x = [x_0, ..., x_n] <--(should be vertical, 1 by n matrix)

theta_Transpose = [theta_0, ..., theta_n] <--(horizontal, n by 1 matrix)

h_theta(x) = theta_Transpose * x => scalar

## Gradient Descent for Multiple Variables

Hypothesis is h_theta(x). Parameters is the vector theta, which is (n+1)-dimensional. We'll call the cost function just J(theta) instead of J(theta_0, ..., theta_n).

Gradient descent looks like this:

Simultaneously update for every j = 0, ..., n.

theta_j = theta_j - alpha*(partial derivative w.r.t. theta_j)*J(theta)

where alpha is the learning rate. You get:

theta_j = theta_j - alpha * (1/m) * sum from i=1 to m (h_theta(x^(i)) - y^(i)) * x^(i)_j)

where m is the number of training examples. See [Week 1](Week-1) for explanation of the single-variable case.