# Non-linear Hypotheses

Linear regression or logistic regression can learn weird boundary conditions by adding higher order polynomial terms. This might be fine for just 2 features (x_1 and x_2). But it's too many if you have hundreds or thousands of features. If you have cubic features, the feature space grows with O(n^3). In a lot of applications, we'll have hundreds or thousands of features.

In image recognition / machine vision tasks, feature spaces can be huge b/c each pixel is its own parameter.

# Neurons and the Brain

Old concept. From 80s, 90s. Diminished in 90s. Recent resurgence b/c computationally expensive.

# Model Representation

Neuron model: logistic unit. Each neuron is a logistic regression classifier, where the sigmoid function is the "activation function".

Inputs: x_1, x_2, ..., x_n. Also, x_0 bias unit.

"Weights" == parameters

Every layer of a neural network has a bias unit that doesn't take any inputs.

Every neural network has an input layer, output layer, and at least one hidden layer.

a_i^(j) = activation unit i in layer j. A neuron in a hidden layer is called an activation unit.

theta^(j) = matrix of weights controlling function that maps layer j to j+1. So, each layer gets its own theta matrix.

If network has s_j units in layer j, and s_(j+1) units in layer j+1, then theta^(j) will be size s_(j+1) by s_j + 1 (because of bias unit). The inputs will count the bias but the output will not -- the next layer's bias unit has nothing to do with this layer's outputs.

Output layer has only one unit: h_theta(x)

# Model Representation II

