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

Each neuron's input is a weighted linear combination of the outputs of the previous layer's neurons. Then we put that into the sigmoid function.

The linear combination of the previous layer is called z^(2) if it's the 2nd layer.

z^(2) = theta^(1)x = theta^(1)*a^(1)

a^(2) = g(z^(2))

a_0^(2) = 1, the bias unit.

z^(3) = theta^(2)*a^(2)

h(x) = a^(3) = g(z^(3)) <== this is the vectorized implementation of **forward propagation**

## Neural Network learning its own features

The final layer going into the final output neuron just looks like logistic regression. The last, hidden layer is learned features from the layer before that.

## Other network architectures

Example:

Input layer: size 3
Layer 2: size 3
Layer 3: size 2
Layer 4 (output layer): size 1

Output layer has to be size 1 because that's the usual logistic regression case.

# Examples and Intuitions 1

You can create an OR gate and an AND gate using a single-layer neural network.

The input layer is the bias unit, x_1, and x_2.

# Examples and Intuitions 2

You can compose neural networks together. AND, [ (NOT x_1) AND (NOT x_2) ], and OR can be composed to create the x_1 XNOR x_2 function in 2 layers.

This is a nonlinear decision boundary. As you add more layer, you are able to compute more and more complex functions.

# Multiclass classification

Extension of the one-vs-all method.

If we're doing 4-class classification, the output layer would have 4 units. Each output unit outputs 1 or 0 and it represents one class. Only 1 output unit should output 1. The rest would be 0. We represent the output value as a 4-dimensional vector.