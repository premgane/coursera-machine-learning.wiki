# Cost Function and Backpropagation

## Cost Function

L = total number of layers in network

s_l = number of units (excluding bias unit) in layer l

Binary classification has 1 output unit. s_l = 1. K (number of classes) = 1.

In multi-class classification, s_l = K >= 3. If K == 2, then we can just use 1 output unit because it's binary classification.

Cost function of NN is a generalization as logistic regression. Instead of having one output vector, we'll have K of them. Here it is:

```
J(theta) = (-1/m) * sum from i=1 to m ( sum from k=1 to K y_k^(i) * log(h_theta(x^(i)) _k + (1-y_k^(i))*log(1-( h_theta(x^(i)) )_k ) + (lambda/2m) * sum of l=1 to L-1 ( sum of i=1 to s_l ( sum of j=1 to s_(l+1) (theta_(ji)^(l))^2 ))
```

The double-sum at the front is the sum of costs over the K output units.

For regularization, the i doesn't represent the i-th example! It's the i-th neuron in that layer. Also, we start at 1 for the two inner sums because we don't want to regularize the 0th (bias) unit row of theta.

## Backpropagation Algorithm

Need to minimize J(theta). So we need code to compute J(theta) and the partial derivative term w.r.t. all possible combos of i,j,l.

Intuition: for each node, delta_j^(l) is the error in activation of node j of layer l. This is the partial derivative of the cost function, actually. Or something like that.

E.g., for each output unit in layer L=4, delta_j^(4) = a_j^(4) - y_j. Remember that a_j^(4) = (h_theta(x))_j

Start with the output layer. Then compute the error at each layer going backward, based on the layer to the right of it. 

E.g., delta^(3) = [(theta^(3))_transpose * delta^(4)] .* g'(z^(3))

where g'(x) is the derivative of g(x). This is a^(i) .* (1 - a^(i))

There is no delta^(1) term because that's the input layer.

In a training set of > 1 example, here's what you do. Use a capital Delta_ij^(l) as an accumulator to add up, per layer (l), the error in each combo of node-to-next-layer's-node (i and j). This can be vectorized as:

Delta^(l) = Delta^(l) + delta^(l+1) * (a^(l))_transpose

So, for each training example, do Forward Propagation using that example's x, then a Backprop to accumulate all the errors in all the layers for that example's y. Then, move on to the next example and so on. Eventually, you'll end up with a capital Delta^(l) for each layer that has accumulated all the errors of all the connections between that layer and the next.

Finally, to get the partial derivative for layer l at edge i,j:

D_ij^(l) = (1/m) * (Delta_ij^(l) + [lambda * theta_ij^(l)])

## Backpropagation Intuition

The lowercase delta at a node is the sum of all the (delta * theta edge-weight) of all the edges that go out of the node.

So if we start (output layer, L) with the error of the predicted vs real output, we can multiply this error (delta) at the output node times each theta of each edge coming into it. If we have all these edges covered, we can move backward one layer.

At this previous layer L-1, for each node, we sum up the (delta of the output node * theta of the edge connecting to the output node). That becomes its delta. Now, we have the delta of each node in layer L-1, so we can move backward to L-2.

At L-2, we take the delta of each node and multiply by its corresponding edge's theta to get each current node's delta. And so on.

The bias unit always output +1 so there's no need to calculate deltas for them.

# Backpropagation in Practice

## Unrolling Parameters

To use advanced optimization algorithms like `fminunc` in Octave/Matlab, you can append the vector'd forms of Theta1, Theta2, ..., ThetaN to each other into one long vector. The same for partial derivative matrices D1, D2, etc.

```
ThetaVec = [Theta1(:); Theta2(:)]

DVec = [D1(:); D2(:)]
```

Then, when you get the results back, use `reshape()` to turn a vector slice into a N x M matrix of your choosing.

You can continue to use the regular, not-unrolled version when doing matrix multiplications and whatnot.

## Gradient Checking

Sometimes you can have bugs that tell you that cost function is decreasing but you'll end up with a bad bunch of weights. You can use gradient checking to ensure this doesn't happen.

To numerically estimate gradients, you can look at the slope in the slightly surrounding area of a point in the cost function. This would be a good estimation of the gradient function (i.e., the derivative, which is the tangent line at this point).

For partial derivatives, just add and subtract epsilon for the interesting theta only, then divide by 2*epsilong to get rise-over-run. Leave all the other thetas alone.

When you get back the DVec from backprop, make sure it's close to the approximated gradient matrix.

Gradient checking is only for testing for bugs in a couple of iterations of backprop. It's computationally expensive, so don't do it when you're actually doing backprop on lots of training examples.

## Random initialization

How do we initialize theta? Can't use the same number for all the weights. This is because all the nodes will be identical to each other. So all the weights in theta will stay identical.

Random initialization will implement symmetry breaking. Generate a random matrix, then bring it within a pre-determined range by multiplying it by 2*some_epsilon then subtracting some_epsilon.

## Putting It Together

To start, you need to pick an architecture for the NN. Factors:

1. number of input units is the dimension of features of the input
1. number of output units is number of classes
1. hidden layer: default is 1. If you have more than one layer, have the same number of hidden units in every layer.
1. number of units in each hidden layer: up to you.

These are the steps to train a NN:

1. Randomly initialize weights
1. Implement forward prop to get h(x) for any x input example vector
1. Implement code to compute cost function J(theta) -- sum the cost over all the classes if multi-class.
1. Implement backprop to get compute partial derivatives for all l, j, and k using the capital Delta.

Make sure to use gradient checking to compare against the numerical estimate.

J(theta) is non-convex in NN, so it's not guaranteed that you'll get to the global minimum. But it seems to get to at least a good local minimum.

# Application of Neural Networks

## Autonomous Driving

3 NNs trained on frames of video from a dashcam. Each NN is given training data from a different kind of road: 1 lane vs 2 lanes. Then, while driving, pick the output (steering direction) from the NN with the most confidence in its output.