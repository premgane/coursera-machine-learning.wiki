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

Intuition: for each node, delta_j^(l) is the error in activation of node j of layer l. 

E.g., for each output unit in layer L=4, delta_j^(4) = a_j^(4) - y_j. Remember that a_j^(4) = (h_theta(x))_j

Start with the output layer. Then compute the error at each layer going backward, based on the layer to the right of it. 

E.g., delta^(3) = [(theta^(3))_transpose * delta^(4)] .* g'(z^(3))

where g'(x) is the derivative of g(x). This is a^(i) .* (1 - a^(i))

There is no delta^(1) term because that's the input layer.

In a training set of > 1 example, here's what you do. Use a capital Delta_ij^(l) as an accumulator to add up, per layer (l), the error in each combo of node-to-next-layer's-node (i and j). This can be vectorized as:

Delta^(l) = Delta^(l) + delta^(l+1) * (a^(l))_transpose

So, for each training example, do Forward Propagation using that example's x, then a Backprop to accumulate all the errors in all the layers for that example's y. Then, move on to the next example and so on. Eventually, you'll end up with a capital Delta^(l) for each layer that has accumulated all the errors of all the connections between that layer and the next.

## Backpropagation Intuition

