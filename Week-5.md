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