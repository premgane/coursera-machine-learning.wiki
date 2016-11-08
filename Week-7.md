# Large Margin Classification

## Optimization Objective

Support Vector Machine sometimes gives cleaner and simpler way of learning complex hypothesis.

Let's start with logistic regression and modify it a bit to get to SVMs.

If y = 1, we want h(x) =~ 1 && theta_transpose * x >> 0
And vice versa for y = 0.

Cost of example is manipulated in a way that if the prediction is correct, the cost is 0. In the usual logistic regression cost function, it would be a small number (that would decrease as the prediction grows in the same direction as either 0 or 1).

For SVM, we don't use lambda as the regularization parameter. Instead of:

A + lambda*B

we use:

CA + B

where C is equivalent to 1/lambda: a bigger C is a smaller effect of the regularization term. This is just by convention.

SVM's hypothesis doesn't give a real number, just a prediction of value 0 or 1.

# Kernels

# SVMs in Practice