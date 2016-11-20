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

## Large Margin Intuition

An SVM is a Large Margin Classifier.

If y = 1, we want theta_transpose * x >= 1, not just >= 0. 

Vice versa with y = 0 and theta_transpose * x <= 1. 

Don't just motivate the training algorithm to pick a good enough value, but actually a value that makes a more robust hypothesis. This ensures that the hypothesis (decision boundary) has a large distance (margin) between the decision boundary and the closest training examples on either side.

But slightly more nuanced: how to deal with a single outlier. What do you value more: fitting to the outlier, or having a large margin? When C is very large (smaller effect of regularization), we'd be more sensitive to the outlier and more likely to overfit. When C is smaller, we value large margin more than fitting to outliers.

# Kernels

# SVMs in Practice