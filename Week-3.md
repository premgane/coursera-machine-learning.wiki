# Classification

Output is discrete values, or categories. Trying to predict why y is 0 or 1. 0 is "negative class" and 1 is "positive class". Later, we'll do multi-class classification, but for now, just binary.

## Approaches

### Linear regression

Just graph all the points as you would in a linear regression problem. Then, fit a line. And say that if the line predicts an output >= 0.5, the prediction is y=1. Otherwise, the prediction is y=0.

However, it's not ideal because just one outlier could change the line a lot. Even if there really is a threshold in the data where everything to the right of it has a label of 1, linear regression may not find it.

Also, the output of linear regression could be any number less than 0 or greater than 1, so it just feels wrong. So this is a bad approach.

### Logistic regression

The predictions are always between 0 and 1. This is a classification algorithm, but it just happens to have the word "regression" in its name.

# Hypothesis representation

In linear regression, h(x) = theta_transpose * x. Let's apply the function g(z) to this, where g(z) is:

g(z) = 1 / (1 + e^-z)

So, in logistic regression,

h_theta(x) = 1 / (1 + e^(-theta_transpose*x))