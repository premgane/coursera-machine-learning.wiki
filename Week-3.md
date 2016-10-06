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

In linear regression, h_theta(x) = theta_transpose * x. Let's apply the function g(z) to this, where g(z) is:

g(z) = 1 / (1 + e^-z)

This is a **sigmoid function** aka **logistic function**. So, in logistic regression,

h_theta(x) = 1 / (1 + e^(-theta_transpose*x))

Sigmoid function asymptotes at 0 on the left side and 1 on the right side.

## Interpretation of the hypothesis output

h_theta(x) is the estimated probability that y=1 on input x.

h_theta(x) = P(y=1 | x; theta)

P(y=0 | x; theta) = 1 - P(y=1 | x; theta) = 1 - h_theta(x)

# Decision Boundary

We make the prediction that y will be 1 when h_theta(x) >= 0.5, and vice-versa.

The place on the graph that the line crosses 0.5 is the point where everything to the left is predicted as y=0 and everything to the right is predicted as y=1.

From the definition of g(z), we can figure out that **we'll predict y=1 when theta_transpose * x >= 0**.

The **decision boundary** is the line described by the equation **theta_transpose * x = 0**. It divides the region where y=0 from the region where y=1.