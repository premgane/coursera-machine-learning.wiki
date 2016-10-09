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

The way our logistic function g behaves is that when its input is greater than or equal to zero, its output is greater than or equal to 0.5.

## Interpretation of the hypothesis output

h_theta(x) is the estimated probability that y=1 on input x.

h_theta(x) = P(y=1 | x; theta)

P(y=0 | x; theta) = 1 - P(y=1 | x; theta) = 1 - h_theta(x)

# Decision Boundary

We make the prediction that y will be 1 when h_theta(x) >= 0.5, and vice-versa.

The place on the graph that the line crosses 0.5 is the point where everything to the left is predicted as y=0 and everything to the right is predicted as y=1.

From the definition of g(z), we can figure out that **we'll predict y=1 when theta_transpose * x >= 0**.

The **decision boundary** is the line described by the equation **theta_transpose * x = 0**. It divides the region where y=0 from the region where y=1.

The decision boundary is independent of the dataset. We can learn a decision boundary from the dataset, but make the distinction that the decision boundary exists there in the space even if there's no data.

## Non-linear decision boundaries

We can get non-linear decision boundaries by having polynomial terms in the hypothesis. For example, you'd have theta_0 + theta_1 * x_1 + theta_2 * x_2 + theta_3 * x_1^2 + theta_4 * x_2^2. This can allow you to have a circle as a decision boundary if theta turns out to be [1, 0, 0, -1, -1]. theta_transpose * x would be 0 = 1 - x_1^2 - x_2^2.

# Cost function

The linear regression cost function (sum of squared errors) doesn't work here because it would be non-convex here. This means J(theta) would have many local minima and it won't be bowl-shaped.

We need to come up with a different cost function J(theta) that is convex:

Cost(h(x), y) = {

-log(h(x)) if y = 1

-log(1 - h(x)) if y = 0

}

With this cost function:


#### When y = 1

cost = 0 if y = 1 and h(x) = 1. As h(x) approaches 0, the limit of Cost goes to infinity.

#### When y = 0

cost = 0 if y = 0 and h(x) = 0. As h(x) approaches 1, the limit of Cost goes up to infinity.

# Simplified Cost Function and Gradient Descent

Because y is either 0 or 1, we can combine the two cases of the cost function:

Cost(h(x), y) = -y log(h(x)) - (1-y) log(1 - h(x))

If you plug in 0 for y, the first term disappears. If you plug in 1, the second term disappears. This is a simpler, more elegant way of writing the cost function.

This cost function is derived from Maximum Likelihood Estimation.

To fit parameters theta, we need to find the theta that minimizes J(theta).

To make a prediction given a new x, we just plug it into h(x), which is the sigmoid function. The output will be the probability that y=1 given x and theta.

## Gradient descent

We want min_theta J(theta), so we simultaneously update theta_j for all j.

The update rule looks identical to linear regression, except h(x) is now the sigmoid function.

So the non-vectorized cost function J(theta) we'll use for gradient descent is:

-(1/m) * sum from i=1 to m of: y^(i) log(x^(i)) + (1-y^(i)) log(1 - h(x^(i)))

To get the minimum of J(theta) we will plug the partial derivative of J(theta) and plug it into our generic update rule

theta_j := alpha * Partial deriv w.r.t theta_j of J(theta)

With the partial deriviative plugged in, it's cosmetically identical to linear regression:

theta_j := theta_j - alpha * sum from i=1 to m of (h(x^(i)) - y^(i)) * x_j^(i)

However, remember that h(x) is now really g(h(x)), which means the sigmoid function is applied to linear regression's h(x).

h(x) = 1 / (1 + e^(-theta_transpose * x))

### Feature scaling

Feature scaling also works for logistic regression.

# Advanced optimization

Gradient descent is not the only algo we can use. Conjugate gradient, BFGS, and L-BFGS are alternatives. All we need to do is provide functions to compute J(theta) and partial derivative of J(theta) w.r.t. theta.

The other ones have some advantages: no need to manually pick alpha, usually faster than gradient descent.

You can also use these for linear regression.

# Multiclass classification: one-vs-all

You can use logistic regression for multiclass classification. Multiclass, for example, is trying to classify not just y=1 vs y=0, but including y=2 and y=4 as well.

One-vs-all takes a 3-class classification problem and treats it as 3 different 1-class classification problems. So you end up with 3 different h_theta(x), which we denote as:

h^(i)_theta(x)

where i stands for which class we are interested in as the positive class. To make a prediction, run all 3 classifiers and pick the one with the highest confidence that y=i where i is the label of the class.

# Overfitting

Linear and logistic regression might fall prey to overfitting.

Underfitting is synonymous with "high bias", and it means it's a poor fit for the data.

When you have too many parameters (theta is too long of a vector), your decision boundary or linear regression line might be too trying too hard to fit to the training set. The linear regression line might touch every single training example by being really wiggly. It doesn't **generalize** well to test data.

## How do we address the problem of overfitting?

Sometimes, we might have a lot of features that we believe is important.

1. Reduce number of features. We could manually look through the features and make decisions on which to keep. Or, use a model selection algo that can make these decisions for us.

2. Regularization. Keep all the features, but reduce the magnitude/values of the parameters. This works well when we have a lot of features that all contribute a bit to the prediction task.

# Regularization: Cost function

Let's say we have theta_0, 1, 2, 3, and 4. Let's penalize theta_3 and theta_4 in the cost function by adding terms at the end to multiply theta_3 and theta_4 by 1000. So when calculating the cost of any given theta, it will shy away from having large theta_3 and 4, so we minimize those parameters.

We can actually do this for all parameters by adding a term to the cost function J(theta):

J(theta) = (1/2m) * [ sum of i=1 to m of ( (h(x^(i)) - y^(i))^2 ) + ( lambda * sum of j=1 to n of theta_j^2 ) ]

This regularized cost function will ensure that we strike the right balance of finding the right parameters to minimize the mean squared error (first term) vs. minimize the values of the parameters themselves (second term).

If the lambda is too large, we'll underfit because we'll prioritize minimizing the parameters much more than we prioritize minimizing the mean squared error. We'll just end up with a horizontal line, which will be the value of theta_0.

It is possible to have an algo pick lambda for us.

# Regularization: Linear Regression

In gradient descent, the update rule for theta_0 needs to be treated special -- just the same as normal gradient descent.

For the other parameters theta_1..m, you add (lambda/m * theta_j) to the partial derivative of the cost function w.r.t. theta_j.

So, the simplified update rule is:

theta_j := [ theta_j * (1 - (alpha * lambda/m)) ] - alpha * (1/m) * [ sum i=1 to m of (h(x^(i)) - y^(i)) * x_j^(i) ]

(1 - (alpha * lambda/m)) would be less than 1, so it will make theta_j slightly smaller for each iteration of gradient descent. This shrinks the parameter little by little

## Normal equation regularization

To minimize cost function J,

theta = (X_transpose * X + lambda (matrix where diagonal is 1's but (0,0) is 0))^-1 * X_transpose * y

When m <= n (example count <= feature count) then the matrix is non-invertible. However, if lambda > 0, the term will become invertible. So that is another way of doing this rather than pseudo-inverse (Octave: `pinv`).

# Regularized Logistic Regression

Same concept as for regularized linear regression. The update rule for all theta_j where j > 0:

theta_j := theta_j - alpha * [ (1/m) * (sum i=1 to m (h(x^(i))-y^(i))x_j^(i) + ((lambda/m) * theta_j) ]

The thing in the square brackets is the partial derivative of regularized J(theta) w.r.t. theta.

Cosmetically looks the same but remember that h(x) = 1 / (1 + e^(-theta_transpose*x))

## Advanced optimization methods using regularization

Advanced optimization functions take the cost function as an input, so we just need to include a regularization term in that function.