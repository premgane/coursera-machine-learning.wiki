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

where C is equivalent to 1/lambda: a bigger C is a smaller effect of the regularization term. This is just by convention. Basically, a bigger C means more likely to overfit.

SVM's hypothesis doesn't give a real number, just a prediction of value 0 or 1.

## Large Margin Intuition

An SVM is a Large Margin Classifier.

If y = 1, we want theta_transpose * x >= 1, not just >= 0. 

Vice versa with y = 0 and theta_transpose * x <= 1. 

Don't just motivate the training algorithm to pick a good enough value, but actually a value that makes a more robust hypothesis. This ensures that the hypothesis (decision boundary) has a large distance (margin) between the decision boundary and the closest training examples on either side.

But slightly more nuanced: how to deal with a single outlier. What do you value more: fitting to the outlier, or having a large margin? When C is very large (smaller effect of regularization), we'd be more sensitive to the outlier and more likely to overfit. When C is smaller, we value large margin more than fitting to outliers.

## Math Behind Large Margin Classification

Background Info 1: An inner product of vector u and vector v is u_transpose * v. Geometrically, this is length of projection of v onto u, muliplied by the length of u. p can be negative -- this happens when you'd have to flip v to project it onto u.

Background Info 2: The decision boundary is perpendicular to the parameter vector theta.

The optimization function of an SVM is minimizing the square length of the parameter vector theta.

min_theta of (1/2) * sum from j=1 to n of theta_j^2

This is equal to (1/2) * `length(theta)`^2.

And, the two constraints on the optimization function are such that the projection p of example vectors onto the theta vector times `length(theta)` are as long as possible. To summarize: minimize theta vector length, maximize the projections' lengths times `length(theta)`.

If the margins were small, the length of x vectors projected onto theta would be very short (proven geometrically using Background Info 2). This means that `length(theta)` would have to be large to compensate and get the result of maximizing `length(theta) * length(p)`. Because of the constraints, this decision boundary is less likely to be chosen.

The length of the margin is the length of the projection `p` of examples x onto theta vector.

# Kernels

Adapt SVM to come up with non-linear decision boundaries.

## Kernels I

One way to do non-linear decision boundaries is to use polynomial features. But this becomes computationally expensive because if you have a lot of regular ol' features, turning them into polynomial features by multiplying them with each other will give you way too many features. How do you pick the features that would be most effective?

We'd use kernels.

l^(1), l^(2), and l^(3) are randomly chosen points (x1, x2). These are landmark points.

Given x, f_1 (feature 1) is the similarity(x, l^(1)). Same with f_2 and f_3 ==> both are similarity between x and our chosen landmark points. We'll use this similarity:

exp(- ||x - l^(1)||^2 / 2sigma^2)

The ||n|| notation is Euclidean distance.

This similarity function is called a kernel function. This specific one is the Gaussian kernel. Another notation for kernel is k(x, l^(i)).

Let's say x is close to the landmark. The numerator would be close to 0. exp(- 0) =~ 1.

If x is far from the landmark, k(x, l^(n)) would be =~ 0.

Let's talk about sigma^2. This is a parameter to the Gaussian kernel. If you decrease it, the similarity falls away quickly as x moves away from the landmark. If you increase it, the similarity decreases slowly as x moves further away.

# SVMs in Practice