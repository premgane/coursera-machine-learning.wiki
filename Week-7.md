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

So similarity is always in the interval [0,1].

Let's talk about sigma^2. This is a parameter to the Gaussian kernel. If you decrease it, the similarity falls away quickly as x moves away from the landmark. If you increase it, the similarity decreases slowly as x moves further away.

### In practice

Let's use 3 landmarks in our linear classifier:

Predict 1 when: theta_0 + theta_1 * f_1 + theta_2 * f_2 + theta_3 * f_3 >= 0.

Weights: theta_0 = 0.5, theta_1 = 1, theta_2 = 1, theta_3 = 0.

This is the interpretation:

In general, predict 0 because theta_0 < 0. Whenever an input x is close to l^(1) or l^(2), predict 1. This is because f_1 and f_2 have weights of 1, so the hypothesis would output a positive integer. When a point is close to l^(3), we don't care (the f_3 weight is 0).

The decision boundary is determined by the shape of the Gaussian similarity function. It's like drawing circles around the landmark points based on their weights and the sigma^2 parameter. These circles can merge if you have many landmark points and they're close enough together.

2 questions:

1. How do we choose landmarks?
1. What other kernel functions are there, how do we choose them, and how do we determine parameters to them?

## Kernels II

Given a dataset with + and - training examples, the landmarks will be the locations of the training examples. We'll have m landmarks if we have m training examples.

Given a new example x^(i), we'll end up with a feature vector f = [f_0, f_1, ..., f_1] where f_i is k(x, l^(i)). The f_0 will just be 1.

### SVM with Kernels

Given x, compute f using the kernel function. f is an m+1 dimensional vector. Predict y=1 if theta_transpose * f >= 0. So we're just replacing x with f, and instead of the dimensionality of input vector x, we'll just have an m+1 dimensional space.

Implementational detail: computational trick where the final term of the SVM training minimizer-of-theta will use theta_transpose * m * theta, rather than theta^2.

### SVM parameters

One thing we need to choose is C, which is 1/lambda. Large C = lower bias, high variance, overfitting prone. Small C = higher bias, low variance, underfitting prone.

Another thing we need to choose is sigma^2. Large sigma^2 = features f_i vary smoothly, higher bias, low variance, underfitting prone. Small sigma^2 = f_i drop off quickly, lower bias, high variance, overfitting prone.

E.g., if we're overfitting, decrease C and/or increase sigma^2.

# SVMs in Practice

Use SVM library functions to solve for parameters theta. E.g., liblinear, libsvm.

We still need to specify parameters:

1. Choice of parameter C
1. Choice of kernel (sim function).
  1. Or, linear kernel aka no kernel: predict y=1 if theta_transpose*x >= 0; linear decision boundary, used when large n and small m.
1. If we use Gaussian kernel, need to choose sigma^2.

Most libraries will ask us to implement a kernel function.

Note: perform feature scaling before using the Gaussian kernel. This is because if we don't do this, some dimensions of x (and l) will dominate the distance between x vector and l vector.

### Other choices of kernel

Not all similarity functions are good/valid kernels. Need to satisfy Mercer's Theorem to make sure SVM lib optimizations work, and don't diverge. These are good options:

1. Polynomial kernel
1. Esoteric kernels: string kernel (for text inputs), chi-square kernel, histogram intersection kernel

When choosing kernels and choosing parameters for it, make the choice based on what works best on cross-validation data.

### Multi-class classification

Most SVM libs have multi-class functionality. If not, we can use one-vs-all method where we train K separate SVMs and pick class i with largest hypothesis output.

### When to use logistic regression vs. SVMs

n = features count

m = training examples count

Use logistic regression or linear kernel SVM when n > m.

If n is small and m is intermediate, use SVM with Gaussian kernel. (n = 1 to 1k, m = 10 to 10k). Powerful when we use kernel to learn complicated non-linear functions.

If n is small and m is large, create/add more features, then use logistic regression or linear kernel SVM (n = 1 to 1k, m = 50k+).

NN is good for all these problems, but they are slower to train. Also, we might get stuck in local maximum. On the other hand, SVM optimization is a convex optimization problem, so no need to worry about global vs local maximum.