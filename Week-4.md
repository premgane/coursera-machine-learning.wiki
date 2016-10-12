# Non-linear Hypotheses

Linear regression or logistic regression can learn weird boundary conditions by adding higher order polynomial terms. This might be fine for just 2 features (x_1 and x_2). But it's too many if you have hundreds or thousands of features. If you have cubic features, the feature space grows with O(n^3). In a lot of applications, we'll have hundreds or thousands of features.

