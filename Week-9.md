# Density Estimation

## Anomaly Detection Problem Motivation

Given a data set, is a new point x_test anomalous?

We have to build a model p(x) that gives a probability of expected data points. If p(x_test) < epsilon, we have to flag it as an anomaly.

Examples:

- check whether a manufactured flight engine is anomalous
- check whether an ecommerce customer is a fraud user
- check whether a machine in a data center is malfunctioning

## Gaussian Distribution

Also known as Normal Distribution.

x ~ `N`(mu, sigma^2) where `N` is a script N.

This means "x is distributed as a Gaussian distribution with parameters mean=mu and variance=sigma^2.

Written as p(x; mu, sigma^2)

Sometimes it's easier to think in terms of variance sigma^2, and other times it's easier to think of the standard deviation, sigma.

When sigma decreases, the width decreases. Because area under curve for all probability distributions is 1, the middle becomes higher.

### Parameter estimation for Gaussian Distribution

mu will be the mean of all the training data points.

Variance (sigma^2) is the average of the square distances from mu.

These are the maximum likelihood estimates of mu and sigma^2.

## Anomaly Detection Algorithm

We're trying to model p(x) to see which points are high probability and which are low probability.

For each feature in all the examples, assume it comes from its own Gaussian, and get its p(x_i). Independence assumption of all the features. Then, multiply them all together.

1. Choose features x_i that might be indicative of anomalous examples.
1. Fit parameters mu_1,...,mu_n and sigma_1^2,...,sigma_n^2 where you have n features. Each one is a real number.
1. Given a new example, compute p(x_test) by multiplying the p-values of all its component features. See how likely it is that it belongs to the training set.

# Building an Anomaly Detection System

## Developing and Evaluating an Anomaly Detection System

Start with a training set full of non-anomalous examples. Then split it into cv (dev) set and test set, where each has a few anomalous examples.

Training: 6k non-anomalous

CV: 4k non-anomalous, 10 anomalous

Test: 4k non-anomalous, 10 anomalous

Find precision/recall scores, as well as F-score. Accuracy is a bad idea because it's a very skewed dataset.

Similar to supervised training.

## Anomaly Detection vs. Supervised Learning



# Multivariate Gaussian Distribution

# Predicting Movie Ratings

# Collaborative Filtering

# Low Rank Matrix Factorization