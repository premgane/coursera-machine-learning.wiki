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

Why not use supervised learning? Here are some guidelines of when to use anomaly detection.

Anomaly detection is good when you have very few positive examples, and a large number of negative examples. For supervised learning, they're more balanced.

Use anomaly detection if there's many different "types" of anomalies. Then, it's better to model the negative examples. However, if you have enough positive examples for the algo to get a sense of what positive examples are like, then use supervised learning.

### Applications

#### Anomaly detection

- Fraud detections (unless you've seen a lot of fraud in your training data)
- Manufacturing, finding bad output
- Monitoring data center

#### Supervised learning

- Weather prediction
- Spam detection
- Cancer detection

## Choosing what features to use

Anomaly detection is highly affected by feature selection.

### Plot on histogram

Plot a feature of the data and see if it looks Gaussian (normal curve). If its tail is to the right, do log(x + C) or x^(1/C) and play around with C until it looks more Gaussian. Do this for all the features.

### Error analysis for anomaly detection

Most common problem: p(x) is comparable for both normal and anomalous examples. You want p(x) to be small for anomalous examples.

Solution: think about the data and find other features so that the anomalous examples have a weird, anomalous value in those features.

In general, choose features that might take unusually large or small values in the event of an anomaly. This requires domain knowledge. Maybe come up with features that are functions of other features already in the data: x_new = (x_1)^2 / x_2.

# Multivariate Gaussian Distribution

If 2 features are correlated, and we use a separate Gaussian for each feature, we might miss some anomalies. E.g., a relatively high mem use (within reason) with a relatively low CPU use (within reason) won't be flagged as an anomaly. However, it should be an anomaly -- typically, CPU use should be high if mem use is high.

Use multivariate Gaussian distribution: p(x; mu, Sigma), where Sigma is the nxn covariance matrix, where n is the number of dimensions in the Gaussian.

Pro-tip: covariance matrix models the correlation between the dimensions of the data. Varying mu shifts the center of the distribution.

## Anomaly detection using the multivariate Gaussian distribution

There are formulas for maximum likelihood estimation of the multivariate mu and Sigma. We just need to plug in the dataset into those formulas to learn the mu and Sigma parameters.

Single-variable Gaussian is just a special case of the multi-variate Gaussian that is axis-aligned. This means Sigma is a diagonal matrix in the single-variable Gaussian, and there is no correlation between the features involved.

### When to use original model vs. multivariate Gaussian

#### Original model

- Used more often
- If you can spend time to manually create features to find unusual combinations of values
- Computational cheaper. Scales better for large values of n (number of features).
- OK if m (training set size) is small

#### Multivariate Gaussian

- Automatically captures correlations
- Computationally expensive (need to take inverse of Sigma in its formula)
- Sigma should be invertible. These will pose problems to that:
 - Must have m > n, preferable if m >= 10n in practice
 - Must have no redundant features (e.g., x_1 = x_2, or x_3 = x_4 + x_5)

# Predicting Movie Ratings

# Collaborative Filtering

# Low Rank Matrix Factorization