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

### Parameter estimation



# Building an Anomaly Detection System

# Multivariate Gaussian Distribution

# Predicting Movie Ratings

# Collaborative Filtering

# Low Rank Matrix Factorization