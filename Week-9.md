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

## Recommender systems: problem formulation

Common use of ML in the industry, but not much interest in academia.

Selecting features is a big problem in ML. In recommender systems, you can learn the features automatically.

n_u = number of users

n_m = number of movies

r(i,j) = 1 if user j has rated movie i

y^(i,j) = 0-5 star rating given by user j to movie i (defined only if r(i,j) = 1)

Come up with learning algorithm that can fill in missing values of a table of star-ratings where the rows are movies and columns are users.

## Content-based recommendations

Predict how each user would rate a movie they haven't seen yet.

One way to do it: have a feature vector for each movie. 

E.g., "romantic comedy-ness of movie", "action movie-ness of movie" would be the 2 features of each movie, with value in interval [0,1]. 

Let's say n is the number of features.

For each user j, learn a parameter theta^(j) with 3 dimensions. Predict user j as rating movie i with (theta^(j))_transpose * x^(i). Basically, each user has their own linear regression function associated with them, with unique weights.

Let's say m^(j) = number of movies rated by user j.

We need to learn theta^(j). We need to use this optimization objective per user:

min of theta^(j) of 1/2 sum over i : r(i,j)=1 of [the result of the hypothesis minus the actual result]^2 + (lambda/2) * sum over k=1 to n of theta_k^(j) ^ 2

Then, sum the value of this over all the users. So both terms in the optimization objective above have double-summation.

Then, we can derive the gradient descent update rule, and we have a regularization term when k != 0.

This approach is difficult because we have to know a priori the feature vectors for the movies' contents. So it's often not feasible.

# Collaborative Filtering

Figure out what the content-based feature vector of each movie should be, given users' preferences in general and their star ratings for this movie in particular.

Given theta^(1),...,theta^(n_u) to learn x^(i).

Minimize the squared error of the difference between the movie's real star rating for the movie vs. the rating our hypothesis function described by x^(i) would give, if fed the user's preferences. Minimize the sum of this over all the movies.

We might not know x^(1),...,x^(n_m) at the beginning. So we can bootstrap it by guessing all the theta vectors, then estimate all the x vectors, then use that to estimate all the theta vectors, ...

## Collaborative Filtering Algorithm

There's a more efficient algorithm where we don't need to go back and forth between optimizing the x vectors and the theta vectors.

We can put both optimization objectives into one formula. Sum over all (i,j) where r(i,j) = 1.

We're going to get rid of the bias terms x_0 and theta_0. If the algorithm wants, it can learn a feature that's always = 1. So we'll just regularize all the parameters, so no longer need a special case where it's the 0th feature.

Here's the full collaborative filtering algorithm:

1. For symmetry-breaking (like in NNs), initialize all the x vectors and all the theta vectors to small random values.
1. Minimize J(x^(1),...,x^(n_m),theta^(1),...,theta^(n_u)) using gradient descent (or an advanced optimization algorithm).
3. For a user with parameters theta_j and a movie with (learned) features x^(i), predict a star rating of (theta_j)_transpose * x^(i).

# Low Rank Matrix Factorization

This is a vectorization of the collaborative filtering algorithm.

First, take all the users and all their ratings (including undefined values wherever r(i,j) = 0). Call it matrix Y, where rows are movies and columns are users. So, n_m rows and n_u columns.

X = a matrix of all the movies' feature vectors. Each row is a movie.

Theta = all the users' parameters about their preferences. Each row is a user.

Y = X * Theta_transpose

Getting X and Theta given Y is called Low-Rank Matrix Factorization.

We can learn related movies given Y, by the way. For each movie i, we have learned a feature vector x^(i). If we can find another movie j, where distance between their feature vectors is small, then their content is similar.

## Implementation detail: Mean normalization

Let's say we add a new user to the matrix Y (so a new column). How do we initialize their theta vector? If it's all 0, then we're predicting they'll rate all movies as 0.

### Mean normalization

Get the average rating for a movie, then subtract the mean from the rating each movie got from each user. So, you're ending up with just how much each user's rating of each movie is different from the mean (sometimes positive, sometimes negative). Leave the undefined value alone if r(i,j) = 0. Then, run collaborative filtering.

The vector of all the movies' means is mu.

For user j on movie i, to get the actual star rating, predict (theta^(j)_transpose * x^(i) + mu_i

Then, whenever we have a new user, we can initialize their theta vector to all zeros. This way, when we predict, we'll add mu back in, and we'll end up with predicting this user will rate all the movies what their average rating already is.

Same idea with adding a movie that has no ratings yet.

The reason why we don't do the usual method of feature scaling (dividing by the range) is because the star ratings are all on a similar scale anyway.