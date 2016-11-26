# Clustering

## Unuspervised Learning: Introduction

Learn from unlabeled data, not labeled data.

Find some structure in the data. E.g., find some clusters.

Applications: market segmentation, social network analysis, organize computing clusters, astronomical data analysis.

## K-Means algorithm

Most popular clustering algorithm.

1. Randomly initialize 2 points called cluster centroids
1. Cluster assignment step: assign each data point to the closest cluster centroid
1. Move centroid step: move the centroid points to the mean of all the points in its cluster
1. Repeat steps 2-3 until the centroids don't move anymore.

Cluster assignment step: for i=1:m c^(i) := min_k ||x^(i) - mu_k||^2 <-- minimize, for each example, pick a k (cluster number) such that we minimize the square distance to the cluster's centroid. Set this assignment equal to c^(i). Don't update the cluster centroid.

Move centroid step: mu_k := mean of points assigned to cluster k. Find all the points where c^(i) is the same cluster number, then average those points' vectors.

If a cluster has no points, either eliminate it or re-initialize its centroid to a random point.

K-means can also work for non-separate clusters. You'll end up with 3 clusters even though if you plot them, you might not visually see any.

## Optimization objective

We have a cost function K-means that optimizes.

J(c^(1),...,c^(m), mu_1,...,mu_K) = 1/m * sum from i=1 to m ||x^(i) - mu_(c^(i)) ||^2

This is called the distortion function.

The cluster assignment step minimizes J(...) w.r.t. c^(i) while holding mu_(c^(i)) constant.

The move centroid step minimizes J(...) w.r.t. mu_(c^(i)) while holding c^(i) constant.

The cost function should always be decreasing for every iteration.

## Random initialization

Should have K < m.

Randomly pick K training examples to be the initial cluster centroids.

K-means can end up at local optima of distortion function J(...) sometimes. To get around this, run K-means multiple times and initialize randomly. At the end of each K-means session, store the J(...) it converged to. Pick the clustering result that gave the lowest value for distortion function J(...). You'll at least get the best local optimum if not the global optimum.

## Choosing the number of clusters

No good way to pick K automatically. Do it manually because it's genuinely ambiguous.

One way is the Elbow Method:

1. Run K-means a number of times, with higher and higher value for K.
1. Compute cost function at the end of each clustering.

Pick the K where there stops being a sharp dropoff in value for J(...).

This doesn't always work because J(...) might drop off smoothly the entire time, not with a sharp dropoff at the beginning.

If you see a higher error for a larger number of clusters (5 clusters has a higher error than 3), then you got stuck at a local optimum for 5. Rerun it with a different random initialization.

Another way to determine the number of clusters is you can see if the clustering is acceptable for whatever you're using the clusters for.

# Motivation for Dimensionality Reduction

## Motivation I: Data compression

Reduce redundancy of features by reducing 2 highly correlated features down to 1 feature.

Basically, find one line that best represents a set of data points on 2 dimensions, project all the points onto that line, and only store the position of each point on that line. Now we only have to keep track of 1 number, rather than 2, which is computationally faster/easier.

Same story when projecting 3D points down to 2D -- only need to keep track of 2 numbers to specify point on a plane, rather than 3 numbers for 3D space.

## Motivation II: Visualization

If each example has 50 features, we can do dimensionality reduction to project it down to 2 features, so we can plot it on a 2D plot. These 2 features won't have one-to-one correspondence to real life values, just correlations.

# Principal Component Analysis

## PCA Problem formulation

Most commonly-used algorithm for dimensionality reduction.

PCA minimizes projection error -- find a vector onto which we can project all points in a way that minimizes the distance of all the points to the chosen vector.

Do feature scaling (reasonable range of points) and mean normalization (mean of points = 0) before doing PCA.

In a 3D -> 2D example, find 2 vectors onto which to project the vector.

Difference from linear regression: mean square error vs. projection error. Mean square error is error in some dimension y, which is what you're trying to predict; so, the error is distance to the line in that specific dimension. Projection error means there's no special dimension that we're trying to predict, so the error is the distance to the line in all dimensions.

By convention, the lower-dimensional surface we choose to project onto is a vector of length = 1.

## PCA analysis algorithm

Do mean normalization and feature scaling.

To reduce data from n-dim to k-dimensions:

1. Compute covariance matrix, called Sigma. (nxn matrix where n is the number of vectors)
1. Compute eigenvectors of matrix Sigma. In Octave, it's `[U,S,V] = svd(Sigma);` which stands for Singular Value Decomposition.

The result `U` is an nxn matrix, and take the first k columns to get the projection of the data down to k dimensions. Then, to get the point z^(i) in the k-dimensional subspace, multiple U_reduced_transpose [kxn, after the transpose] * x^(i) [nx1 vector].

# Applying PCA

## Reconstruction from compressed representation

You can blow up compressed points from k dimensions back up to the original n dimensions.

Take the U_reduce (the first k columns of the result of Singular Value Decomposition) and multiply it by the k-dimensional z^(i) vector:

x^(i)_approx = U_reduce * z^(i)

## Choosing the number of principal components (k dimensions)

PCA tries to minimize both avg square projection error (distance to k-dimensional projection subspace), and total variation in the data (distance to origin of all data points).

Typically, choose k to be the smallest value so that Square_projection_error / Variation_in_data <= 0.01. This means 99% of variance is retained. Usually many features are highly correlated, so you might get rid of a lot of dimensions by retaining 95% - 99% of variance.

When you do Singular Value Decomposition, you get `[U,S,V]` as the result. You can use S to compute at which dimension that 99% of variance is retained.

S is a diagonal matrix, so it only has non-zero values in the diagonal. Do this:

For given k:

1 - ((sum of i=1:k of S_ii) / (sum of i=1:n of S_ii)) <= 0.01

Now you can try k = {1,2,...,n-1} to see the smallest k at which 99% of variance is retained.

## Advice for applying PCA

Supervised learning speedup: get new training set by running PCA on training set. The resulting lower-dimensional training set can be used to train a model. Then, run the same mapping on the test example before trying to predict its label or y-value whatever.

### Bad uses of PCA

Don't use PCA to prevent overfitting. Use regularization instead. Reasoning: regularization knows what the y-values are, so it's less likely to throw away important information.

Another thing: first do whatever it was you were going to do without PCA. If it fails, then try PCA. Don't make it part of the pipeline if you don't have to.