# Gradient Descent with Large Datasets

## Learning with large datasets

In the last 10-ish years, the amount of training data has helped ML. Low-bias learning algo + large amount of data = good ML results.

Unique, computational problems. 

E.g., 100 million data points with linear regression gradient descent means summing over 100 million data points per descent step. One good idea might be to randomly sample 1000 examples and train on that to see if we might get good results if we used more data (use learning curves, explained earlier in the course).

## Stochastic gradient descent

Let's use linear regression as the example, but this should work with all algorithms that use gradient descent to get to a global minimum of a cost function.

Using **batch gradient descent**, we need to look at all training examples at each step and calculate the partial derivative and make a decision about where to step to. (This is what we've been doing in this course).

For stochastic gradient descent, we'll redefine the cost function at a given point as being half the square error at that point. Then, our J_train will  be the average over all points of that cost function.

### Stochasti Gradient descent

1. Randomly shuffle dataset
1. Repeat (maybe up to 10 times if it's a small dataset): for each training example, update the parameters to fit this training example better.

Rather than making a pass through all training examples before taking a step, we take a step for each training example.

Batch gradient descent takes a relatively straight line toward the global minimum (if convex gradient). Stochastic gradient descent will take kind of a circuitous path toward the region close to the gradient descent. It won't converge, but it's good enough and much faster.

If it's a large dataset (e.g., 100 million examples), just one pass through the training data might be enough to train the whole model. In batch gradient descent, you need one pass per descent step.

## Mini-batch gradient descent

Batch gradient descent uses all m examples in each iteration. Stochastic gradient descent uses 1 example in each iteration.

Mini-batch gradient descent uses b examples in each iteration, where b is in [2, 100] or so. So you average over 2-100 examples to find the direction to step in for each descent step. Slightly faster way of working through the whole dataset.

Mini-batch has an advantage over stochastic gradient descent if you can parallelize the summation using a vectorized implementation.

## Stochastic gradient descent convergence

How do you make sure stochastic gradient descent is converging? Also, how do you pick step size alpha?

For each gradient step in the stochastic gradient descent learning process, every 1000 examples, plot the average of the cost (half the square error for a specific example) of the last 1000 examples. This should have a dropoff with a plateau after a certain point. If it plateaus, then it has converged probably.

If you average over a larger number of examples, then you get a data point less often (once every e.g., 5k examples), but it's a smoother line. Also you won't see oscillations -- bigger oscillations may mask the fact that it's not converging.

If you really want to converge to the global minimum, you can slowly decrease learning rate alpha. The rate at which you decrease the learning rate also needs to be fiddled with, so it's more work for you. This is usually not worth it, though.

# Advanced Topics

## Online learning

Allows us to model problems where we have a continuous stream of data coming in.

E.g. we're doing logistic regression based on incoming customer data.

For each example that comes in, learn from it to update theta, then throw away the data.

Online learning can adapt to changing user preferences.

## Map-reduce and data parallelism

We can take advantage of multiple machines to do ML. E.g., map-reduce, which is equally important as stochastic gradient descent.

### Map-reduce

If we have 4 machines, each machine will do batch gradient descent on 25% of the training data. When that's done (in parallel), add up the results to find the gradient and do take descent step to update theta. This means a theoretical 4x speedup (if no network latency).

Map-reduce is important whenever you need to do a sum over the whole training set. If that's the bottleneck of a training algorithm, then use map-reduce.

Not necessary to use multiple machines, can use multi-core machines too. If you have a parellelizable numerical linear algebra library and a vectorized implementation of your learning algorithm, you may not even need map-reduce on a multi-core machine.

In NNs, each map-reduce machine would do 1/n of the forward-prop and back-prop and you'd add it up to find the gradient.