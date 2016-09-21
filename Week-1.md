# Introduction

Lots of implications for machine learning.

## Supervised Learning

We give the algorithm the "right answers" along with the dataset. The task of the algorithm is to produce more of these right answers.

### Regression problem

Trying to predict a continuous value output based on input. E.g., predict price of house based on square footage.

### Classification problem

Trying to predict a discrete value (2 or more possible values) output based on input. E.g., predict type of cancer based on tumor size.

You can either draw the output values as 0, 1, etc. on the y-axis. Or, you could squish it down to the x-axis and draw X vs O for malignant vs. benign tumor. This allows us to draw, on paper, 3-dimensional spaces in just 2 dimensions (i.e., 2 input variables like tumor size and age of patient).

How do you deal with or store infinite number of features? **Support vector machines** use a neat mathematical trick to represent an infinitely long list of features.

## Unsupervised Learning

Make predictions without knowing the "right answer" to train the algorithm. Given a set of unlabeled data, can you find some sort of structure in it? E.g., clustering algorithms.

Another example is the Cocktail Party Problem. Given audio from 2 microphones, isolate what each individual in a recording is saying. Cool thing about this problem is the learning algorithm can be written in one line of [Octave.](https://www.gnu.org/software/octave/)

# Model and Cost Function

## Model representation

m = number of training examples
x = input variable / features
y = output variable / target variable

x^(i) = i-th training example

Training set gets fed into learning algo. Learning algo outputs a hypothesis, h. h is a function that maps from x's to y's.

Linear variable with one variable, aka univariate:

h_theta(x) = theta_0 + theta_1 * x = h(x)

# Parameter Learning

# Linear Algebra Review