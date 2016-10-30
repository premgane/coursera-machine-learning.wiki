# Evaluating a Learning Algorithm

## Deciding what to try next

If you are developing ML system, you need to be able to pick an approach.

If you use regularized linear regression but you're getting huge errors on the test set, what should you try next?

- Get more training data
- Smaller set of features
- Try getting additional features that could be more predictive
- Add polynomial features
- Decrease or increase lambda

Unfortunately, people randomly choose an approach.

You should be using ML diagnostics to pick an approach. You should also be able to evaluate a hypothesis that your algorithm has learned.

## Evaluating a Hypothesis

To figure out whether you're overfitting or something: split the training set into a dev-test set.

Split your training set into 30% dev-test set, then compute the dev-test set error. Basically compute cost function J using just these dev-test examples. We call that J_test. This dev-test set error is supposed to estimate how well your model will do on unseen examples. This is a bad idea, though.

## Model Selection and Train/Validation/Test Sets

Let's say you're trying to figure out which degree polynomial function you want to use for your linear regression. You can train 10 models, each with different degree polynomial. The degree of the polynomial, we'll say, is called variable d. Then, split your data into 3 parts:

- Training set (60%)
- Cross-validation set (20%)
- Test set (20%)

When picking which model to use, look at the error rate of each model on the cross-validation set. Then, pick the model with the lowest error rate. Then, you can report the error rate on the test set. We can think of this as fitting the parameter d (the degree of polynomial).

However, expect the error rate on the cross-validation set to be lower than the error on the test set. This is because we're fitting d to the cross-validation set.

## Diagnosing Bias vs. Variance

- High bias: underfitting
- High variance: overfitting

J_train will keep decreasing as you increase the degree of the polynomial of your model.

J_crossvalidation will decrease for a while, then increase as you increase d. So there's an optimal spot.

So, when you're underfitting (high bias), your d is too low, so your J_train and J_cv are both high.
When you're overfitting (high variance), your d is too high, so your J_cv will be high but your J_train will be low.