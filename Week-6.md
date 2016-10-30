# Deciding what to try next

If you are developing ML system, you need to be able to pick an approach.

If you use regularized linear regression but you're getting huge errors on the test set, what should you try next?

- Get more training data
- Smaller set of features
- Try getting additional features that could be more predictive
- Add polynomial features
- Decrease or increase lambda

Unfortunately, people randomly choose an approach.

You should be using ML diagnostics to pick an approach. You should also be able to evaluate a hypothesis that your algorithm has learned.

# Evaluating a Hypothesis