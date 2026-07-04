# Problem 1 Review: Logistic Regression and GDA

## Logistic Regression

The logistic regression hypothesis is:

```text
h_theta(x) = 1 / (1 + exp(-theta^T x))
```

It outputs a probability. For classification, we use the decision rule:

```text
predict 1 if theta^T x >= 0
predict 0 if theta^T x < 0
```

The decision boundary is:

```text
theta^T x = 0
```

In 2D, this boundary is a line. In higher dimensions, it is a hyperplane.

## Newton's Method

We used Newton's method to optimize theta for logistic regression.

The update rule is:

```text
theta := theta - H^{-1} grad
```

where:

```text
grad = gradient of J(theta)
H = Hessian of J(theta)
```

The gradient tells us the slope/direction of change. The Hessian tells us the curvature.

Important distinction:

```text
h(x)       -> probabilities, used during training
predict(x) -> hard labels, used after training
```

Using `predict(x)` inside the gradient would be wrong because it throws away probability information.

## GDA

In GDA, we estimate:

```text
phi     = fraction of examples with y = 1
mu_0    = mean feature vector for class 0
mu_1    = mean feature vector for class 1
Sigma   = shared covariance matrix
```

The formulas are:

```text
phi = (1 / m) sum_i 1{y_i = 1}
mu_0 = average of x_i where y_i = 0
mu_1 = average of x_i where y_i = 1
Sigma = (1 / m) sum_i (x_i - mu_{y_i})(x_i - mu_{y_i})^T
```

After estimating these, GDA also gives a linear decision boundary:

```text
theta = Sigma^{-1}(mu_1 - mu_0)
```

```text
theta_0 = 0.5 * mu_0^T Sigma^{-1} mu_0
          - 0.5 * mu_1^T Sigma^{-1} mu_1
          + log(phi / (1 - phi))
```

Then prediction uses:

```text
theta^T x + theta_0 >= 0
```

In code, we store the intercept and weights together:

```python
self.theta = np.append(theta_0, theta)
```

Then prediction can use:

```python
util.add_intercept(x) @ self.theta >= 0
```

## NumPy Concepts

Useful things learned:

```python
np.mean(x[y == 0], axis=0)
```

means: take rows where `y == 0`, then average each feature column.

```python
y[:, None]
```

turns `y` from shape `(m,)` into `(m, 1)`.

```python
np.where(y[:, None] == 1, mu1, mu0)
```

creates a matrix where each row is either `mu1` or `mu0`, depending on that example's label.

```python
@
```

means matrix multiplication.

```python
*
```

means elementwise multiplication.

Broadcasting is NumPy automatically stretching smaller arrays so operations work across compatible shapes.

## Train, Eval, and Prediction Files

The workflow is:

```text
train data -> learn theta
eval data -> make predictions
pred_path -> save predicted labels
plot -> visualize decision boundary
```

`eval` is like a validation/test set. It is not used to train theta.

The prediction files contain model predictions, not the original labels.

## Dataset Comparison

For Dataset 1 and Dataset 2, we plotted:

```text
x1 on horizontal axis
x2 on vertical axis
green circles for y = 0
blue x's for y = 1
red line for the decision boundary
```

GDA can perform worse than logistic regression when the data does not match GDA's assumptions.

GDA assumes:

```text
x | y = 0 is Gaussian
x | y = 1 is Gaussian
both classes share the same covariance Sigma
```

Logistic regression makes fewer assumptions about the distribution of `x`, so it can be more robust when GDA's Gaussian assumption is not realistic.
