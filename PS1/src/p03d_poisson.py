import numpy as np
import util

from linear_model import LinearModel


def main(lr, train_path, eval_path, pred_path):
    """Problem 3(d): Poisson regression with gradient ascent.

    Args:
        lr: Learning rate for gradient ascent.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)
    # The line below is the original one from Stanford. It does not include the intercept, but this should be added.
    # x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    # Fit a Poisson Regression model
    # Run on the validation set, and use np.savetxt to save outputs to pred_path
    # *** END CODE HERE ***


class PoissonRegression(LinearModel):
    """Poisson Regression.

    Example usage:
        > clf = PoissonRegression(step_size=lr)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Run gradient ascent to maximize likelihood for Poisson regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***
        clf = PoissonRegression()
        clf.fit(x_train, y_train)
        x_eval, y_val = util.load_dataset(eval_path, add_intercept=True)
        clf.predict(x_eval)
        
        # i will need the gradient, i will need P(Y =y)
        def h(theta):
            return np.exp(x @ theta)

        # def P(theta):
        #     numerator = np.exp(-h(theta)) * (h * np.exp(y))
        #     denominator = np.factorial(y)
        #     return numerator / denominator


        def gradient(theta):
            m, _= x.shape
            return (1 / m) * x.T @ (y - h(theta))

        def gradient_ascent(theta, alpha):
            _, n = x.shape
            if self.theta is None:
                self.theta = np.zeros(n)

            for i in range(self.max_iter):
                self.theta = theta + self.step_size * gradient(theta)
            self.theta = theta









        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Floating-point prediction for each input, shape (m,).
        """
        # *** START CODE HERE ***
        return np.exp(x @ self.theta)
        # *** END CODE HERE **x
