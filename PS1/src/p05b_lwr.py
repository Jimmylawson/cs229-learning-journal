import matplotlib.pyplot as plt
import numpy as np
import util


from linear_model import LinearModel


def main(tau, train_path, eval_path):
    """Problem 5(b): Locally weighted regression (LWR)

    Args:
        tau: Bandwidth parameter for LWR.
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
    """
    # Load training set
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)

    # *** START CODE HERE ***
    clf = LocallyWeightedLinearRegression(tau)
    #load evaluating set
    x_eval, y_eval = util.load_dataset(eval_path, add_intercept=True)
    # Fit a LWR model
    clf.fit(x_train,y_train)
    # Get MSE value on the validation set
    y_pred = clf.predict(x_eval)
    mse = np.mean((y_pred - y_eval) ** 2 )
    print(f"MSE: {mse:.6f}")
    # Plot validation predictions on top of training set
    plt.figure()
    plt.scatter(x_train[:, -1], y_train, c='b', label='training data')
    plt.scatter(x_eval[:, -1], y_pred, c='r', label='validation prediction')
    plt.legend()

    # No need to save predictions
    # Plot data
    plt.xlabel('x')
    plt.ylabel('y')
    plt.show()
    # *** END CODE HERE ***


class LocallyWeightedLinearRegression(LinearModel):
    """Locally Weighted Regression (LWR).

    Example usage:
        > clf = LocallyWeightedLinearRegression(tau)
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def __init__(self, tau):
        super(LocallyWeightedLinearRegression, self).__init__()
        self.tau = tau
        self.x = None
        self.y = None

    def fit(self, x, y):
        """Fit LWR by saving the training set.

        """
        # *** START CODE HERE ***

        self.x = x
        self.y = y

        # *** END CODE HERE ***

    def predict(self, x):
        """Make predictions given inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        X = self.x # (m_train, n)
        y = self.y #(m_train)
        m = x.shape[0]
        preds = np.zeros(m)

        for i in range(m):
            x_i = x[i]

            diff  = x_i - X
            sq_norms = np.sum(diff ** 2, axis = 1)
            w = np.exp(-sq_norms / (2 * self.tau ** 2))
            W = np.diag(w)

            #Normal equation
            A = X.T @ W @X
            B = X.T @ W @ y
            theta = np.linalg.solve(A,B)

            preds[i] = x_i @ theta

        return preds

        # *** END CODE HERE ***


