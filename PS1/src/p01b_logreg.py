import numpy as np
import util


from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(b): Logistic regression with Newton's Method.

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    x_train, y_train = util.load_dataset(train_path, add_intercept=True)


    # *** START CODE HERE ***
    clf = LogisticRegression()
    clf.fit(x_train, y_train)
    x_eval, y_eval = util.load_dataset(eval_path, add_intercept=True)
    y_pred = clf.predict(x_eval)
    np.savetxt(pred_path, y_pred)
    # util.plot(x_eval, y_eval, clf.theta, save_path='output/p01b.png')
    if 'ds1' in train_path:
        util.plot(x_train, y_train, clf.theta, save_path='output/p01b_train.png')
    if 'ds2' in train_path:
        util.plot(x_train, y_train, clf.theta, save_path='output/p01b_ds2_train.png')

    # *** END CODE HERE ***


class LogisticRegression(LinearModel):
    """Logistic regression with Newton's Method as the solver.

    Example usage:
        > clf = LogisticRegression()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Run Newton's Method to minimize J(theta) for logistic regression.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).
        """
        # *** START CODE HERE ***
        def h(x, theta):
            return  1 / (1 + np.exp(-np.dot(x,theta)))

        def gradient(x,y,theta):
            m, _ = x.shape
            return 1 / m * np.dot(x.T,h(x, theta) - y)

        def hessian(x,theta):
            m, _ = x.shape

            h_theta_x = np.reshape(h(x,theta),(-1,1))

            return 1/m  * np.dot(x.T, h_theta_x * (1 - h_theta_x) * x)

        def newton_formula(x,y,theta):

            return theta - np.dot(np.linalg.inv(hessian(x,theta)), gradient(x,y,theta))

        _, n = x.shape
        if self.theta is None:
            self.theta = np.zeros(n)

        old_theta = self.theta
        new_theta = newton_formula(x, y, self.theta)
        while (np.linalg.norm(new_theta - old_theta, 1)) >= self.eps:
            old_theta = new_theta
            new_theta = newton_formula(x, y, old_theta)

        self.theta = new_theta



        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        return np.dot(x,self.theta) >= 0
        # *** END CODE HERE ***
