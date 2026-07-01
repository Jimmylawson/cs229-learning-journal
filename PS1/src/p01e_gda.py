import numpy as np
import util

from linear_model import LinearModel


def main(train_path, eval_path, pred_path):
    """Problem 1(e): Gaussian discriminant analysis (GDA)

    Args:
        train_path: Path to CSV file containing dataset for training.
        eval_path: Path to CSV file containing dataset for evaluation.
        pred_path: Path to save predictions.
    """
    # Load dataset
    x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    clf = GDA()
    clf.fit(x_train, y_train)
    x_eval,y_eval = util.load_dataset(eval_path, add_intercept=False)
    y_pred = clf.predict(x_eval)
    np.savetxt(pred_path, y_pred)
    # util.plot(x_eval, y_eval, clf.theta, save_path='output/p01e.png')
    if 'ds1' in train_path:
        util.plot(x_train,y_train,clf.theta, save_path='output/p01e_train.png')
    if 'ds2' in train_path:
        util.plot(x_train, y_train, clf.theta, save_path='output/p01e_ds2_train.png')
    # *** END CODE HERE ***


class GDA(LinearModel):
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDA()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """

    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y.

        Args:
            x: Training example inputs. Shape (m, n).
            y: Training example labels. Shape (m,).

        Returns:
            theta: GDA model parameters.
        """
        # *** START CODE HERE ***
        m, n = x.shape
        def class_prior():
            return 1 / m * np.sum(y == 1)
        def mean_vector0():
            return np.mean(x[y == 0],axis = 0)

        def mean_vector1():
            return np.mean(x[y== 1], axis = 0 )

        def covariance_matrix():
            mu0 = mean_vector0()
            mu1 = mean_vector1()
            mu =  np.where(y[:, None] == 1, mu1, mu0) #has shape (m,n)
            x_centered =  x - mu
            sigma  = x_centered.T @ x_centered/ m
            return sigma


        sigma = covariance_matrix()
        sigma_inv  = np.linalg.inv(sigma)
        mu0 = mean_vector0()
        mu1 = mean_vector1()
        current_theta = sigma_inv @ (mu1- mu0)
        phil = class_prior()
        theta_0  = 0.5 * mu0.T @ sigma_inv @ mu0 - 0.5 * mu1.T @sigma_inv @ mu1 + np.log( phil /(1 - phil))

        self.theta = np.append(theta_0, current_theta)



        # *** END CODE HERE ***

    def predict(self,x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (m, n).

        Returns:
            Outputs of shape (m,).
        """
        # *** START CODE HERE ***
        return util.add_intercept(x) @ self.theta >= 0
        # *** END CODE HERE
