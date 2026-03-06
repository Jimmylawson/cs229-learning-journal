from cProfile import label

import matplotlib.pyplot as plt
import numpy as np
import util
import os
from p05b_lwr import LocallyWeightedLinearRegression


def main(tau_values, train_path, valid_path, test_path, pred_path):
    """Problem 5(b): Tune the bandwidth paramater tau for LWR.

    Args:
        tau_values: List of tau values to try.
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        pred_path: Path to save predictions.
    """
    # Load training set
    x_train, y_train  = util.load_dataset(train_path, add_intercept=True)
    x_valid, y_valid  = util.load_dataset(valid_path,add_intercept=True)
    x_test, y_test = util.load_dataset(test_path, add_intercept=True)

    # *** START CODE HERE ***
    # Search tau_values for the best tau (lowest MSE on the validation set)
    mse = []

    for tau in tau_values:
        clf = LocallyWeightedLinearRegression(tau)
        clf.fit(x_train, y_train)
        y_pred = clf.predict(x_valid)
        mse.append(np.mean((y_valid - y_pred) ** 2))

    # Fit a LWR model with the best tau value
    print(f"Mean Square Errors: {mse}")
    best_tau_idx  = np.argmin(mse)
    best_tau = tau_values[best_tau_idx]
    # Run on the test set to get the MSE value
    test_clf = LocallyWeightedLinearRegression(tau_values[best_tau_idx])
    print(tau_values)
    print(f"The best index: {best_tau_idx } and best tau value is {best_tau}")

    test_clf.fit(x_train,y_train)
    y_pred =  test_clf.predict(x_test)
    test_mse = np.mean((y_test - y_pred) ** 2)
    print(f"Testing Mean Square Error: {test_mse}")


    # Save predictions to pred_path
    os.makedirs(os.path.dirname(pred_path), exist_ok=True)
    np.savetxt(pred_path,y_pred)



    # Plot data
    y_valid_pred = test_clf.predict(x_valid)
    plt.figure()
    plt.scatter(x_train[:, -1], y_train, c='b', label='training data')
    order = np.argsort(x_valid[:, -1])
    plt.scatter(x_valid[order, -1], y_valid_pred[order], c= 'r', label='validation prediction')
    # plt.scatter(x_valid[:, -1], y_valid_pred, c='r', label="validation prediction")
    # plt.plot(x_test[:, -1],y_pred, 'ro', linewidth= 2) # test prediction
    plt.legend()
    plt.xlabel('x')
    plt.ylabel('y')

    plot_path = os.path.join(os.path.dirname(pred_path), 'p05c.png')
    plt.savefig(plot_path)
    plt.show()

    return pred_path
    # *** END CODE HERE ***
