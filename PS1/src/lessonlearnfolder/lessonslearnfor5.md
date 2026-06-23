# Lessons Learned for PS1 Problem 5 (LWR)

## 5(b): Locally Weighted Regression
- `fit` in LWR stores training data (`self.x`, `self.y`); it does not learn one global theta.
- `predict` computes a new local theta for each query point using weighted normal equations.
- Weight formula used per training point:
  - `w_j = exp(-||x_j - x_i||^2 / (2 * tau^2))`
- For each query point `x_i`:
  - Build `W = diag(w)`
  - Solve `theta = (X^T W X)^(-1) X^T W y` (implemented via `np.linalg.solve`)
  - Predict `y_i = x_i @ theta`
- Common bug: returning inside the prediction loop (causes only first prediction).
- Common bug: typo `np.zeroes` instead of `np.zeros`.
- MSE formula:
  - `MSE = mean((y_pred - y_true)^2)`

## 5(c): Tuning Tau
- Use validation set to choose tau, not test set.
- Workflow:
  1. Loop through all `tau_values`.
  2. Fit model on training set.
  3. Predict on validation set.
  4. Compute validation MSE.
  5. Pick tau with smallest validation MSE.
  6. Refit with best tau and evaluate once on test set.
- `np.argmin(mse_list)` returns the index, not the tau itself.
  - `best_tau_idx = np.argmin(mse_list)`
  - `best_tau = tau_values[best_tau_idx]`

## Plotting Notes
- `plt.scatter(...)` is good for showing point overlays.
- `'r-'` style is for `plt.plot(...)`, not `plt.scatter(...)`.
- For smooth prediction trend lines:
  - `order = np.argsort(x_valid[:, -1])`
  - then plot sorted x and predictions.
- Keep axis labels and legend together:
  - `xlabel`, `ylabel`, and `legend` serve different purposes.

## File/Run Notes
- Running `python run.py 5` executes both 5(b) then 5(c).
- `plt.show()` blocks execution until the plot window is closed.
- If saving predictions fails with `FileNotFoundError`, create output dir first:
  - `os.makedirs(os.path.dirname(pred_path), exist_ok=True)`
- Save figure before `plt.show()` when needed.

## Quick Interpretation Rule
- If prediction points/curve follow the center trend of training points, fit is reasonable.
- Unmatched individual points are often noise plus residual model error.
- Use validation/test MSE for final judgment, not plot alone.
