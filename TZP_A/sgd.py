import numpy as np

class SGDLinear:
    def __init__(self, learning_rate=1e-3, batch_size=32, eps=10):
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.eps = eps
        self.w = None
        self.b = None

    def compute_gradient(self, X, y, w, b):
        y_pred = X @ w + b

        error = y_pred - y
        grad_w = (2 / X.shape[0]) * (X.T @ error)
        grad_b = (2 / X.shape[0]) * np.sum(error)

        return grad_w, grad_b
    

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        for epoch in range(self.eps):
            print("epoch:", epoch)
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                grad_w, grad_b = self.compute_gradient(X_batch, y_batch, self.w, self.b)

                self.w -= self.learning_rate * grad_w
                self.b -= self.learning_rate * grad_b

    
    def predict(self, X):
        return X @ self.w + self.b