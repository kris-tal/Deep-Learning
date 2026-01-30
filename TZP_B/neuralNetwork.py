import numpy as np

def ReLU(preactivation):
    activation = preactivation.clip(0.0)
    return activation

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=0, keepdims=True))
    return exp_x / np.sum(exp_x, axis=0, keepdims=True)

class NeuralNetwork:
    def __init__(self, D_in, D_out, K, D, learning_rate=0.01, batch_size=32, eps=10):
        self.K = K
        
        self.weights = [None] * (self.K + 1)
        self.biases = [None] * (self.K + 1)

        self.weights[0] = np.random.normal(size=(D, D_in)) * np.sqrt(2 / D_in)      #He bo mi znikal gradient
        self.weights[-1] = np.random.normal(size=(D_out, D)) * np.sqrt(2 / D) * 0.01    #to dalam bo bez tego mi wychodzily same 1
        self.biases[0] = np.zeros((D, 1))
        self.biases[-1] = np.zeros((D_out, 1))

        for layer in range(1, K):
            self.weights[layer] = np.random.normal(size=(D, D)) * np.sqrt(2 / D)
            self.biases[layer] = np.zeros((D, 1))

        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.eps = eps

        self.all_f = [None] * (self.K + 1)
        self.all_h = [None] * (self.K + 1)

        self.all_dl_dweights = [None] * (self.K + 1)
        self.all_dl_dbiases = [None] * (self.K + 1)
        self.all_dl_df = [None] * (self.K + 1)
        self.all_dl_dh = [None] * (self.K + 1)

    def compute_network_output(self, net_input):
        self.all_h[0] = net_input

        for layer in range(self.K):
            self.all_f[layer] = self.biases[layer] + np.matmul(self.weights[layer], self.all_h[layer])
            self.all_h[layer + 1] = ReLU(self.all_f[layer])

        self.all_f[self.K] = self.biases[self.K] + np.matmul(self.weights[self.K], self.all_h[self.K])

        net_out = softmax(self.all_f[self.K])
        return net_out
    
    def cross_entropy_loss(self, probs, y_true):
        eps = 1e-12
        clipped = np.clip(probs, eps, 1.0 - eps)
        return -np.mean(np.sum(y_true * np.log(clipped), axis=0))

    def d_loss_d_output(self, probs, y_true):
        return probs - y_true

    def backward_pass(self, probs, y_true):
        self.all_dl_df[self.K] = probs - y_true

        for layer in range(self.K, -1, -1):
            self.all_dl_dbiases[layer] = np.mean(self.all_dl_df[layer], axis=1, keepdims=True)
            self.all_dl_dweights[layer] = np.matmul(self.all_dl_df[layer], self.all_h[layer].T) / self.all_dl_df[layer].shape[1]

            if layer > 0:
                self.all_dl_dh[layer] = np.matmul(self.weights[layer].T, self.all_dl_df[layer])
                relu_grad = (self.all_f[layer - 1] > 0).astype(float)
                self.all_dl_df[layer - 1] = self.all_dl_dh[layer] * relu_grad

    
    def fit(self, X, y):
        n_samples = X.shape[0]

        for epoch in range(self.eps):
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[:, indices] 
            total_loss = 0.0

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                X_batch = X_shuffled[start:end].T
                y_batch = y_shuffled[:, start:end]

                probs = self.compute_network_output(X_batch)
                self.backward_pass(probs, y_batch)

                for layer in range(self.K + 1):
                    self.weights[layer] -= self.learning_rate * self.all_dl_dweights[layer]
                    self.biases[layer] -= self.learning_rate * self.all_dl_dbiases[layer]

            loss = self.cross_entropy_loss(probs, y_batch)
            total_loss += loss * X_batch.shape[1]
            print(f"epoch {epoch}: loss = {total_loss / n_samples:.4f}")

        return
    
    def predict(self, X):
        probs = self.compute_network_output(X.T)
        preds = np.argmax(probs, axis=0)
        return preds
                
        

