import numpy as np
from dataLoader import DataLoader
from neuralNetwork import NeuralNetwork

num_classes = 10

def compare_predictions(y_true, y_pred):
    return np.sum(y_true == y_pred) / len(y_true)

train_data_loader = DataLoader('data/train.npz')
test_data_loader = DataLoader('data/test.npz')

X_train, y_train = train_data_loader.images, train_data_loader.labels
X_train = X_train.reshape(X_train.shape[0], -1)
y_train_onehot = np.eye(num_classes)[y_train]    #robie one-hot encoding (tym razem prawdziwe)
y_train_onehot = y_train_onehot.T

X_test, y_test = test_data_loader.images, test_data_loader.labels
X_test = X_test.reshape(X_test.shape[0], -1)

D_in = X_train.shape[1]
D_out = num_classes
K = 20
D = 30

learning_rate=0.001
batch_size=32
eps = 30

nn = NeuralNetwork(D_in, D_out, K, D, learning_rate=learning_rate, batch_size=batch_size, eps=eps)
nn.fit(X_train, y_train_onehot)

y_pred = nn.predict(X_test)
print("predictions on test set:", y_pred)
print("true labels on test set:", y_test)

acc = np.mean(y_pred == y_test)
print(f"acc: {acc*100:.2f}%")

