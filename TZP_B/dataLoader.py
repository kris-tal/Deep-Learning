import os
import gzip
import numpy as np
import matplotlib.pyplot as plt

path_from = 'raw data/'

train_images_path = path_from + 'train-images.idx3-ubyte'
train_labels_path = path_from + 'train-labels.idx1-ubyte'
test_images_path = path_from + 't10k-images.idx3-ubyte'
test_labels_path = path_from + 't10k-labels.idx1-ubyte'

path_to = 'data/'

os.makedirs(path_to, exist_ok=True)

def load_mnist_images(file_path):
    with open(file_path, 'rb') as f:
        f.read(16)
        buffer = f.read()
        data = np.frombuffer(buffer, dtype=np.uint8).astype(np.float32)
        data = data.reshape(-1, 28, 28) / 255.0
    return data

def load_mnist_labels(file_path):
    with open(file_path, 'rb') as f:
        f.read(8)
        buffer = f.read()
        labels = np.frombuffer(buffer, dtype=np.uint8)
    return labels


train_images = load_mnist_images(train_images_path)
train_labels = load_mnist_labels(train_labels_path)
test_images = load_mnist_images(test_images_path)
test_labels = load_mnist_labels(test_labels_path)

np.savez_compressed(path_to + 'train', images=train_images, labels=train_labels)
np.savez_compressed(path_to + 'test', images=test_images, labels=test_labels)

print('Train images shape:', train_images.shape)
print('Train labels shape:', train_labels.shape)
print('Test images shape:', test_images.shape)
print('Test labels shape:', test_labels.shape)

class DataLoader:
    def __init__(self, file_path):
        data = np.load(file_path)
        self.images = data['images']
        self.labels = data['labels']
        self.num_samples = self.images.shape[0]

    def get_batches(self, batch_size):
        indices = np.arange(self.num_samples)
        np.random.shuffle(indices)
        for start_idx in range(0, self.num_samples, batch_size):
            end_idx = min(start_idx + batch_size, self.num_samples)
            batch_indices = indices[start_idx:end_idx]
            yield self.images[batch_indices], self.labels[batch_indices]

