import numpy as np
import matplotlib.pyplot as plt

# -----------------------
# Data 
# -----------------------
(x_train_img, y_train), (x_test_img, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize images in [0,1]
x_train_img = x_train_img.astype(np.float32) / 255.0   # (N,28,28)
x_test_img  = x_test_img.astype(np.float32)  / 255.0

y_train = y_train.astype(np.int64)
y_test  = y_test.astype(np.int64)

# Flattened versions for NumPy training
x_train = x_train_img.reshape(-1, 784)  # (N,784)
x_test  = x_test_img.reshape(-1, 784)

# print shapes of training and test here

# -----------------------
# Constructing NN Model (NumPy)
# -----------------------




# ----------------------------------------------
# Define architecture and initialize parameters
# ----------------------------------------------



# -----------------------
# Training
# -----------------------



# -----------------------
# Plots
# -----------------------
