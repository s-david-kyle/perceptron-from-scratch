import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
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







#what parameters are we difining here and how do we know which to define?
  # answer

def init_mlp(sizes, seed=0):
    # sizes: e.g. [784, 400, 150, 10]
    rng = np.random.default_rng(seed)
    W, b = [], []
    for din, dout in zip(sizes[:-1], sizes[1:]):
        # He init for ReLU layers; last layer also OK with small scale
        scale = np.sqrt(2.0 / din)
        W.append((rng.standard_normal((din, dout)) * scale).astype(np.float32))
        b.append(np.zeros((dout,), dtype=np.float32))
    return W, b

D, H1, K = 784, 784, 10
W, b = init_mlp([D, H1, K], seed=0)


# print(f"Shape of A: {X.shape}")
# print(f"Shape of b: {y.shape}")

# -----------------------
# Constructing NN Model (NumPy)
# -----------------------
def relu(x): return np.maximum(x, 0.0)

def softmax(z):
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)

def init_mlp(sizes, seed=0):
    # sizes: e.g. [784, 400, 150, 10]
    rng = np.random.default_rng(seed)
    W, b = [], []
    for din, dout in zip(sizes[:-1], sizes[1:]):
        # He init for ReLU layers; last layer also OK with small scale
        scale = np.sqrt(2.0 / din)
        W.append((rng.standard_normal((din, dout)) * scale).astype(np.float32))
        b.append(np.zeros((dout,), dtype=np.float32))
    return W, b

def forward(X, W, b, y):
    # caches for backprop
    A = [X]     # activations, A[0]=X
    Z = []      # pre-activations
    L = len(W)
    for i in range(L):
        z = A[-1] @ W[i] + b[i]
        Z.append(z)
        if i < L - 1:   # hidden
            A.append(relu(z))
        else:           # output logits
            A.append(z)

    logits = A[-1]
    P = softmax(logits)
    loss = -np.log(softmax(A[-1])[np.arange(X.shape[0]), y] + 1e-12).mean()
    return A, Z, logits, P, loss




def loss_and_grads(X, y, W, b):
    # forward
    # logits = A[-1]          #output layer before softmax
    # P = softmax(logits)     #ouptut layer with softmax
    N = X.shape[0]          # shows row total
    # loss = -np.log(softmax(A[-1])[np.arange(X.shape[0]), y] + 1e-12).mean() #CE calculates the loss
    A, Z, logits, P, loss = forward(X, W, b, y) # run forward prop
    dW, db = backprop(loss, P, W, b, N,A, Z, y)
    return loss, dW, db

def backprop(loss, P, W, b, N, A, Z, y):
      dW = [None] * len(W)
      db = [None] * len(b)

      dlogits = P
      dlogits[np.arange(N), y] -= 1.0
      dlogits /= N

      delta = dlogits
      for i in reversed(range(len(W))): # this is performing backprop once
          dW[i] = A[i].T @ delta        # take the derivative of the weights
          db[i] = delta.sum(axis=0)    # take the derivative of the bias

          if i > 0:
              delta = (delta @ W[i].T) * (Z[i-1] > 0)  # back through ReLU
      return dW, db

def gd_step(W, b, dW, db, lr, v, vb): #step rule and where optimizer goes



    # print(v[0].size)
    # print(W[0].size)
    for i in range(len(W)):
      Lambda = 0.001

      v[i] = (0.9 * v[i]) -lr * (dW[i] + Lambda*W[i])
      vb[i] = (0.9 * vb[i]) - lr * db[i]
      W[i] += v[i]
      b[i] += vb[i]

      # W[i] = np.abs(W[i]) - Lambda*W[i]

      # np.maximum(np.abs(W[i]) - lr * Lambda * np.ones((784, 1)), 0) * np.sign(W[i])  # prox for norm_1
      # b[i] = np.maximum(np.abs(b[i]) - lr * Lambda * np.ones_like(b[i]), 0) * np.sign(b[i])  # prox for norm_1



    # for i in range(len(W)):
    #     v[i] = (0.9 * v[i]) -lr * dW[i]
    #     vb[i] = (0.9 * vb[i]) - lr * db[i]


    return W, b, v, vb

def foward_probs(x, W, b, y):
  A, Z, logits, P, loss = forward(x, W, b, y)
  logits = A[-1]                # shape (N, K)
  return softmax(logits)        # softmax over logits

def accuracy(x,y, W, b):
  p = foward_probs(x, W, b, y)
  y_pred = np.argmax(p, axis = 1)
  acc = np.mean(y_pred == y)
  return acc


# ----------------------------------------------
# Define architecture and initialize parameters
# ----------------------------------------------
# D, H1, K = d, 100, 2
W, b = init_mlp([D, H1, K], seed=0)

# -----------------------
# Training: full-batch Gradient Descent
# -----------------------

def train_model(X, y, W, b, lr, iterations):
  train_losses = []
  test_accs = []
  diff_vec = []
  v = [np.zeros_like(w) for w in W]
  vb = [np.zeros_like(bi) for bi in b]
  gamma = 0.9
  # batch_size = 60000
  num_samples = X.shape[0]

  for it in range(1, iterations + 1):
      # 1. Shuffle data every epoch to avoid "memorizing" the order
      indices = np.arange(num_samples)
      np.random.shuffle(indices)
      X_shuffled = X[indices]
      y_shuffled = y[indices]
      batch_size = 100
      # 2. Loop through the batches
      print(it)
      for start in range(0, num_samples, batch_size):
          # print(start)
          end = start + batch_size
          X_batch = X_shuffled[start:end]
          y_batch = y_shuffled[start:end]

          # 3. Calculate grads and step ONLY on this batch
          loss, dW, db = loss_and_grads(X_batch, y_batch, W, b)
          W, b, v, vb = gd_step(W, b, dW, db, lr, v, vb)
      # train_losses.append(train_loss)
      final_acc = accuracy(X, y, W, b)
      print(f"Final tjjojojojojojojojojorain acc: {final_acc:.4f}")

      # t_old = t_mass
      # t_mass = (1 + np.sqrt(1 + 4 * t_mass**2)) / 2
      # y_lookahead = x + ((t_old - 1) / t_mass) * (x - x_old)

      # if it % 100 == 0: #progress moniotor 2
      # train_acc = accuracy(x_train, y_train, W, b)
      # print(f"iter {it:4d} | train_loss={train_loss:.4f} | train_acc={train_acc:.4f}")
  return W, b, train_losses, train_acc


lr = 0.05
iterations = 1000


W, b, train_losses, train_acc = train_model(x_train, y_train, W, b, lr, iterations)








    # Calculate the current W and b before updating for progress monitoring
    # W_old = [w.copy() for w in W]
    # b_old = [bi.copy() for bi in b]



    # # Calculate the difference after the update
    # current_diff = 0.0
    # for i in range(len(W)):  #moniror progress
    #     current_diff += np.abs(W[i] - W_old[i]).sum()
    #     current_diff += np.abs(b[i] - b_old[i]).sum()
    # diff_vec.append(current_diff/lr)




final_acc = accuracy(X, y, W, b)
print(f"Final train acc: {final_acc:.4f}")

# -----------------------
plt.figure()
plt.plot(train_losses, label="train loss")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Train Loss vs Iterations (Gradient Descent)")
plt.legend()
plt.grid(True)
plt.show()

plt.figure()
plt.semilogy(diff_vec, label="||x_{k+1}-x_k||/alpha")
plt.xlabel("Iteration")
plt.ylabel("Norm of parameter change")
plt.title("Norm of Parameter Change vs Iterations (Gradient Descent)")
plt.legend()
plt.grid(True)
plt.show()
