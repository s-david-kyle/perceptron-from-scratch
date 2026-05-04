import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import gzip
import os

np.random.seed(42)

# -----------------------
# Output directory for paper figures
# -----------------------
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def savefig(filename):
    """Save current figure to FIG_DIR with tight layout and high DPI."""
    path = os.path.join(FIG_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Saved: {path}")

# -----------------------
# Data
# -----------------------
def load_mnist():
    base = "https://storage.googleapis.com/cvdf-datasets/mnist/"
    files = ["train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
             "t10k-images-idx3-ubyte.gz",  "t10k-labels-idx1-ubyte.gz"]
    os.makedirs("mnist_data", exist_ok=True)
    for fname in files:
        path = f"mnist_data/{fname}"
        if not os.path.exists(path):
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(base + fname, path)
    def read_images(p):
        with gzip.open(p, 'rb') as f:
            return np.frombuffer(f.read(), dtype=np.uint8)[16:].reshape(-1, 28, 28)
    def read_labels(p):
        with gzip.open(p, 'rb') as f:
            return np.frombuffer(f.read(), dtype=np.uint8)[8:]
    return (read_images("mnist_data/train-images-idx3-ubyte.gz"),
            read_labels("mnist_data/train-labels-idx1-ubyte.gz"),
            read_images("mnist_data/t10k-images-idx3-ubyte.gz"),
            read_labels("mnist_data/t10k-labels-idx1-ubyte.gz"))

x_train_img, y_train, x_test_img, y_test = load_mnist()

# Normalize images in [0,1]
x_train_img = x_train_img.astype(np.float32) / 255.0   # (N,28,28)
x_test_img  = x_test_img.astype(np.float32)  / 255.0

y_train = y_train.astype(np.int64)
y_test  = y_test.astype(np.int64)

# Flattened versions for NumPy training
x_train = x_train_img.reshape(-1, 784)  # (N,784)
x_test  = x_test_img.reshape(-1, 784)

print("Training images (raw):", x_train_img.shape)
print("Test images (raw):", x_test_img.shape)
print("Training labels:", y_train.shape)
print("Test labels:", y_test.shape)
print("Training images (flattened):", x_train.shape)
print("Test images (flattened):", x_test.shape)

# -----------------------
# Constructing NN Model (NumPy)
# -----------------------
def init_params(layer_sizes, activation='relu'):
    params = []
    for i in range(len(layer_sizes) - 1):
        fan_in  = layer_sizes[i]
        fan_out = layer_sizes[i+1]
        if activation == 'relu':
            scale = np.sqrt(2 / fan_in)     # He
        else:
            scale = np.sqrt(1 / fan_in)     # Glorot/Xavier for sigmoid, tanh
        W = np.random.uniform(-scale, scale, (fan_out, fan_in))
        b = np.zeros((fan_out, 1))
        params.append({'W': W, 'b': b})
    return params

def relu(z):
    return np.maximum(0, z)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def tanh(z):
    return np.tanh(z)

def softmax(z):
    e_x = np.exp(z - np.max(z, axis=0, keepdims=True))
    res = e_x / np.sum(e_x, axis=0, keepdims=True)
    return res


def forward(x, params, activation='relu'):

    z_cache = []
    A_prev_cache = []

    for i in range(len(params)):        

        W = params[i]['W']
        b = params[i]['b']
        z = (W @ x + b)
        
        A_prev_cache.append(x)

        if i != len(params) - 1:  
            if activation == 'relu':          
                x = relu(z)
            elif activation == 'sigmoid':
                x = sigmoid(z)
            else: 
                x = tanh(z)
        else:
            x = softmax(z)
        
        z_cache.append(z)

    return x, z_cache, A_prev_cache

def neg_log_loss(probs, y):
    samples = len(y)
    probs = np.clip(probs, 1e-12, 1.0)
    probs_correct_label = probs[y, np.arange(samples)]
    loss = np.mean(-np.log(probs_correct_label))

    return loss

def backward(probs, y, params, z_cache, A_prev_cache, activation='relu'):
    samples = len(y)

    y_one_hot = np.zeros_like(probs)
    y_one_hot[y, np.arange(samples)] = 1

    grads = [None] * len(params)

    # output layer
    dZ = (probs - y_one_hot) / samples

    for i in range(len(params) - 1, -1, -1):
        A_prev = A_prev_cache[i]

        dW = dZ @ A_prev.T
        db = np.sum(dZ, axis = 1, keepdims = True)

        grads[i] = {"dW": dW, "db": db}

        if i > 0:
            dA_prev = params[i]["W"].T @ dZ
            if activation == 'relu':          
                dZ = dA_prev * (z_cache[i - 1] > 0).astype(np.float32)
            elif activation == 'sigmoid':
                dZ = dA_prev * (sigmoid(z_cache[i - 1]) * (1 - sigmoid(z_cache[i - 1]))).astype(np.float32)
            else: 
                dZ = dA_prev * (1 - np.tanh(z_cache[i - 1])**2).astype(np.float32)
            

    return grads

def gradient_descent(params, grads, learning_rate, lambda_=0.0, reg='none', N=1):
    for i in range(len(params)):
        dW = grads[i]['dW']

        if reg == 'l2':
            dW = dW + (lambda_ / N) * params[i]['W']  # divide by N, not batch_size
        elif reg == 'l1':
            dW = dW + (lambda_ / N) * np.sign(params[i]['W'])

        params[i]['W'] -= learning_rate * dW
        params[i]['b'] -= learning_rate * grads[i]['db']

    return params

def accuracy(probs, y):
    y_pred = np.argmax(probs, axis = 0)
    return np.mean(y_pred == y)

# ----------------------------------------------
# Define architecture and initialize parameters
# ----------------------------------------------
layer_sizes = [784, 64, 64, 64, 10]
params = init_params(layer_sizes)

for i, layer in enumerate(params):
    print(f"Layer {i}: W={layer['W'].shape}, b={layer['b'].shape}")

# -----------------------
# Training
# -----------------------

# --- Gradient Descent ---
#GD

losses = []
grad_norms = []
epsilon = 1e-4
max_iter = 400

count = 0

params = init_params(layer_sizes)

while count < max_iter:
    probs, z_cache, A_prev_cache = forward(x_train.T, params)
    loss = neg_log_loss(probs, y_train)
    grads = backward(probs, y_train, params, z_cache, A_prev_cache, activation='relu')
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms.append(np.sqrt(grad_norm))
    params = gradient_descent(params, grads, learning_rate=0.1)

    losses.append(loss)
    count += 1

    if count % 10 == 0:
        print(f"Step {count} | Loss: {loss:.4f} | Grad norm: {grad_norms[-1]:.4f}")

    if grad_norms[-1] < epsilon:  # converge on grad norm, not loss delta
        print(f"Converged at step {count}")
        break

gd_losses = losses.copy()
gd_grad_norms = grad_norms.copy()

# --- SGD ---
# SGD

losses = []
grad_norms = []
epsilon = 1e-4

count = 0

batch_size = 256

params = init_params(layer_sizes)

while count < 400: 

    randoms = np.random.permutation(len(x_train))
    mini_batch_indices = randoms[:batch_size]

    X_mini_batch = x_train[mini_batch_indices]
    Y_mini_batch = y_train[mini_batch_indices]

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params)
    loss_before = neg_log_loss(probs, Y_mini_batch)
    grads = backward(probs, Y_mini_batch, params, z_cache, A_prev_cache)
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms.append(np.sqrt(grad_norm))
    params = gradient_descent(params, grads, learning_rate=0.1)

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params)
    loss_after = neg_log_loss(probs, Y_mini_batch)
    losses.append(loss_after)

    count += 1
    if count % 10 == 0:
        print(f"Step {count} | Loss before: {loss_before:.4f} | Loss after: {loss_after:.4f}")
    
sgd_losses = losses.copy()
sgd_grad_norms = grad_norms.copy()

probs_test, _, _ = forward(x_test.T, params)
print(f"Test accuracy: {accuracy(probs_test, y_test):.4f}")

# --- AGD ---
#AGD

epsilon = 1e-4
count = 1
losses = []
grad_norms = []

params = init_params(layer_sizes)

params_old = [{'W': layer['W'].copy(), 'b': layer['b'].copy()} for layer in params]

while True:

    beta = (count - 1) / (count + 2)

    # extrapolated point
    params_y = [
        {
            'W': params[i]['W'] + beta * (params[i]['W'] - params_old[i]['W']),
            'b': params[i]['b'] + beta * (params[i]['b'] - params_old[i]['b'])
        }
        for i in range(len(params))
    ]

    # evaluate gradient at y_k, not at params
    probs, z_cache, A_prev_cache = forward(x_train.T, params_y)
    loss_before = neg_log_loss(probs, y_train)
    grads = backward(probs, y_train, params_y, z_cache, A_prev_cache)

    # compute gradient norm
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms.append(np.sqrt(grad_norm))

    # save current params before update
    params_prev = [{'W': layer['W'].copy(), 'b': layer['b'].copy()} for layer in params]

    # gradient step from y_k
    params = gradient_descent(params_y, grads, learning_rate = 0.1)

    # check loss after update
    probs, z_cache, A_prev_cache = forward(x_train.T, params)
    loss_after = neg_log_loss(probs, y_train)
    losses.append(loss_after)

    # now shift old iterate
    params_old = params_prev

    if count % 10 == 0:
        print(f"Step {count} | Loss before: {loss_before:.4f} | Loss after: {loss_after:.4f}")

    if abs(loss_before - loss_after) < epsilon:
        print(f"Step {count} | Loss before: {loss_before:.4f} | Loss after: {loss_after:.4f}")
        break

    count += 1

agd_losses = losses.copy()
agd_grad_norms = grad_norms.copy()

probs_test, _, _ = forward(x_test.T, params)
print(f"Test accuracy: {accuracy(probs_test, y_test):.4f}")
print(f"Converged at step: {count}")
print(f"Final loss: {loss_after:.4f}")



# --- SGD + L1 ---
# SGD with L1 regularization
losses_l1 = []
grad_norms_l1 = []
count = 0
batch_size = 256
params = init_params(layer_sizes)

while count < 600:
    randoms = np.random.permutation(len(x_train))
    mini_batch_indices = randoms[:batch_size]
    X_mini_batch = x_train[mini_batch_indices]
    Y_mini_batch = y_train[mini_batch_indices]

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params)
    grads = backward(probs, Y_mini_batch, params, z_cache, A_prev_cache)
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms_l1.append(np.sqrt(grad_norm))
    params = gradient_descent(params, grads, learning_rate=0.1, lambda_=0.001, reg='l1', N=len(x_train))

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params)
    loss_after = neg_log_loss(probs, Y_mini_batch)
    losses_l1.append(loss_after)
    count += 1

probs_test, _, _ = forward(x_test.T, params)
print(f"L1 Test accuracy: {accuracy(probs_test, y_test):.4f}")

# --- SGD + L2 ---
# SGD with L2 regularization
losses_l2 = []
grad_norms_l2 = []
count = 0
params = init_params(layer_sizes)

while count < 600:
    randoms = np.random.permutation(len(x_train))
    mini_batch_indices = randoms[:batch_size]
    X_mini_batch = x_train[mini_batch_indices]
    Y_mini_batch = y_train[mini_batch_indices]

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params)
    grads = backward(probs, Y_mini_batch, params, z_cache, A_prev_cache)
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms_l2.append(np.sqrt(grad_norm))
    params = gradient_descent(params, grads, learning_rate=0.1, lambda_=0.001, reg='l2', N=len(x_train))

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params)
    loss_after = neg_log_loss(probs, Y_mini_batch)
    losses_l2.append(loss_after)
    count += 1

probs_test, _, _ = forward(x_test.T, params)
print(f"L2 Test accuracy: {accuracy(probs_test, y_test):.4f}")

# --- SGD ReLU ---
# SGD using Relu

losses = []
grad_norms = []
epsilon = 1e-4

count = 0

batch_size = 256

params = init_params(layer_sizes, activation='relu')

while count < 400: 

    randoms = np.random.permutation(len(x_train))
    mini_batch_indices = randoms[:batch_size]

    X_mini_batch = x_train[mini_batch_indices]
    Y_mini_batch = y_train[mini_batch_indices]

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params, activation='relu')
    loss_before = neg_log_loss(probs, Y_mini_batch)
    grads = backward(probs, Y_mini_batch, params, z_cache, A_prev_cache, activation='relu')
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms.append(np.sqrt(grad_norm))
    params = gradient_descent(params, grads, learning_rate=0.1)

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params, activation='relu')
    loss_after = neg_log_loss(probs, Y_mini_batch)
    losses.append(loss_after)

    count += 1
    if count % 10 == 0:
        print(f"Step {count} | Loss before: {loss_before:.4f} | Loss after: {loss_after:.4f}")
    
sgd_relu_losses = losses.copy()
sgd_relu_grad_norms = grad_norms.copy()

probs_test, _, _ = forward(x_test.T, params)
print(f"Test accuracy: {accuracy(probs_test, y_test):.4f}")

# --- SGD Sigmoid ---
# SGD using sigmoid

losses = []
grad_norms = []
epsilon = 1e-4

count = 0

batch_size = 256

params = init_params(layer_sizes, activation='sigmoid')

while count < 400: 

    randoms = np.random.permutation(len(x_train))
    mini_batch_indices = randoms[:batch_size]

    X_mini_batch = x_train[mini_batch_indices]
    Y_mini_batch = y_train[mini_batch_indices]

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params, activation='sigmoid')
    loss_before = neg_log_loss(probs, Y_mini_batch)
    grads = backward(probs, Y_mini_batch, params, z_cache, A_prev_cache, activation='sigmoid')
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms.append(np.sqrt(grad_norm))
    params = gradient_descent(params, grads, learning_rate=0.1)

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params, activation='sigmoid')
    loss_after = neg_log_loss(probs, Y_mini_batch)
    losses.append(loss_after)

    count += 1
    if count % 10 == 0:
        print(f"Step {count} | Loss before: {loss_before:.4f} | Loss after: {loss_after:.4f}")
    
sgd_sigmoid_losses = losses.copy()
sgd_sigmoid_grad_norms = grad_norms.copy()

probs_test, _, _ = forward(x_test.T, params, activation='sigmoid')
print(f"Test accuracy: {accuracy(probs_test, y_test):.4f}")

# --- SGD Tanh ---
# SGD using tanh

losses = []
grad_norms = []
epsilon = 1e-4

count = 0

batch_size = 256

params = init_params(layer_sizes, activation='tanh')

while count < 400: 

    randoms = np.random.permutation(len(x_train))
    mini_batch_indices = randoms[:batch_size]

    X_mini_batch = x_train[mini_batch_indices]
    Y_mini_batch = y_train[mini_batch_indices]

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params, activation='tanh')
    loss_before = neg_log_loss(probs, Y_mini_batch)
    grads = backward(probs, Y_mini_batch, params, z_cache, A_prev_cache, activation='tanh')
    grad_norm = sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    )
    grad_norms.append(np.sqrt(grad_norm))
    params = gradient_descent(params, grads, learning_rate=0.1)

    probs, z_cache, A_prev_cache = forward(X_mini_batch.T, params, activation='tanh')
    loss_after = neg_log_loss(probs, Y_mini_batch)
    losses.append(loss_after)

    count += 1
    if count % 10 == 0:
        print(f"Step {count} | Loss before: {loss_before:.4f} | Loss after: {loss_after:.4f}")
    
sgd_tanh_losses = losses.copy()
sgd_tanh_grad_norms = grad_norms.copy()

probs_test, _, _ = forward(x_test.T, params, activation='tanh')
print(f"Test accuracy: {accuracy(probs_test, y_test):.4f}")

# -----------------------
# Plots
# -----------------------


plt.figure()
plt.plot(gd_losses, label='GD')
plt.plot(sgd_losses, label='SGD')
plt.plot(agd_losses, label='AGD')
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Training Loss Comparison")
plt.legend()
plt.grid(True)
savefig("fig_optimizer_loss.pdf")   # \includegraphics{fig_optimizer_loss}
plt.show()

plt.figure()
plt.semilogy(gd_grad_norms, label='GD')
plt.semilogy(sgd_grad_norms, label='SGD')
plt.semilogy(agd_grad_norms, label='AGD')
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.title("Gradient Norm Comparison")
plt.legend()
plt.grid(True)
savefig("fig_optimizer_gradnorm.pdf")   # \includegraphics{fig_optimizer_gradnorm}
plt.show()

plt.figure()
plt.plot(sgd_losses, label='SGD (no reg)')
plt.plot(losses_l1, label='SGD + L1')
plt.plot(losses_l2, label='SGD + L2')
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("SGD Regularization Comparison")
plt.legend()
plt.grid(True)
savefig("fig_reg_loss.pdf")   # \includegraphics{fig_reg_loss}
plt.show()

plt.figure()
plt.semilogy(sgd_grad_norms, label='SGD (no reg)')
plt.semilogy(grad_norms_l1, label='SGD + L1')
plt.semilogy(grad_norms_l2, label='SGD + L2')
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.title("Gradient Norm - Regularization Comparison")
plt.legend()
plt.grid(True)
savefig("fig_reg_gradnorm.pdf")   # \includegraphics{fig_reg_gradnorm}
plt.show()

plt.figure()
plt.plot(sgd_relu_losses, label='SGD Relu')
plt.plot(sgd_sigmoid_losses, label='SGD sigmoid')
plt.plot(sgd_tanh_losses, label='SGD tanh')
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("SGD Activation Comparison")
plt.legend()
plt.grid(True)
savefig("fig_activation_loss.pdf")   # \includegraphics{fig_activation_loss}
plt.show()

plt.figure()
plt.semilogy(sgd_relu_grad_norms, label='SGD Relu')
plt.semilogy(sgd_sigmoid_grad_norms, label='SGD sigmoid')
plt.semilogy(sgd_tanh_grad_norms, label='SGD tanh')
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.title("Gradient Norm - Activation Comparison")
plt.legend()
plt.grid(True)
savefig("fig_activation_gradnorm.pdf")   # \includegraphics{fig_activation_gradnorm}
plt.show()

# -----------------------
# Weight Visualization (best model: load saved params)
# -----------------------
# Load the best saved weights (SGD + L2, 5000 iterations)
best_params = []
for i in range(4):
    W = np.load(f"saved_params/W{i}.npy")
    b = np.load(f"saved_params/b{i}.npy")
    best_params.append({'W': W, 'b': b})

# Visualize first-layer weights: each row of W0 is a 784-dim filter
W0 = best_params[0]['W']   # shape: (64, 784)
fig, axes = plt.subplots(8, 8, figsize=(8, 8))
for idx, ax in enumerate(axes.flat):
    if idx < W0.shape[0]:
        neuron = W0[idx].reshape(28, 28)
        vmax = np.abs(neuron).max()
        ax.imshow(neuron, cmap='bwr', vmin=-vmax, vmax=vmax)
    ax.axis('off')
fig.suptitle("First-Layer Weight Visualization (64 neurons)", fontsize=12)
savefig("fig_weight_visualization.pdf")   # \includegraphics{fig_weight_visualization}
plt.show()
