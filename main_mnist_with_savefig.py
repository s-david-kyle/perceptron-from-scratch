import numpy as np
import matplotlib.pyplot as plt
import urllib.request
import gzip
import os

np.random.seed(42)


FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

def savefig(filename):
    """Save current figure to FIG_DIR with tight layout and high DPI."""
    path = os.path.join(FIG_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Saved: {path}")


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

x_train_img = x_train_img.astype(np.float32) / 255.0
x_test_img  = x_test_img.astype(np.float32)  / 255.0
y_train = y_train.astype(np.int64)
y_test  = y_test.astype(np.int64)
x_train = x_train_img.reshape(-1, 784)
x_test  = x_test_img.reshape(-1, 784)

print("Training images (raw):", x_train_img.shape)
print("Test images (raw):", x_test_img.shape)
print("Training labels:", y_train.shape)
print("Test labels:", y_test.shape)
print("Training images (flattened):", x_train.shape)
print("Test images (flattened):", x_test.shape)

#model
def init_params(layer_sizes, activation='relu'):
    params = []
    for i in range(len(layer_sizes) - 1):
        fan_in  = layer_sizes[i]
        fan_out = layer_sizes[i+1]
        scale = np.sqrt(2 / fan_in) if activation == 'relu' else np.sqrt(1 / fan_in)
        W = np.random.uniform(-scale, scale, (fan_out, fan_in))
        b = np.zeros((fan_out, 1))
        params.append({'W': W, 'b': b})
    return params

def relu(z):     return np.maximum(0, z)
def sigmoid(z):  return 1 / (1 + np.exp(-z))
def tanh(z):     return np.tanh(z)

def softmax(z):
    e_x = np.exp(z - np.max(z, axis=0, keepdims=True))
    return e_x / np.sum(e_x, axis=0, keepdims=True)

def forward(x, params, activation='relu'):
    z_cache, A_prev_cache = [], []
    for i in range(len(params)):
        z = params[i]['W'] @ x + params[i]['b']
        A_prev_cache.append(x)
        if i != len(params) - 1:
            if activation == 'relu':      x = relu(z)
            elif activation == 'sigmoid': x = sigmoid(z)
            else:                         x = tanh(z)
        else:
            x = softmax(z)
        z_cache.append(z)
    return x, z_cache, A_prev_cache

def neg_log_loss(probs, y):
    probs = np.clip(probs, 1e-12, 1.0)
    return np.mean(-np.log(probs[y, np.arange(len(y))]))

def backward(probs, y, params, z_cache, A_prev_cache, activation='relu'):
    samples = len(y)
    y_one_hot = np.zeros_like(probs)
    y_one_hot[y, np.arange(samples)] = 1
    grads = [None] * len(params)
    dZ = (probs - y_one_hot) / samples
    for i in range(len(params) - 1, -1, -1):
        grads[i] = {"dW": dZ @ A_prev_cache[i].T,
                    "db": np.sum(dZ, axis=1, keepdims=True)}
        if i > 0:
            dA = params[i]["W"].T @ dZ
            if activation == 'relu':
                dZ = dA * (z_cache[i-1] > 0).astype(np.float32)
            elif activation == 'sigmoid':
                s = sigmoid(z_cache[i-1])
                dZ = dA * (s * (1 - s)).astype(np.float32)
            else:
                dZ = dA * (1 - np.tanh(z_cache[i-1])**2).astype(np.float32)
    return grads

def gradient_descent(params, grads, learning_rate, lambda_=0.0, reg='none', N=1):
    for i in range(len(params)):
        dW = grads[i]['dW']
        if reg == 'l2':  dW = dW + (lambda_ / N) * params[i]['W']
        elif reg == 'l1': dW = dW + (lambda_ / N) * np.sign(params[i]['W'])
        params[i]['W'] -= learning_rate * dW
        params[i]['b'] -= learning_rate * grads[i]['db']
    return params

def accuracy(probs, y):
    return np.mean(np.argmax(probs, axis=0) == y)

def grad_norm(grads):
    return np.sqrt(sum(
        np.linalg.norm(grads[i]['dW'])**2 + np.linalg.norm(grads[i]['db'])**2
        for i in range(len(grads))
    ))

layer_sizes = [784, 64, 64, 64, 10]
batch_size  = 256


# Gradient Descent  — 400 iterations, full batch

params = init_params(layer_sizes)
losses, norms = [], []
epsilon = 1e-4

for count in range(1, 401):
    probs, zc, ac = forward(x_train.T, params)
    loss  = neg_log_loss(probs, y_train)
    grads = backward(probs, y_train, params, zc, ac)
    gn    = grad_norm(grads)
    norms.append(gn)
    params = gradient_descent(params, grads, learning_rate=0.1)
    losses.append(loss)
    if count % 10 == 0:
        print(f"GD  {count:4d} | Loss: {loss:.4f} | GradNorm: {gn:.4f}")
    if gn < epsilon:
        print(f"GD converged at step {count}")
        break

gd_losses, gd_grad_norms = losses.copy(), norms.copy()
probs_test, _, _ = forward(x_test.T, params)
print(f"GD Test accuracy: {accuracy(probs_test, y_test):.4f}")


# SGD — 600 iterations

params = init_params(layer_sizes)
losses, norms = [], []

for count in range(1, 601):
    idx  = np.random.permutation(len(x_train))[:batch_size]
    probs, zc, ac = forward(x_train[idx].T, params)
    grads = backward(probs, y_train[idx], params, zc, ac)
    norms.append(grad_norm(grads))
    params = gradient_descent(params, grads, learning_rate=0.1)
    probs, zc, ac = forward(x_train[idx].T, params)
    losses.append(neg_log_loss(probs, y_train[idx]))
    if count % 10 == 0:
        print(f"SGD {count:4d} | Loss: {losses[-1]:.4f}")

sgd_losses, sgd_grad_norms = losses.copy(), norms.copy()
# Slices for the optimizer comparison plot (400 iter)
sgd_losses_400     = sgd_losses[:400]
sgd_grad_norms_400 = sgd_grad_norms[:400]

probs_test, _, _ = forward(x_test.T, params)
sgd_acc_400  = None   # computed below from the 400-step snapshot
sgd_acc_600  = accuracy(probs_test, y_test)
print(f"SGD Test accuracy (600 iter): {sgd_acc_600:.4f}")


# AGD — runs until convergence

params     = init_params(layer_sizes)
params_old = [{'W': l['W'].copy(), 'b': l['b'].copy()} for l in params]
losses, norms = [], []
epsilon = 1e-4
count   = 1

while True:
    beta     = (count - 1) / (count + 2)
    params_y = [
        {'W': params[i]['W'] + beta * (params[i]['W'] - params_old[i]['W']),
         'b': params[i]['b'] + beta * (params[i]['b'] - params_old[i]['b'])}
        for i in range(len(params))
    ]
    probs, zc, ac  = forward(x_train.T, params_y)
    loss_before    = neg_log_loss(probs, y_train)
    grads          = backward(probs, y_train, params_y, zc, ac)
    gn             = grad_norm(grads)
    norms.append(gn)
    params_prev    = [{'W': l['W'].copy(), 'b': l['b'].copy()} for l in params]
    params         = gradient_descent(params_y, grads, learning_rate=0.1)
    probs, zc, ac  = forward(x_train.T, params)
    loss_after     = neg_log_loss(probs, y_train)
    losses.append(loss_after)
    params_old     = params_prev
    if count % 10 == 0:
        print(f"AGD {count:4d} | Loss: {loss_after:.4f} | GradNorm: {gn:.4f}")
    if abs(loss_before - loss_after) < epsilon:
        print(f"AGD converged at step {count}")
        break
    count += 1

agd_losses, agd_grad_norms = losses.copy(), norms.copy()
probs_test, _, _ = forward(x_test.T, params)
print(f"AGD Test accuracy: {accuracy(probs_test, y_test):.4f}")
print(f"AGD converged at step: {count}")


# SGD + L1  — 600 iterations

params = init_params(layer_sizes)
losses_l1, grad_norms_l1 = [], []

for count in range(1, 601):
    idx  = np.random.permutation(len(x_train))[:batch_size]
    probs, zc, ac = forward(x_train[idx].T, params)
    grads = backward(probs, y_train[idx], params, zc, ac)
    grad_norms_l1.append(grad_norm(grads))
    params = gradient_descent(params, grads, learning_rate=0.1,
                              lambda_=0.001, reg='l1', N=len(x_train))
    probs, zc, ac = forward(x_train[idx].T, params)
    losses_l1.append(neg_log_loss(probs, y_train[idx]))

probs_test, _, _ = forward(x_test.T, params)
l1_acc = accuracy(probs_test, y_test)
print(f"L1 Test accuracy: {l1_acc:.4f}")


# SGD + L2  — 600 iterations

params = init_params(layer_sizes)
losses_l2, grad_norms_l2 = [], []

for count in range(1, 601):
    idx  = np.random.permutation(len(x_train))[:batch_size]
    probs, zc, ac = forward(x_train[idx].T, params)
    grads = backward(probs, y_train[idx], params, zc, ac)
    grad_norms_l2.append(grad_norm(grads))
    params = gradient_descent(params, grads, learning_rate=0.1,
                              lambda_=0.001, reg='l2', N=len(x_train))
    probs, zc, ac = forward(x_train[idx].T, params)
    losses_l2.append(neg_log_loss(probs, y_train[idx]))

probs_test, _, _ = forward(x_test.T, params)
l2_acc = accuracy(probs_test, y_test)
print(f"L2 Test accuracy: {l2_acc:.4f}")


# SGD + ReLU  activation comparison

params = init_params(layer_sizes, activation='relu')
losses, norms = [], []

for count in range(1, 401):
    idx  = np.random.permutation(len(x_train))[:batch_size]
    probs, zc, ac = forward(x_train[idx].T, params, activation='relu')
    grads = backward(probs, y_train[idx], params, zc, ac, activation='relu')
    norms.append(grad_norm(grads))
    params = gradient_descent(params, grads, learning_rate=0.1)
    probs, zc, ac = forward(x_train[idx].T, params, activation='relu')
    losses.append(neg_log_loss(probs, y_train[idx]))

sgd_relu_losses, sgd_relu_grad_norms = losses.copy(), norms.copy()
probs_test, _, _ = forward(x_test.T, params, activation='relu')
print(f"ReLU Test accuracy: {accuracy(probs_test, y_test):.4f}")


# SGD + Sigmoid

params = init_params(layer_sizes, activation='sigmoid')
losses, norms = [], []

for count in range(1, 401):
    idx  = np.random.permutation(len(x_train))[:batch_size]
    probs, zc, ac = forward(x_train[idx].T, params, activation='sigmoid')
    grads = backward(probs, y_train[idx], params, zc, ac, activation='sigmoid')
    norms.append(grad_norm(grads))
    params = gradient_descent(params, grads, learning_rate=0.1)
    probs, zc, ac = forward(x_train[idx].T, params, activation='sigmoid')
    losses.append(neg_log_loss(probs, y_train[idx]))

sgd_sigmoid_losses, sgd_sigmoid_grad_norms = losses.copy(), norms.copy()
probs_test, _, _ = forward(x_test.T, params, activation='sigmoid')
print(f"Sigmoid Test accuracy: {accuracy(probs_test, y_test):.4f}")


# SGD + Tanh

params = init_params(layer_sizes, activation='tanh')
losses, norms = [], []

for count in range(1, 401):
    idx  = np.random.permutation(len(x_train))[:batch_size]
    probs, zc, ac = forward(x_train[idx].T, params, activation='tanh')
    grads = backward(probs, y_train[idx], params, zc, ac, activation='tanh')
    norms.append(grad_norm(grads))
    params = gradient_descent(params, grads, learning_rate=0.1)
    probs, zc, ac = forward(x_train[idx].T, params, activation='tanh')
    losses.append(neg_log_loss(probs, y_train[idx]))

sgd_tanh_losses, sgd_tanh_grad_norms = losses.copy(), norms.copy()
probs_test, _, _ = forward(x_test.T, params, activation='tanh')
print(f"Tanh Test accuracy: {accuracy(probs_test, y_test):.4f}")


# Plots


# --- Optimizer comparison (400 iterations, SGD sliced to 400) ---
plt.figure()
plt.plot(gd_losses,         label='GD')
plt.plot(sgd_losses_400,    label='SGD')
plt.plot(agd_losses,        label='AGD')
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Training Loss Comparison")
plt.legend()
plt.grid(True)
savefig("fig_optimizer_loss.pdf")
plt.show()

plt.figure()
plt.semilogy(gd_grad_norms,         label='GD')
plt.semilogy(sgd_grad_norms_400,    label='SGD')
plt.semilogy(agd_grad_norms,        label='AGD')
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.title("Gradient Norm Comparison")
plt.legend()
plt.grid(True)
savefig("fig_optimizer_gradnorm.pdf")
plt.show()

# Regularization comparison, all 600 iterations
plt.figure()
plt.plot(sgd_losses,   label='SGD (no reg)')
plt.plot(losses_l1,    label='SGD + L1')
plt.plot(losses_l2,    label='SGD + L2')
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("SGD Regularization Comparison")
plt.legend()
plt.grid(True)
savefig("fig_reg_loss.pdf")
plt.show()

plt.figure()
plt.semilogy(sgd_grad_norms,   label='SGD (no reg)')
plt.semilogy(grad_norms_l1,    label='SGD + L1')
plt.semilogy(grad_norms_l2,    label='SGD + L2')
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.title("Gradient Norm - Regularization Comparison")
plt.legend()
plt.grid(True)
savefig("fig_reg_gradnorm.pdf")
plt.show()

#activation comparison
plt.figure()
plt.plot(sgd_relu_losses,    label='SGD ReLU')
plt.plot(sgd_sigmoid_losses, label='SGD sigmoid')
plt.plot(sgd_tanh_losses,    label='SGD tanh')
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("SGD Activation Comparison")
plt.legend()
plt.grid(True)
savefig("fig_activation_loss.pdf")
plt.show()

plt.figure()
plt.semilogy(sgd_relu_grad_norms,    label='SGD ReLU')
plt.semilogy(sgd_sigmoid_grad_norms, label='SGD sigmoid')
plt.semilogy(sgd_tanh_grad_norms,    label='SGD tanh')
plt.xlabel("Iteration")
plt.ylabel("Gradient Norm")
plt.title("Gradient Norm - Activation Comparison")
plt.legend()
plt.grid(True)
savefig("fig_activation_gradnorm.pdf")
plt.show()
