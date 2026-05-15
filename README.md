# Perceptron from Scratch

Multilayer perceptron trained on MNIST from scratch in NumPy — no autodiff, no frameworks. Implements backpropagation, GD/SGD/Nesterov acceleration, L1/L2 regularization, and activation function comparison. **Best model reaches 97.4% test accuracy** and was deployed to an Arduino Nano 33 BLE Sense via TFLite.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-only-013243?logo=numpy&logoColor=white)
![No Autograd](https://img.shields.io/badge/autograd-none-critical)
![MNIST](https://img.shields.io/badge/MNIST-97.4%25-success)
![TinyML](https://img.shields.io/badge/TinyML-Arduino%20Nano%2033%20BLE-00979D)

📄 **[Read the paper →](paper/project_paper.pdf)** &nbsp;·&nbsp; 🛠 [Run it](#run-it) &nbsp;·&nbsp; 📊 [Results](#results) &nbsp;·&nbsp; 📡 [TinyML deployment](#tinyml-deployment)

> Course project for **SIE 549: Optimization for Machine Learning**, University of Arizona.
> Authors: Joshua Jacobs, S. David Kyle.

---

![First-layer weight evolution](figures/fig_weight_evolution.png)

*First-layer neurons across 5,000 SGD steps. Each 28×28 patch is a single neuron's weight vector reshaped into image space. They start as He-initialized noise and resolve into edge and stroke detectors as training progresses. Column 4 stays unstructured throughout — a textbook example of the dead-neuron phenomenon in ReLU networks.*

---

## Highlights

- **Backpropagation derived and implemented by hand.** No `torch.autograd`, no `tf.GradientTape`. Chain rule on paper, NumPy on screen.
- **Three optimizers, one architecture.** Full-batch GD, mini-batch SGD (B = 256), and Nesterov AGD with the lookahead update and momentum schedule β<sub>k</sub> = (k − 1)/(k + 2).
- **Vanishing-gradient problem reproduced empirically.** Sigmoid activations collapse a three-hidden-layer MLP to 24.5% accuracy. ReLU under identical conditions reaches 91.5%.
- **Weight visualization** showing neurons evolve from noise into structured stroke/edge detectors over training, and one neuron that never wakes up.
- **Edge deployment.** Best model converted to TensorFlow Lite with INT8 quantization, flashed to an Arduino Nano 33 BLE Sense (Cortex-M4, 256 KB SRAM, 1 MB flash) for on-device inference.

## Architecture

```
Input (784) ─► FC(64) ─► ReLU ─► FC(64) ─► ReLU ─► FC(64) ─► ReLU ─► FC(10) ─► Softmax
```

A four-layer fully connected network. Inputs are 28×28 MNIST images flattened to 784-dim vectors; the output is a 10-class probability distribution over digits 0–9. Weights use He scaling for ReLU layers (Xavier for sigmoid/tanh in the activation study); biases initialize to zero.

<details>
<summary><b>Code conventions (click to expand)</b></summary>

- **Samples are columns**, not rows: `x` has shape `(784, N)`
- `params` is a list of dicts, each with keys `'W'` and `'b'`
- `W` has shape `(fan_out, fan_in)`
- `forward()` and `backward()` both take an `activation` argument
- `gradient_descent()` takes `lambda_`, `reg ∈ {'none', 'l1', 'l2'}`, and `N` (training-set size, used to scale the regularizer)
</details>

## Results

| Configuration                         | Iterations         | Test Accuracy |
| ------------------------------------- | ------------------:| -------------:|
| GD (ReLU, no reg)                     |                400 |         92.4% |
| SGD (ReLU, no reg)                    |                400 |         96.9% |
| AGD (ReLU, no reg)                    | ≈170 *(converged)* |         94.6% |
| SGD + ℓ₁ (λ = 0.001)                  |                600 |         89.6% |
| SGD + ℓ₂ (λ = 0.001)                  |                600 |         91.4% |
| **SGD + ℓ₂ (λ = 0.001), extended**    |          **5,000** |     **97.4%** |
| SGD + ReLU                            |                400 |         91.5% |
| SGD + tanh                            |                400 |         72.9% |
| SGD + sigmoid                         |                400 |         24.5% |

The 5,000-iteration ℓ₂ run was conducted specifically to produce the strongest model for TFLite export; it is not directly comparable to the 400/600-iteration experiments. AGD met its convergence threshold at ~170 iterations and stopped early, so its 94.6% reflects a converged model — not an equal-budget comparison against the other optimizers. The paper discusses these caveats in more detail.

### Optimizer comparison

<table>
<tr>
<td><img src="figures/fig_optimizer_loss.png" alt="Optimizer training loss" /></td>
<td><img src="figures/fig_optimizer_gradnorm.png" alt="Optimizer gradient norm (log scale)" /></td>
</tr>
</table>

AGD's gradient norm drops roughly an order of magnitude faster than GD's, meeting its convergence threshold near iteration 170. Nesterov's *O(1/k²)* rate is a convex guarantee and the MLP loss is nonconvex, so this is empirical acceleration, not a verification of the theorem.

### Regularization study

<table>
<tr>
<td><img src="figures/fig_reg_loss.png" alt="Regularization training loss" /></td>
<td><img src="figures/fig_reg_gradnorm.png" alt="Regularization gradient norm (log scale)" /></td>
</tr>
</table>

At λ = 0.001 over an equal 600-iteration budget, ℓ₂ outperforms ℓ₁ (91.4% vs 89.6%). ℓ₂ also tolerates extended training: pushing the same configuration to 5,000 iterations reaches 97.4% without overfitting — that's the model that gets deployed.

### Activation comparison

<table>
<tr>
<td><img src="figures/fig_activation_loss.png" alt="Activation training loss" /></td>
<td><img src="figures/fig_activation_gradnorm.png" alt="Activation gradient norm (log scale)" /></td>
</tr>
</table>

The sigmoid network's training loss is essentially flat from step 0; its gradient norm sits roughly an order of magnitude below ReLU's the entire run. With three hidden layers, the σ(z)(1−σ(z)) factor multiplies through three times on every backward pass, and the gradient signal reaching the early layers is too small to drive learning. ReLU avoids this because its derivative is 1 for positive inputs and doesn't saturate. Tanh's training loss tracks ReLU's closely but generalization is markedly worse (72.9% vs 91.5%) — a gap the paper attributes to lower effective gradient magnitudes during training.

## Run it

```bash
pip install numpy matplotlib
python main_mnist.py
```

MNIST downloads automatically to `mnist_data/` on first run (~12 MB). All experiments (optimizer comparison, regularization study, activation comparison) run end-to-end. Plots are written to `figures_runs/` — the paper figures in `figures/` are never overwritten.

The trained weights for the headline model (SGD + ℓ₂, 5,000 iterations, 97.4%) are checked in under `saved_params/` as `W0.npy`–`W3.npy` and `b0.npy`–`b3.npy`.

**Dependencies:**
- Training (`main_mnist.py`): `numpy`, `matplotlib`
- TFLite conversion (`device_code.ipynb`): additionally `tensorflow`
- Arduino sketch: Arduino IDE with the [Arduino_TensorFlowLite](https://www.arduino.cc/reference/en/libraries/arduino_tensorflowlite/) library

## TinyML deployment

The best model was converted to TensorFlow Lite with **INT8 quantization** and flashed to an **Arduino Nano 33 BLE Sense** — Cortex-M4 @ 64 MHz, 256 KB SRAM, 1 MB flash. Inference happens entirely on-device: no server, no network, no data leaving the board.

- `device_code.ipynb` — NumPy weights → Keras model → TFLite conversion + quantization
- `arduino/handwritten_digit_recognition.ino` — Arduino sketch that runs inference on-device
- `arduino/test_viewer.py` — host-side utility for inspecting test inputs

The main snag was getting the NumPy weight shapes and dtypes to line up with what the TFLite interpreter expects; once aligned, on-device predictions matched the NumPy training output.

## Repository structure

```
.
├── main_mnist.py              # Training script — pure NumPy
├── device_code.ipynb          # TFLite conversion pipeline
├── biblio.bib                 # Paper bibliography
├── figures/                   # Paper figures (PDF + PNG)
├── saved_params/              # Trained weights for the 97.4% model
│   ├── W0.npy ... W3.npy
│   └── b0.npy ... b3.npy
├── arduino/
│   ├── handwritten_digit_recognition.ino
│   └── test_viewer.py
├── paper/
│   └── project_paper.pdf      # Final paper
└── README.md
```

## Authors

- **Joshua Jacobs** — [joshuajacobs@arizona.edu](mailto:joshuajacobs@arizona.edu)
- **S. David Kyle** — [seldonkyle@arizona.edu](mailto:seldonkyle@arizona.edu)

## Acknowledgments

SIE 549: Optimization for Machine Learning, School of Information Science, University of Arizona.
