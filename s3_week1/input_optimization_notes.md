# Input Optimization (Feature Visualization / DeepDream)

## Core Idea

Normally, training a neural network holds the **input image fixed** and uses backpropagation + gradient descent to update the **weights** $W, b$ so the loss drops:

$$W \leftarrow W - \alpha \frac{\partial L}{\partial W}$$

In this experiment we **flipped the roles**:

1. Train a digit classifier on MNIST as usual.
2. **Freeze all weights and biases** ($W, b$ never change).
3. Start with a random noise image $x$ (shape $28 \times 28$, values in $[0, 0.2]$).
4. Set a target class $c \in \{0, \dots, 9\}$ and compute the loss.
5. Backpropagate the gradient all the way back to the **input pixels** $\frac{\partial L}{\partial x}$, and update only the image:

$$x \leftarrow \operatorname{clip}\!\left(x - \alpha \frac{\partial L}{\partial x},\; 0,\; 1\right)$$

Repeating this a few hundred times sculpts the noise into an input that makes the frozen network output near `1.0` for the target digit. This technique is known as **activation maximization** (the core idea behind **DeepDream** and neural network feature visualization).

## Why the Results Look Different (MLP vs. CNN)

- **MLP (`[784, 128, 64, 10]`, ReLU + Softmax, 97.83% test accuracy):**  
  An MLP flattens the image and treats every pixel independently. It only needs tiny, targeted pixel nudges to hit `~0.9999` confidence, so the raw images stay faint and grainy while the **Delta** heatmaps (`red = +`, `blue = -`) reveal the shortcut features (a ring for `0`, a bottom bowl for `6`, a center crossing for `8`, etc.).
- **CNN (2 conv layers + pooling + dense, 98.68% test accuracy):**  
  Convolutional filters slide across small `3×3` neighborhoods, so the gradients naturally favor connected edges and curves rather than isolated dots.
- **Why smoothing helps:**  
  Pure optimization exploits high-frequency noise (adversarial patterns). Adding **total variation (TV)** smoothness, **L2 decay**, and periodic **Gaussian blur**—and maximizing the target logit directly so gradients don't vanish near $P \approx 1$—produces much cleaner, thicker digit shapes.

## Why Random Noise Doesn't Give `0.1` for Every Digit

A classifier trained only on digits `0–9` has no "unknown / noise" class. It only learns boundaries separating digits from each other, so random noise still falls confidently into some digit's region (often `8`, because scattered bright pixels overlap center and loop features). Softmax forces the 10 outputs to sum to `1.0`, unlike independent sigmoids, but it still does not make out-of-distribution inputs uniform.

## Generated Grids

### 1. Frozen-Weight MLP (Digits 0–9: Grayscale & Pixel Change)

![Frozen-weight MLP input optimization grid for digits 0-9](mlp_digits_grid.png)

### 2. Frozen-Weight CNN (Digits 0–9: Raw vs. Smoothed)

![Frozen-weight CNN input optimization grid for digits 0-9](cnn_digits_grid.png)
