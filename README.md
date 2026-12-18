# My AI Journey

My personal log for the Machine Learning Specialization. I use Python notebooks to work through the math and try out the algorithms myself.

## Data and model setup

The notebooks are stored here. The large MNIST and Quick Draw datasets and Quick Draw model binaries are kept locally to keep the repository small.

### MNIST digit classification

From the repository root, download the original Keras MNIST archive used by the notebooks:

```bash
mkdir -p s2_week1/projects/digit_recognizer/data
curl -fL https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz \
  -o s2_week1/projects/digit_recognizer/data/mnist.npz
```

### Quick Draw

The [standalone project](https://github.com/sickboydroid/quick-draw) includes the trained model and a [live browser demo](https://sickboydroid.github.io/quick-draw/). See [the Quick Draw README](s2_week2/quick_draw/README.md) for the exact model downloads, Python dependencies and 64 × 64 dataset preparation commands.

## Learning log

### 12 December 2026

Been learning ML for like a week now. Finished linear regression and half of logistic regression

Today I downloaded and refined my branches semester results and predicted following plot using logistic regression

![Logistic Regression](assets/marks.png)

It was kinda of cool
