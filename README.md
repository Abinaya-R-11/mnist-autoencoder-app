# MNIST Denoising Autoencoder Web App

live demo: https://mnist-autoencoder-app-gjvjrgfrparqia6rvm3iwh.streamlit.app


An interactive Streamlit web application powered by a trained TensorFlow/Keras Convolutional Denoising Autoencoder on the MNIST grayscale digit dataset (28x28x1).

Users can draw a digit, upload an image, or pick a built-in sample digit, adjust the noise level in real time, and inspect how effectively the autoencoder reconstructs the clean image.

## Features

- Uses a pre-trained Keras convolutional denoising autoencoder (`models/mnist_autoencoder.keras`)
- Three input modes: Draw Digit canvas, Upload Image (with grayscale and invert toggle), and Sample Digits (0-9)
- Live noise level slider (0% to 100%) with Gaussian, Salt and Pepper, or combined noise options
- Side-by-side visual comparison: Clean Original, Noisy Input, Denoised Output, and Residual Error Heatmap
- Live quantitative metrics: Noise Reduction (%), MSE, MAE, PSNR (dB), and Inference Latency (ms)
- Downloadable PNG output for the denoised digit

## Model Overview

- Task: Self-supervised image denoising (Noisy 28x28x1 -> Clean 28x28x1)
- Framework: TensorFlow / Keras (CPU inference)
- Normalization: Grayscale float32 scaled to [0, 1]
- Architecture: Symmetric Convolutional Autoencoder (Encoder -> Bottleneck -> Decoder)
- Output Activation: Sigmoid
- Loss Function: Mean Squared Error (MSE)

## Project Structure

mnist-autoencoder-app/
|-- app.py
|-- src/
|   |-- model_loader.py
|   |-- preprocessing.py
|   |-- metrics.py
|   |-- ui_styles.py
|-- models/
|   |-- mnist_autoencoder.keras
|-- assets/
|-- .streamlit/
|   |-- config.toml
|-- AutoEncoders_Task_Submission.ipynb
|-- requirements.txt
|-- README.md

## Run Locally

1. Clone this repository:
   git clone https://github.com/<your-username>/mnist-denoising-autoencoder-app.git
   cd mnist-denoising-autoencoder-app

2. Install dependencies:
   pip install -r requirements.txt

3. Start the web app:
   streamlit run app.py

## Deployment

Deployed for free using Streamlit Community Cloud directly from this GitHub repository with `app.py` as the entry point and `tensorflow-cpu` for lightweight CPU inference.

## Tech Stack

- Python
- TensorFlow / Keras (CPU)
- Streamlit
- NumPy
- Pillow
- Matplotlib
