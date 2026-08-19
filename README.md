# Hybrid CNN-RNN Signal Denoising

A lightweight deep-learning framework for real-time 1D signal denoising on resource-constrained embedded platforms.

## 📌 Project Overview

This project develops a hybrid CNN-RNN denoising autoencoder for removing noise from one-dimensional signals while maintaining low computational complexity and low inference latency.

The framework is designed for eventual real-time deployment on embedded hardware.

## 🎯 Objective

The main objective is to develop an efficient signal-denoising model that can:

- Remove noise from corrupted 1D signals
- Preserve important signal characteristics
- Improve signal quality and SNR
- Maintain low RMSE
- Achieve low-latency inference
- Operate efficiently on resource-constrained embedded platforms

## 🔬 Methodology

### 1. Signal Generation
Synthetic 1D signals such as sine, chirp, composite, and square signals are generated as clean reference signals.

### 2. Noise Addition
The clean signals are corrupted using additive white Gaussian noise (AWGN) and mixed-noise conditions across multiple signal-to-noise ratio (SNR) levels.

### 3. Model Design
A lightweight hybrid CNN-RNN denoising autoencoder is developed.

- CNN layers extract local signal features.
- LSTM/GRU layers capture temporal dependencies.
- Residual learning is incorporated to improve reconstruction.

### 4. Training
The model learns to reconstruct clean signals from their noisy versions by minimizing reconstruction error.

### 5. Optimization
The trained model is optimized for reduced computational complexity and memory usage to support embedded deployment.

### 6. Deployment
The optimized model is intended for real-time signal denoising on embedded hardware.

### 7. Evaluation
Performance is evaluated using:

- SNR Improvement
- RMSE
- Inference Latency
- Throughput

The proposed approach will also be compared with conventional signal-denoising techniques.

## 🏗️ Project Pipeline

```text
Clean Signal
     ↓
Noise Addition
     ↓
Noisy Signal
     ↓
Hybrid CNN-RNN
Denoising Autoencoder
     ↓
Denoised Signal
     ↓
Performance Evaluation
     ↓
Embedded Deployment
