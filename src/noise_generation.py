"""
Noise Generation Module
Hybrid CNN-RNN Signal Denoising Project

Generates noisy 1D signals by adding:
1. AWGN noise
2. Mixed noise

at multiple SNR levels.

Output:
    data/noisy_dataset.npz

The dataset contains:
    clean  -> original clean signals
    noisy  -> corrupted signals
    snr    -> SNR level used for each sample
"""

import os
import numpy as np


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

SAMPLE_RATE = 1000
SIGNAL_LENGTH = 1000

NUM_SAMPLES = 2000

SNR_LEVELS = [-10, -5, 0, 5, 10, 15, 20]

OUTPUT_DIR = "data"


# ---------------------------------------------------------
# Signal Generation
# ---------------------------------------------------------

def generate_clean_signal(signal_type, t):
    """
    Generate one clean synthetic 1D signal.
    """

    if signal_type == "sine":
        frequency = np.random.uniform(2, 20)
        return np.sin(2 * np.pi * frequency * t)

    elif signal_type == "chirp":
        f0 = np.random.uniform(2, 10)
        f1 = np.random.uniform(20, 50)

        phase = 2 * np.pi * (
            f0 * t + ((f1 - f0) / 2) * t ** 2
        )

        return np.sin(phase)

    elif signal_type == "composite":
        f1 = np.random.uniform(3, 10)
        f2 = np.random.uniform(15, 30)

        return (
            0.6 * np.sin(2 * np.pi * f1 * t)
            + 0.3 * np.sin(2 * np.pi * f2 * t)
        )

    elif signal_type == "square":
        frequency = np.random.uniform(2, 10)

        return np.sign(
            np.sin(2 * np.pi * frequency * t)
        )

    else:
        raise ValueError("Unknown signal type")


# ---------------------------------------------------------
# AWGN Noise
# ---------------------------------------------------------

def add_awgn(signal, snr_db):
    """
    Add Additive White Gaussian Noise (AWGN)
    to a signal at the specified SNR.
    """

    signal_power = np.mean(signal ** 2)

    snr_linear = 10 ** (snr_db / 10)

    noise_power = signal_power / snr_linear

    noise = np.random.normal(
        0,
        np.sqrt(noise_power),
        size=signal.shape
    )

    return signal + noise


# ---------------------------------------------------------
# Mixed Noise
# ---------------------------------------------------------

def add_mixed_noise(signal, snr_db):
    """
    Add a mixture of:
        - Gaussian noise
        - Impulsive noise
        - Low-frequency interference
    """

    signal_power = np.mean(signal ** 2)

    snr_linear = 10 ** (snr_db / 10)

    total_noise_power = signal_power / snr_linear

    # Gaussian component
    gaussian_power = 0.6 * total_noise_power

    gaussian_noise = np.random.normal(
        0,
        np.sqrt(gaussian_power),
        size=signal.shape
    )

    # Impulsive component
    impulsive_power = 0.25 * total_noise_power

    impulse_noise = np.zeros_like(signal)

    num_impulses = max(1, len(signal) // 100)

    impulse_indices = np.random.choice(
        len(signal),
        num_impulses,
        replace=False
    )

    impulse_noise[impulse_indices] = np.random.normal(
        0,
        np.sqrt(impulsive_power),
        num_impulses
    )

    # Low-frequency interference
    interference_power = 0.15 * total_noise_power

    frequency = np.random.uniform(0.5, 3.0)

    interference = (
        np.sqrt(2 * interference_power)
        * np.sin(
            2 * np.pi * frequency *
            np.arange(len(signal)) / SAMPLE_RATE
        )
    )

    mixed_noise = (
        gaussian_noise
        + impulse_noise
        + interference
    )

    return signal + mixed_noise


# ---------------------------------------------------------
# Dataset Generation
# ---------------------------------------------------------

def generate_dataset():

    signal_types = [
        "sine",
        "chirp",
        "composite",
        "square"
    ]

    t = np.arange(SIGNAL_LENGTH) / SAMPLE_RATE

    clean_signals = []
    noisy_signals = []
    snr_values = []

    samples_per_type = NUM_SAMPLES // len(signal_types)

    print("Generating dataset...")
    print("--------------------------------")

    for signal_type in signal_types:

        print(f"Generating {signal_type} signals...")

        for _ in range(samples_per_type):

            # Generate clean signal
            clean = generate_clean_signal(
                signal_type,
                t
            )

            # Normalize
            clean = clean / (
                np.max(np.abs(clean)) + 1e-8
            )

            # Select SNR
            snr_db = np.random.choice(SNR_LEVELS)

            # Randomly choose noise type
            if np.random.rand() < 0.7:
                noisy = add_awgn(
                    clean,
                    snr_db
                )
            else:
                noisy = add_mixed_noise(
                    clean,
                    snr_db
                )

            clean_signals.append(clean)
            noisy_signals.append(noisy)
            snr_values.append(snr_db)

    clean_signals = np.array(clean_signals)
    noisy_signals = np.array(noisy_signals)
    snr_values = np.array(snr_values)

    # -----------------------------------------------------
    # Save dataset
    # -----------------------------------------------------

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        "noisy_dataset.npz"
    )

    np.savez_compressed(
        output_path,
        clean=clean_signals,
        noisy=noisy_signals,
        snr=snr_values
    )

    print("--------------------------------")
    print("Dataset generation completed!")
    print(f"Clean signals shape : {clean_signals.shape}")
    print(f"Noisy signals shape : {noisy_signals.shape}")
    print(f"SNR values shape    : {snr_values.shape}")
    print(f"Saved to            : {output_path}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

if __name__ == "__main__":
    generate_dataset()
