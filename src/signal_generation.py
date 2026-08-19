import numpy as np


def generate_sine(t, frequency=5):
    """Generate a clean sine wave."""
    return np.sin(2 * np.pi * frequency * t)


def generate_chirp(t, f0=2, f1=20):
    """Generate a clean linear chirp signal."""
    k = (f1 - f0) / (t[-1] - t[0])
    phase = 2 * np.pi * (f0 * t + 0.5 * k * t**2)
    return np.sin(phase)


def generate_square(t, frequency=5):
    """Generate a clean square wave."""
    return np.sign(np.sin(2 * np.pi * frequency * t))


def generate_composite(t):
    """Generate a composite signal containing multiple frequencies."""
    return (
        0.6 * np.sin(2 * np.pi * 5 * t)
        + 0.3 * np.sin(2 * np.pi * 12 * t)
        + 0.1 * np.sin(2 * np.pi * 20 * t)
    )


def generate_dataset(num_samples=1000, signal_length=1024):
    """Generate synthetic clean 1D signals."""

    dataset = []

    t = np.linspace(0, 1, signal_length)

    for _ in range(num_samples):

        signal_type = np.random.choice(
            ["sine", "chirp", "square", "composite"]
        )

        if signal_type == "sine":
            signal = generate_sine(t)

        elif signal_type == "chirp":
            signal = generate_chirp(t)

        elif signal_type == "square":
            signal = generate_square(t)

        else:
            signal = generate_composite(t)

        dataset.append(signal)

    return np.array(dataset)


if __name__ == "__main__":

    signals = generate_dataset(
        num_samples=1000,
        signal_length=1024
    )

    print("Dataset shape:", signals.shape)
