import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from matplotlib.animation import FuncAnimation


def simulate_vanilla_call(
    S0=100, K=100, r=0.05, sigma=0.2, T=1, num_paths=1000, num_steps=252
):
    """
    Simulate vanilla call option price using Monte Carlo
    """
    dt = T / num_steps
    S = np.zeros((num_paths, num_steps + 1))
    S[:, 0] = S0

    # Generate paths
    for t in range(num_steps):
        Z = np.random.standard_normal(num_paths)
        S[:, t + 1] = S[:, t] * np.exp(
            (r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
        )

    # Calculate payoffs
    payoffs = np.maximum(S[:, -1] - K, 0)
    price = np.exp(-r * T) * np.mean(payoffs)

    return price, S


def plot_vanilla_paths(S, K=100, price=None):
    """
    Plot simulated price paths for vanilla call option
    """
    plt.figure(figsize=(12, 6))

    # Plot paths
    for i in range(len(S)):
        if S[i, -1] > K:  # ITM paths
            plt.plot(S[i].T, color="green", alpha=0.1)
        else:
            plt.plot(S[i].T, color="yellow", alpha=0.1)

    plt.axhline(y=K, color="yellow", linestyle="--", label="Strike")
    plt.grid(True, alpha=0.3)
    plt.title(
        f"Sample Price Paths (Number of Paths: {len(S)}, Option Price: ${price:.4f})"
    )
    plt.xlabel("Time Steps")
    plt.ylabel("Stock Price")

    # Make legend background transparent
    legend = plt.legend(facecolor="none", edgecolor="none")
    plt.setp(legend.get_texts(), color="white")

    # Set transparent background
    plt.gca().set_facecolor("none")
    plt.gcf().patch.set_alpha(0.0)

    plt.show()


def vanilla_call_widget():
    """
    Create interactive widget for vanilla call option simulation
    """
    style = {"description_width": "initial"}
    layout = widgets.Layout(width="400px")

    paths_slider = widgets.IntSlider(
        value=1000,
        min=10,
        max=10000,
        step=10,
        description="Number of Paths:",
        style=style,
        layout=layout,
    )

    def update(paths):
        price, S = simulate_vanilla_call(num_paths=paths)
        plot_vanilla_paths(S, K=100, price=price)

    return widgets.interactive(update, paths=paths_slider)


# Display the interactive widget
display(vanilla_call_widget())
