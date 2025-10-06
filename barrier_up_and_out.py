import ipywidgets as widgets
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import HTML, display
from matplotlib.animation import FuncAnimation


def simulate_barrier_option(
    num_paths=1000,
    S0=100,
    K=100,
    B=120,
    T=1,
    r=0.05,
    v0=0.04,
    kappa=2,
    theta=0.04,
    sigma=0.3,
    rho=-0.7,
):
    """
    Simulate up-and-out barrier option price using Heston model
    """
    dt = 1 / 252  # Daily steps
    N = int(T / dt)

    # Initialize arrays
    S = np.zeros((num_paths, N + 1))
    v = np.zeros((num_paths, N + 1))
    S[:, 0] = S0
    v[:, 0] = v0

    # Generate correlated random numbers
    Z1 = np.random.normal(0, 1, (num_paths, N))
    Z2 = rho * Z1 + np.sqrt(1 - rho**2) * np.random.normal(0, 1, (num_paths, N))

    # Simulate paths
    for t in range(N):
        S[:, t + 1] = S[:, t] * np.exp(
            (r - 0.5 * v[:, t]) * dt + np.sqrt(v[:, t] * dt) * Z1[:, t]
        )
        v[:, t + 1] = np.maximum(
            v[:, t]
            + kappa * (theta - v[:, t]) * dt
            + sigma * np.sqrt(v[:, t] * dt) * Z2[:, t],
            0,
        )

    # Calculate payoff (up-and-out barrier option)
    max_prices = np.maximum.accumulate(S, axis=1)
    barrier_not_hit = max_prices[:, -1] < B
    payoff = np.maximum(S[:, -1] - K, 0) * barrier_not_hit

    # Discount payoff
    price = np.exp(-r * T) * np.mean(payoff)

    return price, S


def plot_barrier_paths(S, B, K, price, num_display=100):
    """
    Plot sample paths with barrier level
    """
    plt.figure(figsize=(12, 6))

    # Get final values and barrier hits
    final_values = S[:, -1]
    max_values = np.maximum.accumulate(S, axis=1)[:, -1]
    barrier_hit = max_values >= B
    itm = final_values > K

    # Plot paths with different colors based on conditions
    for i in range(min(len(S), num_display)):
        if barrier_hit[i]:
            plt.plot(S[i].T, color="red", alpha=0.1)
        elif itm[i]:
            plt.plot(S[i].T, color="green", alpha=1.0)
        else:
            plt.plot(S[i].T, color="yellow", alpha=0.1)

    plt.axhline(y=B, color="r", linestyle="--", label="Barrier")
    plt.axhline(y=K, color="blue", linestyle="--", label="Strike")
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


def barrier_option_widget():
    """
    Create interactive widget for barrier option simulation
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
        price, S = simulate_barrier_option(num_paths=paths)
        plot_barrier_paths(S, B=120, K=100, price=price)

    return widgets.interactive(update, paths=paths_slider)


# Display the interactive widget
display(barrier_option_widget())
