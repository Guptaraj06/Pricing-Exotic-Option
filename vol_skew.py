import numpy as np
import plotly.graph_objects as go
import plotly.io as pio  # Import plotly.io to save the plot
from plotly.subplots import make_subplots
from scipy.stats import norm

# Heston model parameters
strikes = [90, 95, 100, 105, 110]
maturities = [1 / 12, 3 / 12, 6 / 12, 1, 2]  # in years
maturity_labels = ["1 Month", "3 Months", "6 Months", "1 Year", "2 Years"]
market_vols = np.array(
    [
        [28.0, 24.5, 22.0, 20.5, 19.5],  # 1 month
        [27.5, 24.0, 21.8, 20.3, 19.3],  # 3 months
        [27.0, 23.5, 21.5, 20.0, 19.0],  # 6 months
        [26.5, 23.0, 21.2, 19.8, 18.8],  # 1 year
        [26.0, 22.5, 21.0, 19.5, 18.5],  # 2 years
    ]
)

market_skew = market_vols[0]  # Take first maturity for simplicity
flat_bs_vol = 20.0
bs_skew = [flat_bs_vol] * len(strikes)
kappa = 2.0  # Mean reversion speed
theta = 0.08  # Long-run variance
xi = 1.4  # Vol of vol
rho = -0.7  # Correlation
v0 = (flat_bs_vol / 100) ** 2  # Initial variance
spot = 100.0
# Risk-free rate and time to maturity
r = 0.02
T = 1.0

# Simulation parameters
n_paths = 10000
n_steps = 252  # Daily steps
dt = T / n_steps

# Generate correlated Brownian motions
dW1 = np.random.normal(0, np.sqrt(dt), (n_paths, n_steps))
dW2 = rho * dW1 + np.sqrt(1 - rho**2) * np.random.normal(
    0, np.sqrt(dt), (n_paths, n_steps)
)

# Simulate Heston paths
S = np.zeros((n_paths, n_steps + 1))
v = np.zeros((n_paths, n_steps + 1))
S[:, 0] = spot
v[:, 0] = v0

for t in range(n_steps):
    v[:, t + 1] = np.maximum(
        v[:, t] + kappa * (theta - v[:, t]) * dt + xi * np.sqrt(v[:, t]) * dW2[:, t], 0
    )
    S[:, t + 1] = S[:, t] * np.exp(
        (r - 0.5 * v[:, t]) * dt + np.sqrt(v[:, t]) * dW1[:, t]
    )

# Calculate Heston implied volatilities
heston_vols = []
for K in strikes:
    # Calculate call option prices
    payoffs = np.maximum(S[:, -1] - K, 0)
    heston_price = np.exp(-r * T) * np.mean(payoffs)

    # Find implied vol using Newton-Raphson
    def bs_price(sigma):
        d1 = (np.log(spot / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return spot * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

    def vega(sigma):
        d1 = (np.log(spot / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        return spot * np.sqrt(T) * norm.pdf(d1)

    sigma = flat_bs_vol / 100  # Initial guess
    for _ in range(50):
        diff = bs_price(sigma) - heston_price
        if abs(diff) < 1e-5:
            break
        sigma = sigma - diff / vega(sigma)

    heston_vols.append(sigma * 100)

# Create new figure
fig = go.Figure()

# Add market skew line
fig.add_trace(
    go.Scatter(
        x=strikes,
        y=market_skew,
        name="Market Volatility Skew",
        line=dict(color="#00b3ff", width=3),
    )
)

# Add flat BS skew line
fig.add_trace(
    go.Scatter(
        x=strikes,
        y=[flat_bs_vol] * len(strikes),
        name="Black-Scholes Volatility",
        line=dict(color="#ff9100", width=3, dash="dash"),
    )
)

# Add Heston skew line
fig.add_trace(
    go.Scatter(
        x=strikes,
        y=heston_vols,
        name="Heston Model Skew",
        line=dict(color="#00ff00", width=3, dash="dot"),
    )
)

# Update layout
fig.update_layout(
    title="Market, Black-Scholes, Heston Skew",
    xaxis_title="Strike Price",
    yaxis_title="Implied Volatility (%)",
    width=900,
    height=500,
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    showlegend=True,
    legend=dict(yanchor="top", y=0.95, xanchor="right", x=0.95),
    font=dict(color="white"),
)

# Add grid
fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="darkgray")
fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="darkgray")

fig.show()
