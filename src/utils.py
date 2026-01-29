import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression


def create_vol_surface(vols, moneyness, time, resolution):
    """
    Creates a refined and interpolated surface from grid of volatilities.
    """

    T_flat = time.flatten()
    M_flat = moneyness.flatten()
    Z_flat = vols.flatten()

    valid = Z_flat > 0
    T_valid = T_flat[valid]
    M_valid = M_flat[valid]
    Z_valid = Z_flat[valid]

    X = np.column_stack((M_valid, T_valid))  # moneyness and T
    y = Z_valid  # implied volatilities

    poly = PolynomialFeatures(degree=3)
    X_poly = poly.fit_transform(X)
    model = LinearRegression().fit(X_poly, y)

     # Evaluate on mesh grid
    M_lin = np.linspace(min(M_valid), max(M_valid), resolution)
    T_lin = np.linspace(min(T_valid), max(T_valid), resolution)
    M_grid, T_grid = np.meshgrid(M_lin, T_lin)
    X_grid = np.column_stack((M_grid.ravel(), T_grid.ravel()))
    X_grid_poly = poly.transform(X_grid)

    Z_poly = model.predict(X_grid_poly).reshape(M_grid.shape)

    return Z_poly, M_grid, T_grid


def visualise_surface(surface, moneyness, time, return_fig = False):
    # assuming `strikes` is array of moneyness log(K/S0)
    # time is the array representing time-steps (from 1/252, 30/252) for example.
    # surface is implied volatilities

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # ax.plot_surface(M, T, surface, cmap="viridis", linewidth=0)
    ax.plot_surface(moneyness, time, surface, cmap='viridis', linewidth=0)
    ax.set_xlabel('Moneyness (log(K/S₀))')
    ax.set_ylabel('Time to Maturity (Years)')
    ax.set_zlabel('Implied Volatility')
    plt.title("Volatility Surface")

    if return_fig:
        return fig
