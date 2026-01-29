import streamlit as st
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from model import load_net

net = load_net()

mu_range = (0., 0.1)
v0_range = (0.005, 0.1)
kappa_range = (0.5, 8.)
sigma_range = (0.1, 1.)
theta_range = (0.005, 0.1)
rho_range = (-0.95, 0.95)

step = 1e-3

K = np.arange(50, 151, 5)
S0 = 100

moneyness = np.log(K/S0)
moneyness = np.linspace(moneyness.min(), moneyness.max(), 10)
time = np.linspace(1/252, 30/252, 10)

@torch.no_grad()
def get_generator_predictions(mu, v0, kappa, sigma, theta, rho):

    min = torch.Tensor([0.005, 0, 0.5, 0.005, 0.1, -0.95])
    max = torch.Tensor([0.1, 0.1, 8, 0.1, 1, 0.95])

    x = torch.Tensor([v0, mu, kappa, theta, sigma, rho])
    x = (x - min) / (max-min)

    x = x.unsqueeze(0)
    p = net(x).view(10, 10)
    p = p.detach().numpy()

    return p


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
    

st.title("Heston Vol Surface Generator")

col1, col2 = st.columns(2)


mu = col1.slider("mu (Drift of asset price)", mu_range[0], mu_range[1], step=step)
v0 = col1.slider("v0 (Initial variance)", v0_range[0], v0_range[1], step=step)
kappa = col1.slider("kappa (Rate of Mean reversion)", kappa_range[0], kappa_range[1], step=step)
sigma = col1.slider("sigma (Volatility of the variance)", sigma_range[0], sigma_range[1], step=step)
theta = col1.slider("theta (Long-run mean of variance)", theta_range[0], theta_range[1], step=step)
rho = col1.slider("rho (Correlation between asset and variance)", rho_range[0], rho_range[1], step=step)


surface = get_generator_predictions(mu, v0, kappa, sigma, theta, rho)
fig = visualise_surface(surface, moneyness, time, return_fig=True)
col2.pyplot(fig)