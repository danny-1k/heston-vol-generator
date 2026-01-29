import numpy as np
from numba import njit


@njit
def create_heston_path(S0, v0, mu, kappa, theta, sigma, rho, T, dt, seed=42): 
    """
    Simulates asset price paths under the Heston model.

    Parameters:
        S0: initial asset price
        v0: initial variance
        mu: expected return
        kappa: speed of mean reversion
        theta: long-term variance
        sigma: vol of variance ("vol of vol")
        rho: correlation between price and variance
        T: time horizon (in years)
        dt: time step (e.g., 1/252)
        N_paths: number of Monte Carlo paths

    Returns:
        S: simulated asset price paths
        v: simulated variance paths
    """

    N = int(T/dt)
    s = np.zeros((N+1))
    v = np.zeros((N+1))

    s[0] = S0
    v[0] = v0

    sqrt_dt = dt ** .5

    for t in range(1, N+1):
        z1 = np.random.normal(0, 1)
        z2 = np.random.normal(0, 1)
        dW_v = z1
        dW_s = rho * z1 + np.sqrt(1 - rho ** 2) * z2

        vt = np.maximum(v[t-1], 0)

        v[t] = vt + kappa * (theta - vt) * dt + sigma * np.sqrt(vt) * sqrt_dt * dW_v
        v[t] = np.maximum(v[t], 0) # enforce positivity

        s[t] = s[t-1] * np.exp(
            (mu - 0.5 * vt) * dt + np.sqrt(vt) * sqrt_dt * dW_s
        
    )
        
    return s, v


@njit
def create_heston_paths_batched(S0, v0, mu, kappa, theta, sigma, rho, T, dt, N_paths, seed=42): 
    """
    Simulates multiple Heston paths in parallel.
    
    Returns:
        S: shape (N_paths, N_steps + 1)
    """

    N = int(T / dt)
    S = np.zeros((N_paths, N + 1))
    V = np.zeros((N_paths, N + 1))

    S[:, 0] = S0
    V[:, 0] = v0

    sqrt_dt = np.sqrt(dt)

    for t in range(1, N + 1):
        Z1 = np.random.normal(0, 1, N_paths)
        Z2 = np.random.normal(0, 1, N_paths)

        dW_v = Z1
        dW_s = rho * Z1 + np.sqrt(1 - rho ** 2) * Z2

        V_prev = np.maximum(V[:, t - 1], 0)
        V[:, t] = V_prev + kappa * (theta - V_prev) * dt + sigma * np.sqrt(V_prev) * sqrt_dt * dW_v
        V[:, t] = np.maximum(V[:, t], 0)

        S[:, t] = S[:, t - 1] * np.exp((mu - 0.5 * V_prev) * dt + np.sqrt(V_prev) * sqrt_dt * dW_s)

    return S, V


class Process:
    def __init__(self, S0, v0, mu, kappa, theta, sigma, rho, T, dt):
        self.S0 = S0
        self.v0 = v0
        self.mu = mu
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.T = T
        self.dt = dt

    def __call__(self, n_paths):
        return create_heston_paths_batched(S0=self.S0, v0=self.v0,
                                   mu=self.mu, kappa=self.kappa, theta=self.theta, sigma=self.sigma, rho=self.rho, T=self.T, dt=self.dt, N_paths=n_paths)[0]
    


class GBM:
    def __init__(self, S0=None, mu=None, sigma=None, dt=(1/252)):
        self.S0 = S0
        self.mu = mu
        self.sigma = sigma
        self.dt = dt

    def calibrate(self, data):
        log_returns = np.diff(np.log(data))
        self.mu = log_returns.mean() / self.dt
        self.sigma = log_returns.std() / self.dt
        self.S0 = data.iloc[-1]

    def simulate_paths(self, T=1, num_paths=10_000, seed=None):
        N = int(T / self.dt)
        dW = np.random.normal(0, np.sqrt(self.dt), size=(num_paths, N))
        W = np.cumsum(dW, axis=1)
        time_grid = np.linspace(0, T, N)

        paths = self.S0 * np.exp(
            (self.mu - 0.5 * self.sigma**2) * time_grid + self.sigma * W
        )

        paths = np.concatenate([np.full((num_paths, 1), self.S0), paths], axis=1)

        return paths




if __name__ == "__main__":

    import pandas as pd
    import matplotlib.pyplot as plt

    gbpusd = pd.read_csv("../data/GBPUSD.csv")["Price"]#

    context_len = 6*4*2

    context = gbpusd.iloc[:context_len]

    gbm = GBM()
    gbm.calibrate(data=context)

    paths = gbm.simulate_paths(T=(20/252), num_paths=10_000)

    print("done")

    for i in range(paths.shape[0]):
        plt.plot(paths[i])

    plt.plot(paths.mean(axis=0))
    plt.plot(gbpusd.iloc[context_len - 1:context_len - 1 + 20].to_numpy())

    plt.show()
