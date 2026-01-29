import numpy as np
from numpy.polynomial import Polynomial
from models import create_heston_path, Process
from sim import MonteCarlo
from scipy.optimize import brentq
from scipy.stats import norm


import warnings
warnings.filterwarnings("ignore")

r = 0.02

class Option:
    def __init__(self, S, K, T, call=True):
        self.S = S
        self.K = K
        self.T = T
        self.is_call = call

    def price_bs(self,sigma,r=0.02):
        """
        Price option using Black-Scholes Model.
        """

        d1 = (np.log(self.S / self.K) + (r + 0.5 * sigma**2)*self.T) / (sigma * np.sqrt(self.T))
        d2 = d1 - sigma * np.sqrt(self.T)

        if self.is_call:
        # European Call
            return self.S * norm.cdf(d1) - self.K * np.exp(-r * self.T) * norm.cdf(d2)
        else:
        # European Put
            return self.K * np.exp(-r * self.T) * norm.cdf(-d2) - self.S * norm.cdf(-d1)
    
    def price_mc(self, process, n_trials=1000):
        """
        Price option using Monte-carlo simulation.
        """

        # mc = MonteCarlo(lambda x: process(), params=None, trials=n_trials)
        # paths = mc.run(compute_stats=False)["paths"]

        paths = process(n_trials)

        m = paths.shape[1]

        payoffs = self.payoff(paths)

        v = np.zeros_like(payoffs)
        v[-1] = payoffs[-1]

        dt = self.T / m
        discount = np.exp(-r * dt)

        for t in range(m-1)[::-1]:
            pol = Polynomial.fit(paths[:, t], discount * v[:, t+1], 5)
            c = pol(paths[:, t])
            v[:, t] = np.where(payoffs[:, t] > c, payoffs[:, t], discount * v[:, t+1])

        price = discount * np.mean(v[:, 1])
        return price
    
    def estimate_implied_volatility(self, price, initial_guess=.2):

        cost = lambda vol: (self.price_bs(vol) - price)
        res = brentq(cost, 1e-5, 5)

        return res


    def payoff(self, s):
        return np.maximum(s-self.K, 0) if self.is_call else np.maximum(self.K - s, 0)




if __name__ == "__main__":

    option = Option(S=157, K=50, T=252/252, call=True)
    process = Process(S0=157, v0=.4, sigma=.4, rho=-.7, theta=.5, mu=1.282496e-07, kappa=.7, T=(252/252), dt=(1/252))

    price = option.price_mc(process, n_trials=1000)

    print(price)


    print(option.estimate_implied_volatility(price))