import os
import numpy as np
from option import Option
from models import Process
from tqdm import tqdm

import matplotlib.pyplot as plt

from utils import visualise_surface, create_vol_surface

from models import create_heston_path, create_heston_paths_batched

from numba import njit


from joblib import Parallel, delayed


# _ = create_heston_path(100.0, 0.04, 0.05, 2.0, 0.04, 0.3, -0.7, 1.0, 1/252)
_ = create_heston_paths_batched(100.0, 0.04, 0.05, 2.0, 0.04, 0.3, -0.7, 1.0, 1/252, 1)

class DataGenerator:
    """
    1. Initialise heston paths
    2. Compute option prices for varying time-frames and strike-prices using monte-carlo
    3. use black-scholes to find implied volatility
    4. Calculate Moneyness (Log (K/S0) 
    5. create surface.


    T => [7/252, 21/252 (weeklies, monthlies)]
    simulation step [1/252]

    K => [50%, 150%] @ 5% intervals
    """

    def __init__(self, N=500000, chunk_size=20000, resolution=10, save_dir="../data/simulated/vol_surfaces"):
        self.N = N
        self.chunk_size = chunk_size

        self.S0 = 100
        self.K = np.arange(50, 151, 5)

        # v0, mu, kappa, theta, sigma, rho

        self.lower_bound = [0.005, 0, 0.5, 0.005, 0.1, -0.95]
        self.upper_bound = [0.1, 0.1, 8, 0.1, 1, 0.95]

        self.resolution = resolution

        self.save_dir = save_dir
    def _sample_heston_params(self, size):
        # v0, theta, sigma log-uniform sampling

        v0 = np.random.uniform(self.lower_bound[0], self.upper_bound[0], (1, size))
        mu = np.random.uniform(self.lower_bound[1], self.upper_bound[1], (1, size))
        kappa = np.random.uniform(self.lower_bound[2], self.upper_bound[2], (1, size))
        theta = np.random.uniform(self.lower_bound[3], self.upper_bound[3], (1, size))
        sigma = np.random.uniform(self.lower_bound[4], self.upper_bound[4], (1, size))
        rho = np.random.uniform(self.lower_bound[5], self.upper_bound[5], (1, size))

        params = np.concat([v0, mu, kappa, theta, sigma, rho], axis=0)
        return params
    

    def _generate_chunk(self, chunk_index, chunk_size):
        X = np.zeros((self.chunk_size, self.resolution, self.resolution))
        Y = np.zeros((self.chunk_size, 6))

        for i in range(chunk_size):
            surface = np.zeros((30, self.K.shape[0])) # Time, Moneyness,  
            params = self._sample_heston_params(1)
            v0, mu, kappa, theta, sigma, rho = params[0], params[1], params[2], params[3], params[4], params[5]
            for t_index, t in enumerate([1, 3, 7, 10, 14, 15, 16, 17, 21, 30]):
                for k_index, k in enumerate(self.K.tolist()):
                    opt = Option(self.S0, k, t/252, call=k>self.S0)
                    price = opt.price_mc(
                        process=Process(
                            S0=self.S0,
                            v0=v0[0],
                            mu=mu[0], 
                            kappa=kappa[0], 
                            theta=theta[0], 
                            sigma=sigma[0], 
                            rho=rho[0],
                            T=t/252, 
                            dt=(1/252)),
                            n_trials=1000
                    )

                    try:
                        if price == 0:
                            # don't bother calculating vol from 0 priced option
                            # use poly to smoothen out and intrapolate from other vols
                            continue
                        else:
                            vol = opt.estimate_implied_volatility(price)
                            surface[t-1][k_index] = vol

                    except Exception as e:
                        continue


            ttm = np.array(range(1, 30+1)) / 252
            moneyness = np.log(self.K/self.S0)
            
            T, M = np.meshgrid(ttm, moneyness, indexing="ij")
            Z_poly, M_grid, T_grid = create_vol_surface(surface, M, T, self.resolution)
            visualise_surface(Z_poly, M_grid, T_grid)

            plt.show()

            X[chunk_index] = Z_poly
            Y[chunk_index] = params[:, 0]

            print(f"On Chunk {chunk_index} Generated {i}", end='\r')


        np.save(os.path.join(self.save_dir, f"X_{chunk_index}.npy"), X)
        np.save(os.path.join(self.save_dir, f"Y_{chunk_index}.npy"), Y)


    def run(self):

        n_chunks = (self.N + self.chunk_size - 1) // self.chunk_size  # ceil division

        # For the last chunk, number of samples may be less than chunk_size
        chunk_sizes = [self.chunk_size] * n_chunks
        last_chunk_remainder = self.N % self.chunk_size
        if last_chunk_remainder != 0:
            chunk_sizes[-1] = last_chunk_remainder


        self._generate_chunk(0, 1)


        # Parallel(n_jobs=8)(
        #     delayed(self._generate_chunk)(chunk_idx, chunk_sizes[chunk_idx]) for chunk_idx in range(n_chunks)
        # )
        



if __name__ == "__main__":
    import cProfile
    dg = DataGenerator(N=1_000_000, chunk_size=1000)

    dg.run()
    # cProfile.run("dg.run()", sort="cumtime")