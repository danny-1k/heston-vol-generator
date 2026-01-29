import numpy as np

class MonteCarlo:
    """
    Monte Carlo simulator.

    Parameters:
    - func: Callable accepting `params`, returning a simulation path (array-like).
    - params: Parameters passed to `func`.
    - trials: Number of simulations to run.

    After calling `run()`, results are available in `self.results`.
    """
    def __init__(self, func, params, trials):
        self.func = func
        self.params = params
        self.trials = trials

        self.results = {}


    def run(self, compute_stats=True, seed=None):

        if seed is not None:
            np.random.seed(seed)

        paths = [self.func(self.params) for _ in range(self.trials)]
        paths = np.asarray(paths)

        self.results = {
            "mean": np.mean(paths),
            "std": np.std(paths),
            "paths": paths,
            "mean_path": paths.mean(axis=0),
            "std_paths":paths.std(axis=0),
            "min": np.min(paths),
            "max": np.max(paths),
            "single_value_percentiles": None,
            "time_value_percentiles": None
        }

        if compute_stats:
            self.results["single_value_percentiles"] = {
                "5%": np.percentile(paths, 5),
                "15%": np.percentile(paths, 15),
                "25%": np.percentile(paths, 25),
                "50%": np.percentile(paths, 50),
                "75%": np.percentile(paths, 75),
                "95%": np.percentile(paths, 95)
            }

            self.results["time_value_percentiles"] = {
                "5%": np.percentile(paths, 5, axis=0),
                "15%": np.percentile(paths, 15, axis=0),
                "25%": np.percentile(paths, 25, axis=0),
                "50%": np.percentile(paths, 50, axis=0),
                "75%": np.percentile(paths, 75, axis=0),
                "95%": np.percentile(paths, 95, axis=0)
            }

        return self.results



if __name__ == "__main__":

    import matplotlib.pyplot as plt

    from models import create_heston_path

    mc = MonteCarlo(lambda params: create_heston_path(S0=100, v0=0.4,mu=-0.95,kappa=0.5, theta=.4, sigma=1, rho=-.7, T=(252/252), dt=(1/252))[0], params=None, trials=10000)
    res = mc.run()

    plt.plot(res["time_value_percentiles"]["50%"], label="Median")
    plt.fill_between(
        range(252),
        res["time_value_percentiles"]["5%"],
        res["time_value_percentiles"]["95%"],
        color="lightblue",
        alpha=.5,
        label="90 conf interval"
    )

    plt.show()