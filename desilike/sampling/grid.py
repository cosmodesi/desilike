"""Module implementing a generic grid sampler for low-dimensional problems."""

import numpy as np

from desilike.parameter import ParameterPriorError
from desilike.utils import expand_dict

from .base import StaticSampler


class GridSampler(StaticSampler):
    """A simple grid sampler.

    The weights are the posterior at each grid point. For a non-uniform grid,
    add the logarithm of the cell volumes to ``log_weight``.
    """

    def get_samples(self, grid=11):
        """Get samples on the grid.

        Parameters
        ----------
        grid : dict, int, or numpy.ndarray, optional
            A dictionary giving either the grid size or the grid itself.
            If providing a number, the parameter is evenly within the parameter
            limits. If only a single value is provided instead of a dictionary,
            it is applied to all parameters. Default
            is 11.

        Returns
        -------
        numpy.ndarray of shape (n_samples, n_dim)
            Grid to be evaluated.

        """
        grid = expand_dict(grid, self.varied_params)
        for param in self.likelihood.varied_params:
            if not hasattr(grid[param.name], "__len__"):
                if param.limits is None:
                    raise ParameterPriorError(
                        f"Provide a limit for {param.name}.")
                grid[param.name] = np.linspace(
                    param.limits[0], param.limits[1], grid[param.name])
                self.log_info(f"Grid for {param.name} is {grid[param.name]}.")

        grid = [grid[param] for param in self.varied_params]
        grid = np.meshgrid(*grid, indexing='ij')
        grid = np.column_stack([arr.ravel() for arr in grid])

        return grid
