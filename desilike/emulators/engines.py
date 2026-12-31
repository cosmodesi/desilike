"""cosmoprimo's emulator engines, with the snap of the calculators deployed from them (see :meth:`desilike.base.Calculator.snap_flatten`).

Each engine says which of its arrays are trained, and may differ between emulators whose deployed calculators run as one snap group
(``snap_flatten`` children), and what else its prediction reads, which must be the same (``snap_flatten`` aux). In a snap group the trained
arrays are traced while the parameters may not be (all fixed): the engines whose prediction picks numpy or JAX from the parameters alone
then evaluate with JAX.

The classes keep cosmoprimo's names, so defining them registers them in cosmoprimo's registry in place of its own: an emulator read back
once :mod:`desilike.emulators` is imported has these engines, a cosmoprimo emulator included, which predicts as before. A
:class:`~desilike.emulators.api.CalculatorEmulator` trains them too (:func:`as_desilike_engine`).
"""

import jax
from jax import numpy as jnp

from cosmoprimo.emulators.tools import engines as cosmoprimo_engines, mlp, polynomial, taylor


class LinearBasisEngine(cosmoprimo_engines.LinearBasisEngine):
    """The snap of an engine predicting ``coefficients @ phi(x)``."""

    def snap_flatten(self):
        """Return the coefficients, and the rest of what prediction reads: the input geometry, the basis family, its multi-indices and domains.

        Returns
        -------
        children : array
            The coefficients.
        aux : dict
            Compared by value.
        """
        return self.coefficients, {**self._geometry_state(), 'basis': self.basis, 'powers': self.powers, 'domains': self.domains}

    def snap_unflatten(self, children):
        """Set the coefficients *children* in place."""
        self.coefficients = children


class ChebyshevEngine(LinearBasisEngine, cosmoprimo_engines.ChebyshevEngine):
    """:class:`~cosmoprimo.emulators.tools.engines.ChebyshevEngine`, with its snap."""


class PolynomialEngine(LinearBasisEngine, polynomial.PolynomialEngine):
    """:class:`~cosmoprimo.emulators.tools.polynomial.PolynomialEngine`, with its snap."""


class TaylorEngine(taylor.TaylorEngine):
    """:class:`~cosmoprimo.emulators.tools.taylor.TaylorEngine`, with its snap."""

    def snap_flatten(self):
        """Return the derivatives, and the rest of what prediction reads: the input geometry, the multi-indices and the expansion centre.

        Returns
        -------
        children : array
            The derivatives.
        aux : dict
            Compared by value.
        """
        return self.derivatives, {**self._geometry_state(), 'powers': self.powers, 'center': self.center}

    def snap_unflatten(self, children):
        """Set the derivatives *children* in place."""
        self.derivatives = children

    def predict(self, values):
        """Return the prediction at *values*, as the base class does, evaluated with JAX when the derivatives are traced."""
        if isinstance(self.derivatives, jax.core.Tracer):
            values = jnp.asarray(values)
        return super().predict(values)


class MLPEngine(mlp.MLPEngine):
    """:class:`~cosmoprimo.emulators.tools.mlp.MLPEngine`, with its snap."""

    def snap_flatten(self):
        """Return the weights and biases of each layer and the output standardisation, and the rest of what prediction reads: the input
        geometry and the activation.

        Returns
        -------
        children : tuple
            ``(layers, output_mean, output_scale)``, *layers* a list of ``(weight, bias)``.
        aux : dict
            Compared by value.
        """
        layers = [(weight, bias) for weight, bias in self.layers]
        return (layers, self._output_mean, self._output_scale), {**self._geometry_state(), 'activation': self.activation}

    def snap_unflatten(self, children):
        """Set the layers and output standardisation *children* in place."""
        layers, self._output_mean, self._output_scale = children
        self.layers = list(layers)

    def predict(self, values):
        """Return the prediction at *values*, as the base class does, evaluated with JAX when the layers are traced."""
        if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves((self.layers, self._output_mean, self._output_scale))):
            values = jnp.asarray(values)
        return super().predict(values)


#: The desilike class of each cosmoprimo engine class.
_DESILIKE_ENGINES = {cosmoprimo_engines.ChebyshevEngine: ChebyshevEngine, polynomial.PolynomialEngine: PolynomialEngine,
                     taylor.TaylorEngine: TaylorEngine, mlp.MLPEngine: MLPEngine}


def as_desilike_engine(engine):
    """Return *engine*, made an instance of the desilike class of its cosmoprimo class, in place; *engine* as it is if of another class.

    Parameters
    ----------
    engine : cosmoprimo.emulators.tools.engines.BaseEngine
        An engine, fitted or not.

    Returns
    -------
    engine : cosmoprimo.emulators.tools.engines.BaseEngine
        The same object.
    """
    cls = _DESILIKE_ENGINES.get(type(engine))
    if cls is not None:
        # the desilike class holds no instance data of its own, so the engine's stands as it is
        engine.__class__ = cls
    return engine
