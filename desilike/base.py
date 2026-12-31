"""The core of desilike, imported from here: the calculators a pipeline is written as (:mod:`desilike.calculator`), the graph a build
compiles them into (:mod:`desilike.graph`), the posterior (:mod:`desilike.posterior`) and the derivatives of a graph
(:mod:`desilike.differentiation`). A calculator's lifecycle is described in the developer documentation (``docs/dev/calculator.rst``)."""

import jax

jax.config.update('jax_enable_x64', True)

from .parameter import Node, Variable, Parameter, Constraint, VariableCollection
from .distributed import pmap
from .calculator import Calculator, Likelihood, GaussianLikelihood, SumLikelihood, Prior, ComputedParameters, reparameterize, replace, copy, share_params, walk
from .graph import CompiledGraph, get_params, build, explain
from .posterior import MarginalisationGroup, plan_marginalisation, GaussianComponent, ComponentBlock, Posterior
from .differentiation import FDSpec, differentiate, jacfwd, hessian

__all__ = ['Calculator', 'CompiledGraph', 'ComponentBlock', 'ComputedParameters', 'Constraint', 'FDSpec', 'GaussianComponent',
           'GaussianLikelihood', 'Likelihood', 'MarginalisationGroup', 'Node', 'Parameter', 'Posterior', 'Prior', 'SumLikelihood',
           'Variable', 'VariableCollection', 'build', 'copy', 'differentiate', 'explain', 'get_params', 'hessian', 'jacfwd',
           'plan_marginalisation', 'pmap', 'reparameterize', 'replace', 'share_params', 'walk']
