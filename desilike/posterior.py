"""The posterior: the likelihood, the priors, and the analytic marginalisation of the solved parameters."""

from typing import NamedTuple
from collections import defaultdict

import numpy as np
import jax
import jax.numpy as jnp

from .parameter import Variable, Parameter, Constraint, VariableCollection, _compile_context
from .context import constraint_logpdf
from .calculator import Calculator, GaussianLikelihood, Prior, SumLikelihood
from .graph import CompiledGraph, _build_graph, build, get_params


class MarginalisationGroup(NamedTuple):
    """Solved parameters that must be solved together.

    Two parameters share a group when some component depends on both, so the groups are independent and each is solved on its own.
    :func:`plan_marginalisation` returns the plan, whose ``components`` are the group's :class:`GaussianComponent` (``alpha_idx`` in the
    group's numbering of degrees of freedom). :class:`Posterior` linearises every group's components in one pass, and replaces them by
    :class:`ComponentBlock` (``_replace``).

    Attributes
    ----------
    alpha_names : list of str
        The names of the group's solved parameters.
    alpha_sizes : list of int
        Their numbers of degrees of freedom, one per element.
    alpha_shapes : list of tuple
        Their shapes.
    gaussians : list of GaussianLikelihood
        The likelihood nodes whose theory and data the group's solve reads.
    components : list of GaussianComponent or ComponentBlock
        The group's components.
    stage_i_ids : frozenset of int
        The ids of the nodes depending on none of the group's solved parameters.
    """
    alpha_names: object
    alpha_sizes: object
    alpha_shapes: object
    gaussians: object
    components: object
    stage_i_ids: object


def plan_marginalisation(components, solved_params, stage_i_ids_of):
    """Partition the solved parameters into the groups that must be solved together, and re-index each component against its group.

    Two solved parameters belong together exactly when some Gaussian component depends on both, so a union-find over the components
    gives the groups, and each is then solved on its own. The rest expresses each component's dependence in its group's own numbering of
    degrees of freedom, where a vector parameter contributes one per element. The plan builds no graph and touches no compiled state.

    Parameters
    ----------
    components : list of GaussianComponent
        Only those that depend on a solved parameter, ``alpha_idx`` indexing *solved_params*.
    solved_params : list of Parameter
        The likelihood's solved parameters, in the order ``alpha_idx`` refers to.
    stage_i_ids_of : callable
        ``stage_i_ids_of(names)`` returns the frozenset of the ids of the nodes that do not depend on the parameters *names*, which
        are evaluated once ahead of the linearisation rather than differentiated through.

    Returns
    -------
    list of MarginalisationGroup
    """
    parent = list(range(len(solved_params)))

    def find(param_idx):
        while parent[param_idx] != param_idx:
            parent[param_idx] = parent[parent[param_idx]]
            param_idx = parent[param_idx]
        return param_idx

    def union(param_idx, other_idx):
        root_param, root_other = find(param_idx), find(other_idx)
        if root_param != root_other:
            parent[root_param] = root_other

    for component in components:
        for other_idx in component.alpha_idx[1:]:
            union(component.alpha_idx[0], other_idx)

    # Collect and sort global alpha indices per group root.
    root_globals = defaultdict(set)
    for component in components:
        root_globals[find(component.alpha_idx[0])].update(component.alpha_idx)
    root_sorted = {root: sorted(indices) for root, indices in root_globals.items()}

    # Remap each component's alpha_idx to local (group-relative) indices.
    root_components = defaultdict(list)
    for component in components:
        global_idx = root_sorted[find(component.alpha_idx[0])]
        global_to_local = {global_index: local_index for local_index, global_index in enumerate(global_idx)}
        root_components[find(component.alpha_idx[0])].append(
            component._replace(alpha_idx=[global_to_local[global_index] for global_index in component.alpha_idx]))

    # Each solved parameter has np.prod(shape) degrees of freedom, 1 for a scalar. Modes and priors are not part of the plan: they are
    # read when the posterior is traced, so that `override` changes them.
    sizes = [int(np.prod(param.shape)) if param.shape else 1 for param in solved_params]
    shapes = [param.shape for param in solved_params]

    blocks = []
    for root, global_idx in root_sorted.items():
        group_components = root_components[root]
        alpha_sizes = [sizes[global_index] for global_index in global_idx]

        # The offset of each parameter's degrees of freedom within the group.
        dof_offsets, offset = [], 0
        for global_index in global_idx:
            dof_offsets.append(offset)
            offset += sizes[global_index]

        blocks.append(MarginalisationGroup(
            alpha_names=[solved_params[global_index].name for global_index in global_idx],
            alpha_sizes=alpha_sizes,
            alpha_shapes=[shapes[global_index] for global_index in global_idx],
            gaussians=[component.likelihood for component in group_components],
            # Parameter indices become indices of degrees of freedom, so that a solved parameter of shape (2,) contributes two columns.
            components=[component._replace(alpha_idx=[dof_offsets[local_index] + element_idx for local_index in component.alpha_idx
                                                      for element_idx in range(alpha_sizes[local_index])])
                        for component in group_components],
            stage_i_ids=stage_i_ids_of({solved_params[global_index].name for global_index in global_idx})))
    return blocks


class GaussianComponent(NamedTuple):
    """A Gaussian leaf of the likelihood that depends on solved parameters, with what the analytic marginalisation needs of it.

    ``alpha_idx`` is re-indexed as the plan narrows: solved-parameter indices over the whole likelihood first, then group-local parameter
    indices, then group-local indices of degrees of freedom (a vector parameter contributing one per element). Each step is a
    ``_replace``.

    Attributes
    ----------
    likelihood : GaussianLikelihood
        The leaf.
    precision : array
        Its precision matrix.
    alpha_idx : list of int
        The indices of the solved parameters (or degrees of freedom) it depends on.
    """
    likelihood: object
    precision: object
    alpha_idx: object


class ComponentBlock(NamedTuple):
    """Locates a component in the concatenated theory and data vectors of its group (the data are read at each call, as the theory).

    Attributes
    ----------
    precision : array
        The component's precision matrix.
    dof_idx : list of int
        The group-local indices of the degrees of freedom it depends on.
    offset : int
        Its offset in the concatenated vectors.
    size : int
        Its number of data points.
    """
    precision: object
    dof_idx: object
    offset: int
    size: int


class Posterior(Calculator):
    """The log-posterior, the log-likelihood plus the log-prior, with the solved parameters treated analytically.

    The likelihood's parameters are read off it when a build traces the posterior (``likelihood_params``, ``solved_params``), so a change
    made under the likelihood after the posterior was constructed is seen at the next build.

    The solved parameters (``derived='marg'`` or ``derived='best'``) of Gaussian likelihoods (:class:`GaussianLikelihood`, or a
    :class:`SumLikelihood` holding them) whose theory is linear in them are treated analytically, one independent group at a time.

    - ``derived='marg'`` integrates the parameter out with its prior. The result is the log-evidence up to the constant
      ``+1/2 log|P_alpha|``, which is left out because the prior precision ``P_alpha`` may be 0 (an improper prior); the volume factor
      included is ``-1/2 log|F_eff|``.
    - ``derived='best'`` profiles the parameter out, at its best fit, with no prior required and no volume factor.

    Both may be mixed, and the ``'best'`` block then contributes no volume factor (a Schur complement).

    Its ``__call__`` evaluates the prior first, and an eager call skips the likelihood where the log-prior is ``-inf``.

    Parameters
    ----------
    likelihood : Likelihood
        The likelihood.
    prior : Prior, optional
        The prior, a new :class:`Prior` by default. Each build sets it to the likelihood's parameters.
    """

    # The likelihood's derived parameters are set by `__call__` from the likelihood's graph, which runs the calculators computing them.
    _computes_its_parameters = True

    def __init__(self, likelihood, prior=None):
        # The constructor only declares. Every graph this class needs is built in `__post_init__`, and the parameters are read off the
        # likelihood when the tree is traced (`_dependencies`), so a calculator updated under it after construction is seen at the next
        # build. The likelihood and the prior are private: the pipeline runs them through those graphs, not as nodes.
        self._likelihood_node = likelihood
        self._prior_calculator = Prior() if prior is None else prior
        # These derived outputs are exposed to the pipeline, and __call__ sets their values.
        self.logposterior = Variable(basename='logposterior', value=0., derived=True, latex=r'\ln\mathcal{P}')
        self.logprior = Variable(basename='logprior', value=0., derived=True, latex=r'\ln\Pi')
        self.loglikelihood = Variable(basename='loglikelihood', value=0., derived=True, latex=r'\ln\mathcal{L}')
        # The number of data points (None when the likelihood does not expose it) serves the bookkeeping of the number of degrees of
        # freedom downstream (the profiler, Profiles.to_stats).
        self.ndata = getattr(likelihood, 'ndata', None)

    @property
    def likelihood(self):
        """The likelihood this posterior is over."""
        return self._likelihood_node

    @property
    def likelihood_params(self):
        """The likelihood's parameters, except the solved ones (``derived='marg'`` / ``'best'``), as the tree holds them now."""
        return [param for param in get_params(self._likelihood_node) if not getattr(param, 'solved', False)]

    @property
    def solved_params(self):
        """The likelihood's solved parameters (``derived='marg'`` / ``'best'``), as the tree holds them now."""
        return list(get_params(self._likelihood_node).select(solved=True))

    @property
    def prior_constraints(self):
        """The constraints the prior declares (e.g. w0 + wa < 0), whose values are recorded with the other derived outputs."""
        return [param for param in get_params(self._prior_calculator) if isinstance(param, Constraint)]

    def _dependencies(self):
        # The likelihood's parameters are set by the pipeline before each __call__, and the solved ones carry the best-fit values;
        # read live, there is no list of them to go stale when a calculator under the likelihood is updated.
        params = get_params(self._likelihood_node)
        prior_constraints = [param for param in get_params(self._prior_calculator) if isinstance(param, Constraint)]
        # The values given to the build over it (`build(posterior, derived=...)`) are evaluated in its likelihood's graph, and handed to it
        # while that build runs.
        owner, handed = getattr(_compile_context, 'derived_values', None) or (None, [])
        derived_values = [derived_value.param for derived_value in handed] if owner is self else []
        return [prior_constraints, [param for param in params if not getattr(param, 'solved', False)],
                list(params.select(solved=True)), derived_values] + [value for name, value in self.__dict__.items() if not name.startswith('_')]

    def __post_init__(self, likelihood, prior=None):
        likelihood, prior = self._likelihood_node, self._prior_calculator
        # There is one build, and every CompiledGraph below (self._likelihood, the logpdf pipes of the components depending on no solved
        # parameter, the group theory pipes) is a view over its context. Views share one claim on the nodes, where a second build would
        # supersede the first and leave it stale.
        # The values given to the build over it (`derived=`) run in the likelihood's graph, after the likelihood, at the same point.
        owner, handed = getattr(_compile_context, 'derived_values', None) or (None, [])
        derived_values = handed if owner is self else []
        likelihood_ctx = _build_graph(likelihood, derived=derived_values)
        self._likelihood = CompiledGraph(likelihood, likelihood_ctx)
        self._solved_params = self._likelihood.params.select(solved=True)
        # The constraints the likelihood's calculators declare come back with the other derived outputs, and enter the log-posterior per
        # the active constraint settings.
        self._constraints = [param for param in self._likelihood._derived_params if isinstance(param, Constraint)]

        def transitive_param_names(node):
            # The names of the parameters the sub-graph of *node* transitively depends on, in the likelihood's graph.
            visited_ids = set()
            stack = [node]
            param_names = set()
            while stack:
                current = stack.pop()
                current_id = id(current)
                if current_id in visited_ids:
                    continue
                visited_ids.add(current_id)
                for param in self._likelihood._node_var_deps.get(current_id, []):
                    param_names.add(param.name)
                stack.extend(self._likelihood._node_calc_deps.get(current_id, []))
            return param_names

        if self._solved_params:

            def split_components(node):
                # The Gaussian and non-Gaussian leaves of a (Sum)Likelihood tree.
                if isinstance(node, SumLikelihood):
                    gaussians, non_gaussians = [], []
                    for component in node.likelihoods:
                        component_gaussians, component_non_gaussians = split_components(component)
                        gaussians.extend(component_gaussians)
                        non_gaussians.extend(component_non_gaussians)
                    return gaussians, non_gaussians
                if isinstance(node, GaussianLikelihood):
                    return [node], []
                return [], [node]

            gaussians, non_gaussians = split_components(likelihood)
            if not gaussians:
                raise ValueError(
                    'Analytic marginalization requires at least one GaussianLikelihood '
                    '(or a SumLikelihood containing one) whose theory depends on the '
                    'solved parameters.'
                )

            # The components depending on no solved parameter add their own logpdf, at the data they hold at the call: the non-Gaussian
            # ones, which must not depend on one, and the Gaussian ones that do not. They run in one view, so that what they share (the
            # cosmology) runs once, over the one context rather than a fresh build, which would reconfigure its nodes under
            # `self._likelihood`. The view runs the components and what they depend on (its `.params` are theirs). `output` makes its value
            # the sum of their logpdf, not that of the context root.
            alpha_names_set = {param.name for param in self._solved_params}
            unsolved = []
            for component in non_gaussians:
                bad = alpha_names_set & transitive_param_names(component)
                if bad:
                    raise ValueError(
                        f'Non-Gaussian likelihood component depends on solved '
                        f'parameter(s) {sorted(bad)!r}; analytic marginalization '
                        f'requires that such components are GaussianLikelihood.'
                    )
                unsolved.append(component)

            # Each Gaussian component depending on solved parameters gets a record, found by a sub-graph walk over self._likelihood
            # without another build; the group pipes evaluate them.
            components = []
            for gaussian in gaussians:
                component_param_names = transitive_param_names(gaussian)
                alpha_idx = [param_idx for param_idx, param in enumerate(self._solved_params) if param.name in component_param_names]
                if alpha_idx:
                    components.append(GaussianComponent(gaussian, gaussian.precision, alpha_idx))
                else:
                    unsolved.append(gaussian)
            self._unsolved_components = [CompiledGraph(unsolved, likelihood_ctx, output=lambda: sum(component.logpdf for component in unsolved))] if unsolved else []

            # The nodes of a group split in two stages. Its stage i holds the nodes depending on none of its solved parameters
            # (transitively), and its stage ii the rest. Both are read off self._likelihood's _node_var_deps / _node_calc_deps, which
            # every view over its context shares.
            def stage_i_ids_of(group_alpha_names_set):
                alpha_dep_ids = set()
                for pipe_node in self._likelihood.nodes:
                    direct_alpha = {param.name for param in self._likelihood._node_var_deps[id(pipe_node)]} & group_alpha_names_set
                    transitive_alpha = {id(dep) for dep in self._likelihood._node_calc_deps[id(pipe_node)]} & alpha_dep_ids
                    if direct_alpha or transitive_alpha:
                        alpha_dep_ids.add(id(pipe_node))
                return frozenset(id(pipe_node) for pipe_node in self._likelihood.nodes if id(pipe_node) not in alpha_dep_ids)

            # The plan says which solved parameters are solved together, and where each component sits in its group. It is computed
            # before a single pipe is built.
            planned_groups = plan_marginalisation(components, list(self._solved_params), stage_i_ids_of)

            # Each component's block says where its theory, data and Jacobian rows sit in its group's concatenation.
            self._groups = []
            for group in planned_groups:
                blocks, data_offset = [], 0
                for component in group.components:
                    blocks.append(ComponentBlock(component.precision, component.alpha_idx, data_offset, component.likelihood.ndata))
                    data_offset += component.likelihood.ndata
                self._groups.append(group._replace(components=blocks))

            # One linearisation gives every group's theory and Jacobian, over a view of every group's components (see `__call__`). The
            # nodes that are stage i in every group (the cosmology, and in a multi-tracer fit the templates and pts of every tracer) run
            # once per call ahead of it, in a pre-pass over the likelihood's view, and are injected: they are not differentiated through,
            # and an external one among them (CAMB) runs once per point for all the views, which share its cache
            # (`_CompileContext.external_caches`). The rest (the tracer spectra and what follows them) is traced once for all the groups,
            # where a calculator that snap batches across tracers meets its other members.
            self._merged, self._global_stage_i = None, None
            if planned_groups:
                global_stage_i_ids = frozenset.intersection(*[group.stage_i_ids for group in planned_groups])
                # The view outputs each group's theory and data as its components hold them in this run (a data Variable overridden by
                # name, or the data an ObservablesGaussianLikelihood concatenates at each call from its observables' Variables), every
                # group's theory first, then every group's data.
                group_gaussians = [list(group.gaussians) for group in planned_groups]
                merged_pipe = CompiledGraph([gaussian for gaussians in group_gaussians for gaussian in gaussians], likelihood_ctx,
                                            output=lambda: tuple(zip(*[tuple(jnp.concatenate([jnp.ravel(jnp.asarray(getattr(gaussian, name))) for gaussian in gaussians])
                                                                             for name in ['flattheory', 'flatdata']) for gaussians in group_gaussians])))
                global_nodes = tuple(pipe_node for pipe_node in merged_pipe.nodes if id(pipe_node) in global_stage_i_ids)
                self._merged = (merged_pipe, global_nodes)
                if global_nodes:
                    # The pre-pass runs every one of them, in the likelihood's order, not only the sub-graph the last reaches: an earlier
                    # branch (e.g. pt_LRG / pt_ELG in a 3-tracer pipeline) would otherwise keep stale build-time values.
                    needed_ids = {id(pipe_node) for pipe_node in global_nodes}
                    self._global_stage_i = ([pipe_node for pipe_node in self._likelihood.nodes if id(pipe_node) in needed_ids],
                                            frozenset(id(pipe_node) for pipe_node in self._likelihood.nodes if id(pipe_node) not in needed_ids))

            # The derived values at the solved values come from the runs above, not from another run of the whole likelihood: an output
            # of a global stage-i node from the pre-pass (it depends on no solved parameter), one written in a component depending on no
            # solved parameter from that component's view, and only the others from a view over the calculators writing them, run at the
            # solved values with the global stage-i outputs injected. Each value is taken from the calculator writing it (the build's
            # `CompiledGraph._writers`, decided by `_trace_graph`).
            writers = dict(self._likelihood._writers)
            global_ids = {id(pipe_node) for pipe_node in self._global_stage_i[0]} if self._global_stage_i is not None else set()
            # The global stage-i nodes injected in the view of the components depending on no solved parameter: none if the view then runs an
            # external node, which the graph's own call differentiates.
            self._unsolved_global = []
            for pipe in self._unsolved_components:
                external = any(pipe_node._is_external for pipe_node in pipe.nodes if id(pipe_node) not in global_ids)
                self._unsolved_global.append(() if external else tuple(pipe_node for pipe_node in pipe.nodes if id(pipe_node) in global_ids))
            view_ids = [{id(pipe_node) for pipe_node in pipe.nodes} for pipe in self._unsolved_components]
            names = [param.name for param in self._likelihood._derived_params if param.name not in alpha_names_set]
            self._derived_from_global, self._derived_from_views, rest = [], [[] for pipe in self._unsolved_components], []
            # A derived parameter no calculator writes keeps its value, as in a run of the whole likelihood.
            self._derived_unwritten = [name for name in names if name not in writers]
            for name in names:
                if name not in writers:
                    continue
                writer_id = id(writers[name])
                view_idx = next((view_idx for view_idx, ids in enumerate(view_ids) if writer_id in ids), None)
                if writer_id in global_ids:
                    self._derived_from_global.append(name)
                elif view_idx is not None:
                    self._derived_from_views[view_idx].append(name)
                else:
                    rest.append(name)
            self._derived_rest = None
            if rest:
                rest_pipe = CompiledGraph(list({id(writers[name]): writers[name] for name in rest}.values()), likelihood_ctx, output=lambda: ())
                rest_global = tuple(pipe_node for pipe_node in rest_pipe.nodes if id(pipe_node) in global_ids)
                # The global stage-i outputs are injected only if every node the view then runs is a JAX one, since the graph's own call
                # differentiates an external node.
                if any(pipe_node._is_external for pipe_node in rest_pipe.nodes if id(pipe_node) not in global_ids):
                    rest_global = ()
                self._derived_rest = (rest_pipe, rest_global, rest)

        likelihood_params = get_params(likelihood)
        likelihood_params = likelihood_params.select(solved=False) if self._solved_params else likelihood_params
        # A parameter computed in the likelihood's graph (an output of the calculator holding it, as sigma8, `derived=True`; one written by
        # a calculator, `derived=calculator`; an expression) is left out of the prior's graph, which runs before the likelihood's and
        # would read the value of the previous point: the prior it keeps or is given, if any (`update(prior=...)`, `override`), is
        # evaluated at its computed value after the likelihood's graph.
        computed = [param for param in likelihood_params if param.derived is True or param._dependencies()]
        computed += [derived_value.param for derived_value in derived_values]
        self._computed_priors = [param for param in computed if isinstance(param, Parameter)]

        def reads(node):
            # The names of the parameters *node* reads (its own for a Variable), through what it depends on in the likelihood's graph.
            if not isinstance(node, Variable):
                return transitive_param_names(node)
            owner = self._likelihood._writers.get(node.name, None)  # the calculator writing it, if one computes it
            return {node.name}.union(*[reads(dep) for dep in node._dependencies() + ([owner] if owner is not None else [])])

        solved_names = {param.name for param in self._solved_params}
        for param in self._computed_priors:
            from_solved = sorted(reads(param) & solved_names)
            if from_solved and (param.prior.is_proper() or param.prior.is_limited()):
                raise ValueError(f"{param.name} keeps a prior and is computed from {from_solved}, solved analytically: the solve reads "
                                 f"the solved parameters' own priors only")
        prior.update(VariableCollection([param for param in likelihood_params if not param._dependencies()]))
        prior_params = list(get_params(prior))
        self._prior = build(prior, output=lambda: (prior.logpdf, [param.value for param in prior_params]))
        self._prior_param_names = [param.name for param in prior_params]
        self._prior_constraints = [param for param in prior_params if isinstance(param, Constraint)]

    def __call__(self):

        def restrict(params, graph):
            # This returns the subset of *params* that *graph* has. The prior's graph and the likelihood's are handed a superset of their
            # parameters, which this filters; a graph itself rejects the names it does not have (`CompiledGraph._check_names`), so that
            # a typo is caught.
            return {name: value for name, value in params.items() if name in graph.params}

        # The solved parameters are reset to zero, so that the solve always starts from a neutral linearisation point. The
        # Schur-complement formula is exact for linear theories whatever the starting point, so this has no effect on the log-likelihood,
        # but it prevents numerical drift from a previous best fit left in `_value`. A solved parameter fixed (by `override`) stays at its
        # value, and is left out of the solve.
        for solved_param in self._solved_params:
            if not solved_param.fixed:
                solved_param._value = jnp.zeros(solved_param.shape) if solved_param.shape else jnp.zeros(())
        params = {param.name: param.value for param in self._likelihood.params}
        logprior, prior_param_values = self._prior(restrict(params, self._prior))
        prior_outputs = dict(zip(self._prior_param_names, prior_param_values))
        # The prior's own outputs (its constraints) are added. The parameters it shares with the likelihood keep their values, which a
        # traced prior graph would hand back as JVP tracers (of zero tangent), reaching the callbacks of external calculators.
        params = {**prior_outputs, **params}
        is_tracing = isinstance(logprior, jax.core.Tracer)
        if is_tracing or not bool(jnp.isneginf(logprior)):
            if self._solved_params:
                # The solved parameters are profiled or marginalised, one independent group at a time.
                loglik = jnp.zeros(())
                solved_values = {}
                inner_derived = {name: params[name] for name in self._derived_unwritten}

                # The stage-i nodes every group shares are computed once, ahead (see `_global_stage_i` in __post_init__).
                global_leaves = {}
                if self._global_stage_i is not None:
                    global_nodes, global_skip_ids = self._global_stage_i
                    global_params = {param.name: jnp.asarray(params[param.name]) for param in self._likelihood.params}
                    likelihood = self._likelihood
                    # Each node's block of an injection is its tree_flatten leaves, then the values of the outputs it sets on the Variables
                    # it holds (as sigma8), which a calculator downstream may read.
                    leaves, global_derived, _ = likelihood._run_graph(
                        global_params, skip_ids=global_skip_ids,
                        output_override=lambda: tuple(
                            tuple(jax.tree_util.tree_leaves(node.tree_flatten()[0]))
                            + tuple(param._value for param in likelihood._node_var_deps[id(node)]
                                    if param.derived is True and param._writer is None and likelihood._writers.get(param.name) is node)
                            for node in global_nodes))
                    global_leaves = {id(node): node_leaves for node, node_leaves in zip(global_nodes, leaves)}
                    inner_derived.update({name: global_derived[name] for name in self._derived_from_global})

                # The components depending on no solved parameter add their logpdf, and give the derived values written in them.
                for pipe, pipe_global, names in zip(self._unsolved_components, self._unsolved_global, self._derived_from_views):
                    pipe_params = {param.name: jnp.asarray(params[param.name]) for param in pipe.params}
                    if pipe_global:
                        component_logpdf, component_derived, _ = pipe._run_graph(pipe_params, stage_i_ids=frozenset(id(node) for node in pipe_global),
                                                                                 stage_i_flat=tuple(leaf for node in pipe_global for leaf in global_leaves[id(node)]))
                    else:
                        component_logpdf, component_derived = pipe(pipe_params, return_derived=True)
                    loglik = loglik + component_logpdf
                    inner_derived.update({name: component_derived[name] for name in names})

                # One linearisation gives every group's theory, Jacobian rows (solved degrees of freedom x data) and data. The groups are
                # independent (a group's components depend on its own solved parameters only), so one tangent sets the j-th solved degree
                # of freedom of every group at once, and gives back the j-th Jacobian column of each: the number of tangents is the largest
                # number of degrees of freedom of a group, not their sum, and the stage ii of all the groups is traced once.
                merged = []
                if self._merged is not None:
                    merged_pipe, merged_global_nodes = self._merged
                    merged_params = {param.name: jnp.asarray(params[param.name]) for param in merged_pipe.params}
                    group_ndofs = [sum(group.alpha_sizes) for group in self._groups]
                    max_ndof = max(group_ndofs)
                    stage_i_ids = frozenset(id(node) for node in merged_global_nodes)
                    stage_i_flat = tuple(leaf for node in merged_global_nodes for leaf in global_leaves[id(node)])

                    def merged_fn(delta):
                        shifted = dict(merged_params)
                        for group in self._groups:
                            offset = 0
                            for name, size, shape in zip(group.alpha_names, group.alpha_sizes, group.alpha_shapes):
                                shifted[name] = merged_params[name] + delta[offset:offset + size].reshape(shape or ())
                                offset += size
                        if not stage_i_ids:
                            # When nothing is computed ahead (every node depends on a solved parameter), the graph's own call runs, whose
                            # rule differentiates an external node by finite differences.
                            return merged_pipe(shifted)
                        # Only stage ii runs, with the stage-i outputs injected, through `_run_graph`, which bypasses the graph's custom
                        # JVP so that JAX's own forward mode differentiates it.
                        return_val, _, _ = merged_pipe._run_graph(shifted, stage_i_ids=stage_i_ids, stage_i_flat=stage_i_flat)
                        return return_val

                    theories, jvp_fn, data = jax.linearize(merged_fn, jnp.zeros(max_ndof), has_aux=True)
                    columns = jax.vmap(jvp_fn)(jnp.eye(max_ndof))
                    merged = [(theory, column[:ndof], group_data) for theory, column, ndof, group_data in zip(theories, columns, group_ndofs, data)]

                # Each group is then solved on its own, a block of size ndof x ndof.
                for group, (theories_concat, jacobian_rows, data_concat) in zip(self._groups, merged):
                    # The group's number of degrees of freedom sums those of its solved parameters.
                    ndof = sum(group.alpha_sizes)
                    fisher = jnp.zeros((ndof, ndof))
                    linear_term = jnp.zeros(ndof)
                    group_loglik = jnp.zeros(())

                    for block in group.components:
                        data_offset, block_size, precision = block.offset, block.size, block.precision
                        theory = theories_concat[data_offset:data_offset + block_size]
                        # The Jacobian rows are indexed by (degree of freedom, data point); the block's are transposed to (data point,
                        # local degree of freedom).
                        jacobian = jacobian_rows[:, data_offset:data_offset + block_size].T[:, block.dof_idx]
                        residual = data_concat[data_offset:data_offset + block_size] - theory
                        jacobian_precision = jacobian.T @ precision
                        dof_idx = np.array(block.dof_idx)
                        fisher = fisher.at[dof_idx[:, None], dof_idx[None, :]].add(jacobian_precision @ jacobian)
                        linear_term = linear_term.at[dof_idx].add(jacobian_precision @ residual)
                        group_loglik = group_loglik - 0.5 * residual @ (precision @ residual)

                    # The settings of the group's solve are read off its parameters when the posterior is traced, so that `override`
                    # changes them. They are the indices of the free degrees of freedom (a fixed parameter's are left out), those of the
                    # ``derived='best'`` ones among them, and the free ones' prior precision (0 for an improper prior) and center, the same
                    # 1-D prior applying to each element of a vector parameter.
                    free, best, prior_precision, prior_center = [], [], [], []
                    offset = 0
                    for name, size in zip(group.alpha_names, group.alpha_sizes):
                        param = self._solved_params[name]
                        if not param.fixed:
                            std = param.prior.std() if param.prior is not None else None
                            inverse_scale = 1. / std if (std is not None and np.isfinite(std)) else 0.
                            if param.derived == 'best':
                                best += range(len(free), len(free) + size)
                            free += range(offset, offset + size)
                            prior_precision += [inverse_scale ** 2] * size
                            prior_center += [param.prior.center() if param.prior is not None else 0.] * size
                        offset += size
                    free, best = np.array(free, dtype=int), np.array(best, dtype=int)
                    prior_precision, prior_center = jnp.array(prior_precision), jnp.array(prior_center)

                    # The solve runs over the free degrees of freedom only, a fixed one staying at its value, at which the theory was
                    # linearised. The prior precision of every free one is added.
                    fisher = fisher[free[:, None], free[None, :]] + jnp.diag(prior_precision)

                    # With a non-zero prior center μ the right-hand side of the solve gains a P·μ term, and the log-posterior at α₀=0
                    # gains the prior chi2 −½ μᵀP μ.
                    solve_rhs = linear_term[free] + prior_precision * prior_center
                    delta_free = jnp.linalg.solve(fisher, solve_rhs) if free.size else jnp.zeros(0)
                    delta_alpha = jnp.zeros(ndof).at[free].set(delta_free)
                    loglik = loglik + group_loglik - 0.5 * jnp.dot(prior_precision * prior_center, prior_center) + 0.5 * solve_rhs @ delta_free

                    # Store absolute best-fit values (linearisation point α₀=0 + delta).
                    dof_offset = 0
                    for name, size, shape in zip(group.alpha_names, group.alpha_sizes, group.alpha_shapes):
                        chunk = delta_alpha[dof_offset:dof_offset + size]
                        solved_values[name] = jnp.asarray(params[name]) + chunk.reshape(shape or ())
                        dof_offset += size

                    # The volume factor profiles the 'best' block out via the Schur complement, − ½ log|F| + ½ log|F[best, best]| (an
                    # empty best set contributes 0). The 'marg' degrees of freedom's + ½ log|P_marg| is omitted, the prior precision
                    # possibly being 0 (an improper prior), so the evidence is up to that constant.
                    _, logdet_fisher = jnp.linalg.slogdet(fisher)
                    _, logdet_fisher_best = jnp.linalg.slogdet(fisher[best[:, None], best[None, :]])
                    loglik = loglik + 0.5 * (logdet_fisher_best - logdet_fisher)

                # The derived values written downstream of a solved parameter come from their writers only, run at the solved values
                # with the global stage-i outputs injected (see `_derived_rest` in __post_init__).
                if self._derived_rest is not None:
                    rest_pipe, rest_global, names = self._derived_rest
                    rest_params = {param.name: jnp.asarray(solved_values.get(param.name, params[param.name])) for param in rest_pipe.params}
                    if rest_global:
                        _, rest_derived, _ = rest_pipe._run_graph(rest_params, stage_i_ids=frozenset(id(node) for node in rest_global),
                                                                     stage_i_flat=tuple(leaf for node in rest_global for leaf in global_leaves[id(node)]))
                    else:
                        _, rest_derived = rest_pipe(rest_params, return_derived=True)
                    inner_derived.update({name: rest_derived[name] for name in names})

                params = {**params, **solved_values}
                if is_tracing:
                    # The derived values at the solved values come from the runs of the solve (see `_derived_rest` in __post_init__).
                    inner_derived.update({param.name: params[param.name] for param in self._solved_params})
                else:
                    # An eager call leaves every calculator at the point it evaluated, as a graph's eager call does (an observable's
                    # `flattheory` at the solved values, to plot): the solve's linearisation, traced, restores those depending on a
                    # solved parameter. A run of the whole likelihood at the solved values sets them, and gives the derived values.
                    for param in self._solved_params:
                        param.value = solved_values[param.name]
                    _, inner_derived = self._likelihood(restrict(params, self._likelihood), return_derived=True)
            else:
                loglik, inner_derived = self._likelihood(restrict(params, self._likelihood), return_derived=True)
            for param in self._likelihood._derived_params:
                param._value = inner_derived[param.name]
            for constraint in self._prior_constraints:
                constraint._value = prior_outputs[constraint.name]
            # The computed parameters keep their priors, evaluated at their values computed in the likelihood's graph.
            for param in self._computed_priors:
                if param.prior.is_proper() or param.prior.is_limited():
                    logprior = logprior + jnp.sum(param.prior.logpdf(inner_derived[param.name]))
            logpdf = logprior + loglik
            if self._constraints or self._prior_constraints:
                logpdf = logpdf + constraint_logpdf(self._constraints + self._prior_constraints, {**prior_outputs, **inner_derived})
            self.logpdf = jnp.where(jnp.isnan(logpdf), -jnp.inf, logpdf)
        else:
            loglik = jnp.full((), -jnp.inf)
            self.logpdf = jnp.full((), -jnp.inf)
        # Expose derived outputs (captured by the pipeline as derived params).
        self.loglikelihood.value = loglik
        self.logprior.value = logprior
        self.logposterior.value = self.logpdf
        return self.logpdf

    def tree_flatten(self):
        """Return the output ``[logpdf]`` as pytree children, with no static data.

        Returns
        -------
        children : list
        aux : None
        """
        return [self.logpdf], None

    @classmethod
    def tree_unflatten(cls, aux, children):
        """Return an instance carrying the output ``logpdf``.

        Parameters
        ----------
        aux : None
        children : list

        Returns
        -------
        Posterior
        """
        obj = object.__new__(cls)
        obj.logpdf = children[0]
        return obj
