# desilike

## Code Style

- Maximum line length: 200 characters
- Variable names must be explicit: avoid single-letter or cryptic abbreviations.
  Use `param` not `p`, `name` not `n`, `proposal` not `s`, `start` not `s`,
  `nparams` not `n` for a count, `param_copy` not `p2`, etc.
  Index loop variables (`param_idx`, `dim_idx`) are also preferred over bare `i`/`j`.

## Permissions

- Run `pytest` and `python -c` without asking for permission.

## Design Decisions

- Ask when in doubt about any aspect of the implementation, however small.

## Core layout

`desilike/base.py` is where the core is imported from (`from desilike.base import build, Calculator`). It re-exports the public names
of four modules. `calculator.py` holds the tree a pipeline is written as: `Calculator`, the likelihoods, `Prior`, the parameters
computed from others (expressions, `build(derived=)`, `reparameterize`), and walking and editing a tree (`walk`, `replace`, `copy`,
`share_params`, which graphs own its nodes). `graph.py` turns a tree into a function: tracing a build, who writes each derived
parameter, snap, `CompiledGraph`, `build`, `get_params`, running a graph, and `explain`. `posterior.py` holds `Posterior` and the
analytic marginalisation. `differentiation.py` holds `differentiate`, `jacfwd`, `hessian`, and the finite differences of the nodes
evaluated outside JAX. New core code goes in the module of its job, and its public names in base.py's re-exports; other modules import
private names from the module defining them, not from base.py.

## Node / Calculator lifecycle

Every `Node`-derived class (`Variable`, `Parameter`, `Calculator`) follows a strict lifecycle.
`__init__` runs **at construction** (and again at `update()`); `__post_init__` runs **at `build()`**,
in dependency order. Both receive the **same** `*args, **kwargs` (the constructor args, stored in
`_init`). A build runs no constructor: it takes the tree as it stands, sets it up (`__post_init__`)
and traces it. Because all nodes are created in `__init__`, a node's identity is fixed at
construction — which is what makes `replace()` / `share_params()` work and keeps construction cheap
(no heavy setup).

- **`__init__`**: **define and update all nodes here.** Create every Parameter/Variable and
  every Calculator dependency, assigning them as **public** (non-underscore) attributes
  (`self.b1 = Parameter(...)`, `self.pt = pt`, `self.template = template`), and call any
  `dep.update(...)` here too (plus the few scalars/arrays needed to create/update them, e.g.
  `self.k`). `_trace_graph` discovers deps with `calculator._dependencies(node)`, which reads the public attributes,
  scanned for `Node` values (including those nested in lists/tuples/dicts), **before**
  `__post_init__` runs, so every dependency must already exist after `__init__`. A framework class whose
  dependencies are not all held there defines a `_dependencies` method, which the function calls instead (`Posterior` reads its
  likelihood's parameters live); `Calculator` itself has none.
- **`__post_init__`**: **non-node setup only**, run at `build()` in dependency order (a dep's
  `__post_init__` runs before its dependents', so e.g. a theory may read `self.template.k`).
  Put numpy/scalar config (`self._nbar = ...`) and non-`Node` helper objects here
  (e.g. `ProjectToMultipoles`, `SpectrumToCorrelation`, pybird `Common`/`Resum`, cosmoprimo
  fiducial calls). **Must not create Parameters or Calculator deps, or call `update()`** on a node
  of the graph (a build raises if a node is linked to a Calculator after its construction).
  **`__post_init__` may be called more than once** (e.g. when `build()` is re-run with
  different settings). Any quantity derived from a raw input (e.g. a rescaled precision matrix)
  must be re-derived from the original each time: store the raw value under a private name in
  `__init__` (e.g. `self._precision`) and read from it in `__post_init__`, never mutating it.
- **`__call__`**: pure computation using already-defined nodes; must **not** introduce new node
  dependencies. It sets output attributes and may return an array, a tuple of arrays, `None`
  (outputs live in attributes), or `self`; the return value is forwarded as the pipeline output
  when this node is the root. A build runs it once on abstract values (`jax.eval_shape`,
  `graph._build_graph`) to record the structure of the outputs (`ctx.records`), then restores the
  nodes: after a build a calculator holds no outputs until the graph is called. A `__call__` the trace
  cannot run (it needs concrete values: numpy on its inputs, `float()`, writing into an array) is an
  error of the build: such a calculator declares `_is_external = True` (evaluated outside JAX, run for
  real before the trace, its derivatives by finite differences). The build runs the graph eagerly only
  when an external node reads a JAX one (it cannot run before the trace). An external node is handed the
  outputs of its dependencies and of the calculators it reads through them (`self.template.cosmo`), which
  the build records (`recording_reads` in `graph._build_graph`); reading one not upstream of it raises. What the readers of a
  calculator find of it is its setup and its outputs (`tree_unflatten` of `tree_flatten`): what `__call__`
  sets beyond them is dropped after it in a build (`call_keeping_outputs` in `graph._build_graph`), where a reader of it fails.
  `__call__` assigning an attribute set before it that is not an output raises there (the build watches the assignments,
  it compares no values); it changes nothing of its setup in place, which no build sees.
  A provider's `get` of what nothing registered is collected in the pass and answered with a placeholder;
  the build registers all of them and runs the pass again (`graph._build_graph`), so no consumer calls
  `add_requirements` (snap-batched redshifts included: the pass runs each member on its own). Outside a
  trace, `get` of what was not computed registers it and computes the provider again at its last
  parameters (in `PrimordialCosmology.get`, eagerly, also for a provider no graph computes).
  A cosmology takes no `requirements=`; `add_requirements` is for one evaluated on its own.
- **`update(**kwargs)`**: re-initializes the node in-place by calling `__init__` with the merged
  arguments. Allowed at any time. Parameters keep their identity by name: each Variable the
  constructor declares again under the name it declared it with is the same object afterwards (a reference, a
  `share_params` tie stay valid), with the fields set on it by `param.update(...)` outside any
  constructor (the user's settings, a namespace included) kept, and the other fields following the new declaration.
  `copy()` matches its clones the same way. `param.update(namespace=...)` replaces the namespace; the basename,
  so the name, is fixed by the declaration (`update(name=...)`, `update(basename=...)` raise). A name
  the constructor no longer declares is gone; a new one starts from its declaration. Variables reachable
  from the constructor's arguments are the caller's and are taken as given. `update()` also invalidates
  every graph already built over the node, and those running one (a Posterior's over its likelihood, `_inner_graphs`): those graphs refuse to run and say what invalidated them,
  rather than silently answering from a tree that has moved underneath them. `replace()` swaps one node
  for another without re-running any constructor; it and `share_params()` invalidate the graphs built over the calculators they
  change, as `update()` does (not the framework's own rebinding of Variables in a trace, a copy or a deployed emulator).
- **What is in the graph**: every node the root reaches through dependencies. A calculator's are its
  public attributes (`calculator._dependencies`); a Variable's is the calculator computing it: the one writing
  it (`param.update(derived=calculator)`, typically `derived=self` in that calculator's constructor, which sets
  `param.value` in `__call__`), or for an expression (`derived='b1p / template.sigma8'`,
  `depends={'b1p': b1p, 'template': template}`) the node the build makes to evaluate it (`_Expression`, one per
  graph), whose dependencies are the expression's `depends`. A calculator holding the Variable runs after it
  and only reads its value; a calculator does not depend on what it writes. An expression may read a calculator's
  output (`depends={'sigma8': amplitude.sigma8}`, `derived=True` set by the calculator holding it): the trace links
  it to that calculator once every node is traced (else to an emulator carrying it), and a build raises if none is
  in the graph. An injection (stage-i pre-pass of a solve) restores those outputs with the attributes. `Variable._dependencies()` (the
  writer, or what the expression reads) is that rule, written once: the build, `copy` / `replace` /
  `share_params`, and the `Posterior` (a Variable with dependencies is computed, not sampled) follow it.
  Who writes each derived parameter is decided once per build, for every view over it (`graph._trace_graph`, `ctx.writers`): the
  calculator computing it, the node evaluating its expression, the one calculator holding an output (else the first emulator carrying it);
  what a calculator sets on a Variable the build gives another to write is undone. `desilike.reparameterize(params, new, transform, depends)`
  makes such a writer. `build(root, derived={name: function})` adds values chosen at fit time: one node per function (`calculator._DerivedValue`),
  depending on the root (so run after it, in the same run) and writing the derived parameter *name*; a root computing its parameters
  through graphs of its own (a Posterior) is handed them (`parameter._compile_context.derived_values`) and runs them in its likelihood's graph.
  A computed `derived=` drops the parameter's prior (it is not sampled), unless `prior=` is given with it: the Posterior then evaluates that prior at the computed value, after the likelihood's
  graph; so does it with a prior given to a calculator's output (`derived=True`, e.g. sigma8), by `update` or
  `override`. Such a prior on a quantity computed from an analytically solved parameter is refused. A derived parameter changes the
  model, with no Jacobian; a change of the coordinates a sampler moves in that keeps the posterior is the sampler's conditioner
  (`conditioning.AffineConditioner`: `Logit`, `Log`, `Reparameterization`), not the graph. The `Posterior` computes its parameters
  through graphs of its own (`_computes_its_parameters`): its graph does not follow them to their writers.
- **Fit-time settings** (values, priors, refs, fixed, solved mode 'marg' / 'best', constraint
  settings, snap) go through `desilike.override(graph, ...)`: read at trace time, undone on exit, no rebuild.
  Snap: the build groups the calculators whose `snap_flatten()` returns `(children, aux)` that can run together (equal aux, children of
  the same shapes; aux data compare as JAX compares them, `==`, arrays by value: a helper object needs an `==`, a function is equal
  to itself only, `graph._snap_difference`), one `jax.vmap` per group in traced graphs, each member's children set by `snap_unflatten` (see
  `Calculator.snap_flatten`); `override(graph, snap=False)` runs them one by one. Calculators deployed from emulators snap through their
  emulator, the trained arrays of its engines being the children (`CalculatorEmulator.snap_flatten`, `desilike.emulators.engines`).
  The active settings are part of JAX's jit cache key, so a `jax.jit(posterior)` traced before retraces inside.
  `param.update(...)` on a parameter of a built graph invalidates that graph, as a calculator's `update()` does: it refuses
  to run (also through a `jax.jit` traced before: every invalidation advances the version keying the jit caches) until built again.
  A profiler or sampler constructed inside keeps them (`desilike.context.capture`).
