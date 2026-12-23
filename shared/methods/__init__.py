"""shared.methods — the from-scratch implementations the notebooks demonstrate, one module per Tier-1 method family.

A notebook's by-hand and experiment cells call these, so the maths lives here once, with a test, and not in a notebook.
Every public function carries the three registers in its docstring (🗣️ Plain · 💻 Developer · 🔬 Technical) and a
"Hand-derived:" example that tests/test_methods.py asserts. A builder may add a function when a notebook needs one,
with its docstring and its test, in the same commit.

    from shared.methods import linalg, calculus, optimisation, probability, statistics, regression, classification, ensembles, evaluation
    from shared.methods import numerics, streams, arrays, frames, charts, wrangling, queries, versioning, reproducibility
    from shared.methods import engineering, pipelines, features, scaling, encoding, splitting, imbalance, eda
    from shared.methods import clustering, hierarchical, density, mixtures, spectral, exemplars, som, scalable
    from shared.methods import decomposition, manifold, autoencoders, selection, association, anomaly, networks
    from shared.methods import autodiff, regularisation, initialisation, losses, pruning, survival, causal, spatial, recommenders, bayes
    from shared.methods import search, nonparametric, graphical, sequential, filtering, forecasting, patterns, importance, dependence, shapley, local
    from shared.methods import bandits, mdp, td, hpo, kde, flows, topics, embeddings, ranking, communities, graphembed
    linalg.cosine_similarity([1, 0], [1, 1])      # 0.7071…
"""
from . import (
    anomaly,
    arrays,
    association,
    autodiff,
    autoencoders,
    bandits,
    bayes,
    calculus,
    causal,
    charts,
    classification,
    clustering,
    communities,
    decomposition,
    density,
    dependence,
    eda,
    embeddings,
    encoding,
    engineering,
    ensembles,
    evaluation,
    exemplars,
    features,
    filtering,
    flows,
    forecasting,
    frames,
    graphembed,
    graphical,
    hierarchical,
    hpo,
    initialisation,
    imbalance,
    importance,
    kde,
    linalg,
    local,
    losses,
    manifold,
    mdp,
    mixtures,
    networks,
    nonparametric,
    numerics,
    optimisation,
    patterns,
    pipelines,
    probability,
    pruning,
    queries,
    ranking,
    recommenders,
    regression,
    regularisation,
    reproducibility,
    scalable,
    scaling,
    search,
    selection,
    sequential,
    shapley,
    som,
    spatial,
    spectral,
    splitting,
    statistics,
    streams,
    survival,
    td,
    topics,
    versioning,
    wrangling,
)

__all__ = ["linalg", "calculus", "optimisation", "probability", "statistics", "regression", "classification", "ensembles", "evaluation", "numerics", "streams", "arrays", "frames", "charts", "wrangling", "queries", "versioning", "reproducibility", "engineering", "pipelines", "features", "scaling", "encoding", "splitting", "imbalance", "eda", "clustering", "hierarchical", "density", "mixtures", "spectral", "exemplars", "som", "scalable", "decomposition", "manifold", "autoencoders", "selection", "association", "anomaly", "networks", "autodiff", "regularisation", "initialisation", "losses", "pruning", "survival", "causal", "spatial", "recommenders", "bayes", "search", "nonparametric", "graphical", "sequential", "filtering", "forecasting", "patterns", "importance", "dependence", "shapley", "local", "bandits", "mdp", "td", "hpo", "kde", "flows", "topics", "embeddings", "ranking", "communities", "graphembed"]
FAMILIES = tuple(__all__)
