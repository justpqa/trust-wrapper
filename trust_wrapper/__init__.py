"""TrustWrapper: turn noisy pairwise judgments into a consistent ranking by
comparing candidates against a set of auxiliary opponents.

    from trust_wrapper.algorithms import bordawrapper, kwiksortwrapper
    from trust_wrapper.oracles import Oracle, LLMOracle        # interfaces to implement
    from trust_wrapper.oracles.ollama import OllamaOracle      # needs the [ollama] extra
    from trust_wrapper.evaluation import back_arcs, beats_matrix, optimum_changes
"""

__version__ = "0.1.0"
