"""Explicit two-state categorical HMM with transparent proxy-label anchors.

No transition rate is inferred. Switch probabilities are ASSUMED sensitivity
settings per saved frame. Forward-backward returns exploratory posteriors.
"""
import numpy as np


SWITCH_PROBABILITIES = [.001, .01, .1]


def estimate_emissions(symbols, direction):
    strong = (direction >= 0).sum(axis=0)
    outer = (direction == 1).sum(axis=0)/np.maximum(strong, 1)
    anchor = (strong >= 10) & (strong/len(direction) >= .8) & ((outer <= .05) | (outer >= .95))
    state = (outer >= .5).astype(int)
    training = np.arange(direction.shape[1]) % 5 != 0
    emissions = np.ones((2, 9), dtype=float)  # One pseudocount per symbol/state.
    numbers = []
    for value in [0, 1]:
        selected = anchor & training & (state == value)
        numbers.append(int(selected.sum()))
        if selected.sum() < 50:
            raise ValueError('Insufficient stable proxy anchors for this stage; no probability model is fitted.')
        emissions[value] += np.bincount(symbols[:, selected].ravel(), minlength=9)
    emissions /= emissions.sum(axis=1, keepdims=True)
    prior_outer = float(state[anchor & training].mean())
    return emissions, prior_outer, anchor, state, training, numbers


def posterior_outer(symbols, emissions, switch_probability, initial_outer):
    """Scaled forward-backward, vectorized over independent lipid tracks."""
    n, lipids = symbols.shape
    alpha = np.empty((n, lipids), dtype=np.float64)
    q = switch_probability
    predicted = np.full(lipids, initial_outer, dtype=float)
    for t in range(n):
        inner = (1-predicted)*emissions[0, symbols[t]]
        outer = predicted*emissions[1, symbols[t]]
        alpha[t] = outer/(inner+outer)
        predicted = q+(1-2*q)*alpha[t].astype(float)
    result = np.empty((n, lipids), dtype=np.float32)
    beta_inner, beta_outer = np.ones(lipids), np.ones(lipids)
    for t in range(n-1, -1, -1):
        inner = (1-alpha[t].astype(float))*beta_inner
        outer = alpha[t].astype(float)*beta_outer
        result[t] = outer/(inner+outer)
        if t:
            inner = emissions[0, symbols[t]]*beta_inner
            outer = emissions[1, symbols[t]]*beta_outer
            beta_inner = (1-q)*inner+q*outer
            beta_outer = q*inner+(1-q)*outer
            scale = beta_inner+beta_outer
            beta_inner /= scale
            beta_outer /= scale
    return result
