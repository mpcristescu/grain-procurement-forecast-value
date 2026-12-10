"""Inventory model in units of one month's demand, with an independent LP."""

import numpy as np
from scipy.optimize import linprog

TOL = 1e-8


def lp_plan(prices, holding, capacity, start=0, demand=None, purchase_limit=None):
    """Solve the continuous purchase-and-closing-inventory LP using HiGHS."""
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    holding = np.broadcast_to(np.asarray(holding, dtype=float), (n,))
    demand = np.ones(n) if demand is None else np.asarray(demand, dtype=float)
    q_bounds = [(0, purchase_limit)] * n
    i_bounds = [(0, capacity)] * (n - 1) + [(0, 0)]
    balance = np.column_stack((np.eye(n), -np.eye(n) + np.eye(n, k=-1)))
    rhs = demand.copy()
    rhs[0] -= start
    result = linprog(np.r_[prices, holding], A_eq=balance, b_eq=rhs, bounds=q_bounds + i_bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"HiGHS status {result.status}: {result.message}")
    return result.x[:n], result.x[n:]


def rolling_plan(prices, holding, capacity, start=0):
    """Solve the integral network LP exactly on the locked capacity grid.

    The demand, starting inventory and bounds are integer in demand units.
    All vertices of the network polytope are integral, so considering the
    inventory states 0 through capacity retains a continuous-LP optimum.
    """
    if start < 0 or start > capacity or start > len(prices):
        raise ValueError("Invalid starting inventory for the planning window")
    n = len(prices)
    states = np.arange(capacity + 1)
    amount = 1 + states[None, :] - states[:, None]
    feasible = amount >= 0
    # Use spreads to remove the common price-level term from each objective.
    # This leaves policy choices invariant to a uniform shift in all prices.
    relative = np.asarray(prices, dtype=float) - prices[0]
    if not np.isfinite(relative).all() or not np.isfinite(holding):
        raise ValueError("Nonfinite optimizer input")
    value = np.full(capacity + 1, np.inf)
    value[0] = 0.0
    decisions = np.zeros((n, capacity + 1), dtype=int)
    for step in range(n - 1, -1, -1):
        costs = relative[step]*amount + holding*states + value
        costs[~feasible] = np.inf
        value = costs.min(axis=1)
        # np.argmax takes the first qualifying state, resolving numeric ties
        # in favor of less stock. Infeasible states are never visited.
        decisions[step] = np.argmax(costs <= value[:, None]+TOL, axis=1)
    if not np.isfinite(value[start]):
        raise ValueError("No feasible inventory continuation")
    stock = start
    purchase = np.empty(n, dtype=int)
    inventory = np.empty(n, dtype=int)
    for step in range(n):
        closing = decisions[step, stock]
        inventory[step] = closing
        purchase[step] = amount[stock, closing]
        stock = closing
    return purchase, inventory


def ledger(prices, holding, purchase, inventory, capacity, demand=1, start=0):
    prior = np.r_[start, inventory[:-1]]
    if (np.max(abs(prior + purchase - demand - inventory)) > TOL or
        np.min(purchase) < -TOL or np.min(inventory) < -TOL or
        np.max(inventory) > capacity+TOL or abs(inventory[-1]) > TOL or
        abs(np.sum(purchase) - (demand*len(prices)-start)) > TOL):
        raise ValueError("Inventory accounting or common boundary failed")
    return purchase*prices, inventory*holding
