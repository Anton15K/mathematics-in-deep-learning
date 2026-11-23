import marimo

__generated_with = "0.23.16"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():

    import importlib
    import sys
    import marimo as mo
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[3]))

    import utils

    for module_name in list(sys.modules):
      if module_name == "utils" or module_name.startswith("utils."):
          del sys.modules[module_name]

    importlib.invalidate_caches()
    utils = importlib.import_module("utils")

    # ORDERED_CARDS is the correct answer -- placeholder so this cell still
    # returns something defined if the marker block below is stripped
    # (student-facing task.py); the real value is only ever set inside it.

    # -- start --
    import numpy as np

    ORDERED_CARDS = np.array([
        r"""Consider a set of samples 

$$\mathbf x_1, \mathbf x_2, \dots, \mathbf x_n$$

that are supposedly drawn from Normal Distribution:

$$p(x) = \frac{1}{(2 \pi)^{n/2} (\det \Sigma)^{1/2}} \exp(- (\mathbf x - \mu)^T \Sigma^{-1}(\mathbf x - \mu) )$$

where $\Sigma$ is covariation matrix of cooridnates of vector $\mathbf x$
and $\mu$ is a vector of means that we need to find

Thus the task is to find parameters $\Sigma$ and $\mu$ that
the best fit for the set of samples""",
            r"""Let us find probability of the set of samples assuming that
every sample is independent on the others:

$$P(\mathbf x_1, \mathbf x_2, \dots, \mathbf x_N) = \prod_k p(\mathbf x_k)$$""",
            r"""Take logarithm of the probability of the observed set to get rid
of summation:

$$\log P(\mathbf x_1, \mathbf x_2, \dots, \mathbf x_N) = $$
$$= \sum_k \log p(\mathbf x_k) =$$
$$= - k \log (2 \pi)^{n/2} - k \log ((\det \Sigma)^{1/2}) - \sum_k (\mathbf x_k - \mu)^T \Sigma^{-1}(\mathbf x_k - \mu) $$""",
            r"""The first term is a constant and cannot be optimized, while the
second and third ones can be maximized by tuning $\mu$ and $\Sigma$""",
            r"""Turning maximization problem into standard minimization problem,
we get the loss function:

$$L = \frac{k}{2} \log (\det \Sigma) + \sum_k (\mathbf x_k - \mu)^T \Sigma^{-1}(\mathbf x_k - \mu)$$""",
            r"""The best parameters will be such $\Sigma$ and $\mu$ that are the 
solution of the following optization problem:

$$\Sigma, \mu = \underset{\Sigma, \mu}{\textrm{argmin}} \left[\frac{k}{2} \log (\det \Sigma) + \sum_k (\mathbf x_k - \mu)^T \Sigma^{-1}(\mathbf x_k - \mu) \right]$$""",
        ])
    utils.cards.generate_ordering_inputs(ORDERED_CARDS)
    # -- end --

    CARDS = utils.cards.load_ordering_cards()
    get_order, set_order = utils.cards.init_ordering_state(mo, CARDS)
    return CARDS, ORDERED_CARDS, get_order, mo, set_order, utils


@app.cell(hide_code=True)
def _(CARDS, get_order, mo, set_order, utils):
    order, widget, up_buttons, down_buttons = (
        utils.cards.build_ordering_widget_marimo(
            mo,
            CARDS,
            get_order,
            set_order,
        )
    )
    utils.cards.save_ordering_answer(CARDS, order)
    return down_buttons, up_buttons, widget


@app.cell(hide_code=True)
def _(ORDERED_CARDS, down_buttons, up_buttons, utils, widget):
    # Referencing both arrays in another cell keeps their callbacks registered.
    _controls = down_buttons, up_buttons

    # -- start --
    utils.cards.save_ordering_answer(ORDERED_CARDS)
    # -- end --

    widget
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
