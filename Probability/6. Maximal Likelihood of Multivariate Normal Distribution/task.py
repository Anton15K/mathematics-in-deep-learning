import marimo

__generated_with = "0.23.16"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():

    import importlib
    import sys
    import marimo as mo
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[2]))

    import utils

    for module_name in list(sys.modules):
      if module_name == "utils" or module_name.startswith("utils."):
          del sys.modules[module_name]

    importlib.invalidate_caches()
    utils = importlib.import_module("utils")



    CARDS = utils.cards.load_ordering_cards()
    _solution_cards = [
        'Consider a set of samples \n\n$$\\mathbf x_1, \\mathbf x_2, \\dots, \\mathbf x_n$$\n\nthat are supposedly drawn from Normal Distribution:\n\n$$p(x) = \\frac{1}{(2 \\pi)^{n/2} (\\det \\Sigma)^{1/2}} \\exp(- (\\mathbf x - \\mu)^T \\Sigma^{-1}(\\mathbf x - \\mu) )$$\n\nwhere $\\Sigma$ is covariation matrix of cooridnates of vector $\\mathbf x$\nand $\\mu$ is a vector of means that we need to find\n\nThus the task is to find parameters $\\Sigma$ and $\\mu$ that\nthe best fit for the set of samples',
        'Let us find probability of the set of samples assuming that\nevery sample is independent on the others:\n\n$$P(\\mathbf x_1, \\mathbf x_2, \\dots, \\mathbf x_N) = \\prod_k p(\\mathbf x_k)$$',
        'Take logarithm of the probability of the observed set to get rid\nof summation:\n\n$$\\log P(\\mathbf x_1, \\mathbf x_2, \\dots, \\mathbf x_N) = $$\n$$= \\sum_k \\log p(\\mathbf x_k) =$$\n$$= - k \\log (2 \\pi)^{n/2} - k \\log ((\\det \\Sigma)^{1/2}) - \\sum_k (\\mathbf x_k - \\mu)^T \\Sigma^{-1}(\\mathbf x_k - \\mu) $$',
        'The first term is a constant and cannot be optimized, while the\nsecond and third ones can be maximized by tuning $\\mu$ and $\\Sigma$',
        'Turning maximization problem into standard minimization problem,\nwe get the loss function:\n\n$$L = \\frac{k}{2} \\log (\\det \\Sigma) + \\sum_k (\\mathbf x_k - \\mu)^T \\Sigma^{-1}(\\mathbf x_k - \\mu)$$',
        'The best parameters will be such $\\Sigma$ and $\\mu$ that are the \nsolution of the following optization problem:\n\n$$\\Sigma, \\mu = \\underset{\\Sigma, \\mu}{\\textrm{argmin}} \\left[\\frac{k}{2} \\log (\\det \\Sigma) + \\sum_k (\\mathbf x_k - \\mu)^T \\Sigma^{-1}(\\mathbf x_k - \\mu) \\right]$$',
    ]
    if not utils.checker.is_valid_npz("state.npz"):
        import numpy as _np

        _solution_order = [list(CARDS).index(_card) for _card in _solution_cards]
        utils.checker.save_npz({"current_order": _np.array(_solution_order)}, "state.npz")
    get_order, set_order = utils.cards.init_ordering_state(mo, CARDS)
    return CARDS, get_order, mo, set_order, utils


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
def _(down_buttons, up_buttons, utils, widget):
    # Referencing both arrays in another cell keeps their callbacks registered.
    _controls = down_buttons, up_buttons


    widget
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
