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
        'Consider a set of samples \n\n$$x_1, x_2, \\dots, x_n$$\n\nthat are supposedly drawn from Normal Distribution:\n\n$$p(x) = \\frac{1}{\\sqrt{2 \\pi} \\sigma} \\exp(- \\frac{(x - \\mu)^2}{2\\sigma^2} )$$\n\nwhere $\\sigma$ is standard deviation of $x$\nand $\\mu$ is mean\n\nThus the task is to find parameters $\\sigma$ and $\\mu$ that\nthe best fit for the set of samples',
        'Let us find probability of the set of samples assuming that\nevery sample is independent on the others:\n\n$$P(x_1, x_2, \\dots, x_N) = \\prod_k p(x_k)$$',
        'Take logarithm of the probability of the observed set to get rid\nof summation:\n\n$$\\log P(x_1, x_2, \\dots, x_N) = $$\n$$= \\sum_k \\log p(x_k) =$$\n$$= - k \\frac{1}{2} \\log (2\\pi) - k \\log \\sigma - \\sum_k \\frac{(x_k - \\mu)^2}{2 \\sigma^2}$$',
        'The first term is a constant and cannot be optimized, while the\nsecond and third ones can be maximized by tuning $\\mu$ and $\\Sigma$',
        'Turning maximization problem into standard minimization problem,\nwe get the loss function:\n\n$$L = k \\log \\sigma + \\sum_k \\frac{(x_k - \\mu)^2}{2 \\sigma^2}$$\n\nthat is surprisingly similar to the Squared Error (up to a scaling factor and an additional term)',
        'The best parameters will be such $\\Sigma$ and $\\mu$ that are the \nsolution of the following optization problem:\n\n$$\\sigma, \\mu = \\underset{\\sigma, \\mu}{\\textrm{argmin}} \\left[k \\log \\sigma + \\sum_k \\frac{(x_k - \\mu)^2}{2 \\sigma^2} \\right]$$',
        'Now one can find optimal value for $\\mu$ by taking a derivative\n\n$$\\frac{\\partial L}{\\partial \\mu} = \\frac{1}{\\sigma^2} \\sum_k (x_k - \\mu) = \\frac{1}{2 \\sigma^2} \\sum_k x_k - \\frac{k \\mu}{2 \\sigma^2}$$',
        'Setting this derivative to zero (with accordance with extremum condition), we get equation:\n\n$$\\frac{1}{2 \\sigma^2} \\sum_k x_k - \\frac{k \\mu}{2 \\sigma^2} = 0$$',
        'That after simplification turns into\n\n$$\\mu = \\frac{\\sum_k x_k}{k}$$\n\nI.e., optimal parameter $\\mu$ for Normal Distribution is the mean of the observed samples',
        'Consider now \n\n$$\\frac{\\partial L}{\\partial \\sigma} = 0$$',
        'It is equal to \n\n$$\\frac{k}{\\sigma} - \\sum_k \\frac{(x_k - \\mu)^2}{\\sigma^3} = 0$$',
        'After simplification, it becomes:\n\n$$\\sigma^2 = \\frac{1}{k} \\sum_k (x_k - \\mu)^2$$\n\nI.e., optimal parameter \\sigma^2 for Normal Distribution is equal to the \nmean of squared deviations.',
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
