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
        'Start with definition of $\\mathbb E \\xi$,\n$$\\mathbb E \\xi = \\sum_k p(\\xi=x_k) x_k,$$\nwhere k runs over all possible $x_k$ outputs',
        'Using the classical definition of probability, we may think of $p(\\xi = x_k)$ as\nabout a fraction of the experiments that yield $x_k$ as the output',
        'Thus, we can rewrite\n$$\\mathbb E \\xi = \\sum_k p(\\xi=x_k) x_k = \\sum_k \\frac{\\#(\\xi = x_k)}{N} x_k = \\frac{1}{N} \\sum_{n = 1}^N \\xi_n,$$\nwhere $\\xi_n$ is the $n$-th instance of random value $\\xi$ and $n$ runs through all of\nthe $N$ experiments',
        'Consider $\\mathbb E (a \\xi + b \\eta)$ and rewrite as average of many experiments:',
        '$$\\mathbb E (a \\xi + b \\eta) = \\frac{1}{N}\\sum_{n=1}^N (a \\xi_n + b \\eta_n)$$',
        'Rewriting this formula, we will get:\n$$\\mathbb E (a \\xi + b \\eta) = a \\frac{1}{N}\\sum_{n=1}^N \\xi_n + b \\frac{1}{N}\\sum_{n=1}^N \\eta_n$$',
        'But we know that\n$$\\mathbb E \\xi =\\frac{1}{N}\\sum_{n=1}^N \\xi_n$$\n$$\\mathbb E \\eta =\\frac{1}{N}\\sum_{n=1}^N \\eta_n$$',
        'Thus, we have proved:\n$$\\mathbb E (a \\xi + b \\eta) = a \\mathbb E \\xi + b \\mathbb E \\eta$$',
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
