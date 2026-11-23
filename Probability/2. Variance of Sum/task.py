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
        'Start with definition of $\\mathbb V \\xi$,\n$$\\mathbb V \\xi = \\mathbb E (\\xi - \\mathbb E \\xi)^2$$',
        'Opening the brackets and thinking about $\\mathbb E$ as about the average, we will get:\n$$\\mathbb V \\xi = \\mathbb E (\\xi^2 - 2 \\xi \\mathbb E \\xi + (\\mathbb E \\xi)^2)$$',
        'In fact, $\\mathbb E \\xi$ is a constant (as it is kind of average value), thus:\n$$\\mathbb V \\xi = \\mathbb E \\xi^2 - 2 (\\mathbb E \\xi)^2 + (\\mathbb E \\xi)^2$$',
        'Simplifying the expression above, we will get:\n$$\\mathbb V \\xi = \\mathbb E \\xi^2 - (\\mathbb E \\xi)^2$$',
        'Note that this expression is correct for any $\\xi$ !!!',
        'Now consider $\\mathbb V (a \\xi + b \\eta)$',
        'Take the formula that was proven above, and we will get:\n$$\\mathbb V (a \\xi + b \\eta) =\\mathbb E (a \\xi + b \\eta)^2 - (\\mathbb E (a \\xi + b \\eta))^2$$',
        'Opening the brackets, we will get:\n$$\\mathbb V (a \\xi + b \\eta) =\\mathbb E (a^2 \\xi^2) + \\mathbb E (2 a \\xi b \\eta) + \\mathbb E (b \\eta)^2 - (\\mathbb E (a \\xi))^2 - 2 \\mathbb E a \\xi \\mathbb E b \\eta - (\\mathbb E (b \\eta))^2$$',
        'Taking out the coefficients, we get:\n$$\\mathbb V (a \\xi + b \\eta) = a^2 \\mathbb E \\xi^2 +2 a b \\mathbb E  (\\xi \\eta) + b^2 \\mathbb E \\eta^2 - a^2 (\\mathbb E \\xi)^2 - 2 a b \\mathbb E \\xi \\mathbb E \\eta - b^2(\\mathbb E \\eta)^2$$',
        'Recalling that $\\mathbb V \\xi = \\mathbb E \\xi^2 - (\\mathbb E \\xi)^2$:\n$$\\mathbb V (a \\xi + b \\eta) = a^2 \\mathbb V \\xi + b^2 \\mathbb V \\eta + 2 a b \\mathbb E  (\\xi \\eta) - 2 a b \\mathbb E \\xi \\mathbb E \\eta$$',
        'If we have independent $\\xi$ and $\\eta$, then\n$$\\mathbb E \\xi \\eta = \\sum_{k} x_k y_k p(x_k, y_k) = \\sum_{k} x_k y_k p(x_k)p(y_k) = \\sum_{k} x_k p(x_k) \\sum_{k} y_k p(y_k) = \\mathbb E \\xi \\mathbb E \\eta$$',
        'In that case the two last terms are cancelled, and we get:\n$$\\mathbb V (a \\xi + b \\eta) = a^2 \\mathbb V \\xi + b^2 \\mathbb V \\eta$$',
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
