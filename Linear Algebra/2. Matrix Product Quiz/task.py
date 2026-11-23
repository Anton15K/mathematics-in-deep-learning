import marimo

__generated_with = "0.24.0"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import importlib
    import os
    import sys
    from pathlib import Path

    import marimo as mo

    sys.path.append(str(Path(__file__).resolve().parents[2]))

    import utils

    for module_name in list(sys.modules):
        if module_name == "utils" or module_name.startswith("utils."):
            del sys.modules[module_name]

    importlib.invalidate_caches()
    utils = importlib.import_module("utils")


    CARDS = utils.cards.load_ordering_cards()
    _solution_cards = [
        'Suppose that we want to calculate the product $A B$ and we realise\nthat matrix $A$ contains zeros in $50\\%$ of the positions. That\nmeans that we can perform $50\\%$ less operations of multiplication to\ncalculate $AB$',
        '$\\forall B \\in \\mathbb R^{K \\times M}$ and\n$\\forall A = \\begin{bmatrix}\n  \\mathbf a_1 & \\dots & \\mathbf a_N\n\\end{bmatrix} \\in \\mathbb R^{K \\times N} \\Rightarrow$\n$A^T B = \\begin{bmatrix}\n  \\mathbf a_1^T B \\\\ \\vdots \\\\ \\mathbf a_N^T B\n\\end{bmatrix} \\in \\mathbb R^{N \\times M}$',
        '$\\forall A \\in \\mathbb R^{N \\times N}$ and\n$\\forall \\mathbf x \\in \\mathbb R^N \\Rightarrow\nA \\mathbf x \\in \\mathbb R^N$',
        '$\\forall A \\in \\mathbb R^{N \\times K}$ and\n$\\forall B \\in \\mathbb R^{K \\times M} \\Rightarrow\nA B \\in \\mathbb R^{N \\times M}$',
        '$\\forall A = \\begin{bmatrix}\n  \\mathbf a_1 &\n  \\dots &\n  \\mathbf a_N\n\\end{bmatrix} \\in \\mathbb R^{K \\times N}$\n\nand\n\n$\\forall B = \\begin{bmatrix}\n  \\mathbf b_1 & \\dots & \\mathbf b_M\n\\end{bmatrix} \\in \\mathbb R^{K \\times M} \\Rightarrow$\n\n$A^T B = \\begin{bmatrix}\n  \\left<\\mathbf a_1, \\mathbf b_1\\right> & \\dots & \\left<\\mathbf a_1, \\mathbf b_M\\right> \\\\\n  \\vdots & \\ddots & \\vdots \\\\\n  \\left<\\mathbf a_N, \\mathbf b_1\\right> & \\dots & \\left<\\mathbf a_N, \\mathbf b_M\\right>\n\\end{bmatrix} \\in \\mathbb R^{N \\times M}$',
        '$\\forall \\alpha, \\beta \\in \\mathbb R$,\n$\\forall \\mathbf x, \\mathbf y \\in \\mathbb R^M$ and\n$\\forall A \\in \\mathbb R^{N \\times M} \\Rightarrow$\n$A (\\alpha \\mathbf x + \\beta \\mathbf y)  = \\alpha A \\mathbf x + \\beta A \\mathbf y$',
        '$\\forall \\alpha, \\beta \\in \\mathbb R$, $\\forall \\mathbf x \\in \\mathbb R^M$ and\n$\\forall A, B \\in \\mathbb R^{N \\times M} \\Rightarrow$\n$(\\alpha A + \\beta B ) \\mathbf x = \\alpha A \\mathbf x + \\beta B \\mathbf x$',
        '$\\forall A \\in \\mathbb R^{K \\times N}$ and\n$\\forall B = \\begin{bmatrix}\n  \\mathbf b_1 & \\dots & \\mathbf b_M\n\\end{bmatrix} \\in \\mathbb R^{K \\times M} \\Rightarrow$\n$A^T B = \\begin{bmatrix}\n  A^T \\mathbf b_1 & \\dots & A^T \\mathbf b_M\n\\end{bmatrix} \\in \\mathbb R^{N \\times M}$',
    ]
    if not utils.checker.is_valid_npz("state.npz"):
        import numpy as _np

        _selected = _np.array([_card in _solution_cards for _card in CARDS])
        utils.checker.save_npz({"selected": _selected}, "state.npz")
    get_selected, set_selected = utils.cards.init_selection_state(mo, CARDS)


    return CARDS, get_selected, mo, set_selected, utils


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        """
        # Matrix Product Quiz

        Select the correct statements.
        """
    )
    return


@app.cell(hide_code=True)
def _(CARDS, get_selected, mo, set_selected, utils):
    selected, widget, checkboxes = (
        utils.cards.build_selection_widget_marimo(
            mo,
            CARDS,
            get_selected,
            set_selected,
        )
    )
    utils.cards.save_selection_answer(CARDS, selected)
    return checkboxes, widget


@app.cell(hide_code=True)
def _(checkboxes, utils, widget):
    # Referencing the array in another cell keeps its callbacks registered.
    _controls = checkboxes


    widget
    return


@app.cell(hide_code=True)
def _():
    return


if __name__ == "__main__":
    app.run()
