# Training a Network: concepts to understand

This lesson moves from tensor operations to optimization, linear regression, derivatives, and neural network training.

## 1. Tensors and PyTorch
A tensor is a multidimensional array. Its `shape` describes its dimensions; its `dtype` controls numeric precision; its `device` says whether it lives on the CPU or an accelerator. Indexing and slicing select rows, columns, or entries. Elementwise operators act entry by entry, while matrix multiplication combines rows and columns using dot products. A Boolean mask selects entries satisfying a condition. `clone()` creates independent storage; a view or shallow alias can share storage, so changing one may affect the other. NumPy conversion is convenient for CPU tensors; tensors requiring gradients need to be detached before conversion.

## 2. Derivatives and autograd
A derivative measures how a small input change affects an output. For many inputs, the gradient is the vector (or tensor) of partial derivatives. PyTorch records operations on tensors with `requires_grad=True`; calling `backward()` applies the chain rule from a scalar objective back to the inputs. Gradients accumulate in `.grad`, so optimization loops must clear them before each backward pass.

## 3. Gradient descent and optimizers
The gradient points toward greatest local increase of a loss. Gradient descent moves the parameters in the opposite direction: `parameter -= learning_rate * gradient`. The learning rate controls step size: too small is slow; too large can overshoot or diverge. SGD uses the current gradient. AdamW adapts step sizes using running estimates of gradient means and squares, and applies decoupled weight decay. A training step is: clear gradients, predict, calculate loss, backpropagate, update parameters.

## 4. Linear regression and MSE
With a design matrix `X` and weights `w`, linear predictions are `X @ w`. A bias/intercept is represented by adding a column of ones to `X`. Mean squared error is `||Xw-y||²/n`. Its gradient is `2 Xᵀ(Xw-y)/n`. Setting it to zero gives the normal equations `XᵀXw=Xᵀy`; a direct solve or pseudoinverse gives a least-squares solution. Avoid explicitly inverting a matrix in practical code: solving the system is generally more stable.

## 5. Eigenvalues, conditioning, and feature scaling
`XᵀX` is symmetric positive semidefinite. Its eigenvectors are directions in weight space and its eigenvalues measure curvature of the loss in those directions. A large ratio of largest to smallest eigenvalue (condition number) creates elongated contours and makes gradient descent slow. Centering removes feature offsets; standardization scales columns to comparable variance; whitening also decorrelates them. Small eigenvalues make inversion sensitive to noise, which motivates pseudoinverses and numerical stabilizers.

## 6. Backpropagation and computation graphs
A computation graph stores each operation and its inputs. The chain rule says a path's contribution to a parameter gradient is the product of local derivatives along the path. When paths merge, their contributions add. Backpropagation traverses the graph backward, accumulating these contributions. For example, addition passes the incoming gradient to both inputs; multiplication applies the product rule; `exp(x)` multiplies by `exp(x)`; a sum broadcasts its scalar gradient to every entry. Matrix multiplication uses transposes to map the output gradient back to each operand.

## 7. Neural networks and training
A feedforward network composes linear maps and nonlinear activations. Without nonlinear activations, stacked linear layers collapse to one linear map. A sigmoid maps values into `(0,1)` and has derivative `sigmoid(x)(1-sigmoid(x))`; tanh maps into `(-1,1)`. MSE compares predictions with targets. Training adjusts weights to reduce this loss; validation data measures performance on clean or held-out examples and helps reveal overfitting.

## How the lesson fits together
Tasks 1–2 teach tensors and optimization. Tasks 3–6 connect the MSE gradient to the least-squares solution and show how data geometry affects optimization. Tasks 7–8 derive and implement the chain rule. Task 9 puts the pieces together in a trained network.
