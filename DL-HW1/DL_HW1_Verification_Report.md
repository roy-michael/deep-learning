# Deep Learning HW1: Verification & Review Report

**Date:** November 4, 2026  
**Target File:** [`DL-HW1.ipynb`](file:///C:/Users/Roy/dev/deep-learning/DL-HW1/DL-HW1.ipynb)  
**Environment:** Python 3.13 (`C:\Users\Roy\dev\deep-learning\.venv`) | PyTorch 2.15 | Torchvision 0.29

---

## 1. Executive Summary

A comprehensive review of [`DL-HW1.ipynb`](file:///C:/Users/Roy/dev/deep-learning/DL-HW1/DL-HW1.ipynb) was conducted covering both the code execution pipeline and the textual answers.

- **Code Pipeline:** The models, data pipelines, and training loops execute cleanly and reproduce the expected results across all experiments. One notable code hazard was identified in **Cell 4** (`from sympy.printing.pytorch import torch`), which was an accidental auto-import that should be removed.
- **Existing Answers:** Cells 8, 18, 23, 26, and 42 contained initial drafts. While their high-level intuition was largely on track, they contained several technical inaccuracies, missing subtleties (notably regarding the generalization gap and evaluation modes), and frequent typos.
- **Unanswered Questions:** **Six cells** (Cells 29, 45, 50, 53, 56, and 59) were left as placeholders (`Your answer here.` / `Your report here.`) and required full solutions.
- **Tooling Query:** Clarification was provided regarding cross-computer chat sharing between IntelliJ sessions (distinguishing local AI chat sessions from JetBrains Code With Me).

---

## 2. Code Implementation Audit

### Cell 4: Imports & Environment
- **Issue:** Line 64 imports `torch` from Sympy:
  ```python
  from sympy.printing.pytorch import torch  # Accidental auto-import
  ```
- **Finding:** While Sympy re-exports PyTorch's `torch` module, this introduces an unnecessary dependency on Sympy and will fail in environments where Sympy is not installed or configured differently.
- **Action:** Delete this import line.

### Cells 10 & 11: Two Moons Data Preparation
- **Verification:** Correct.
  - Stratified split produces 2,100 training (70%), 450 validation (15%), and 450 test (15%) samples.
  - Mean ($\mu$) and standard deviation ($\sigma$) are correctly computed **strictly on the training split** and applied identically to validation and test.
  - All assertions pass in Cell 11.

### Cells 13 & 15: Logistic Regression
- **Verification:** Correct.
  - Model outputs raw logits from `nn.Linear(2, 2)` without internal softmax, as required by `nn.CrossEntropyLoss`.
  - Mini-batch loop adheres to standard PyTorch training semantics (`forward -> loss -> zero_grad -> backward -> step`).
  - *Observation:* Accuracies in Cell 15 are stored as 0-d tensors; using `(correct / total).item()` or converting to float is cleaner.

### Cells 20 & 22: Multi-Layer Perceptron (Two Moons)
- **Verification:** Correct.
  - Dynamic architecture generation correctly respects `hidden_sizes` and `use_relu`.
  - Slicing `layers[:-1] if use_relu else layers` ensures the final linear layer outputs raw logits without an activation function.

### Cells 34 & 35: MNIST Preparation
- **Verification:** Correct.
  - Code contains `# TODO: do i need to normalize the data???`.
  - **Resolution:** No manual normalization is needed. `transforms.ToTensor()` converts pixel values to $[0.0, 1.0]$ in `torch.float32`, satisfying the prompt and matching the assertion in Cell 35.

### Cell 37: `DigitMLP` Architecture
- **Verification:** Correct.
  - Implements: `Flatten -> [Linear -> Act -> (Dropout)] x 3 -> Linear(128, 10)`.
  - Slicing `*layers[:-(1 + (1 if dropout > 0 else 0))]` correctly leaves the output layer without activation or dropout.

### Cell 41: Baseline Training Loop
- **Verification:** Correct.
  - Code contains `# TODO: check if this is the right way to do it!!!` on `running_loss += loss.item() * labels.size(0)`.
  - **Resolution:** Yes, this is the exact, standard way to compute epoch-level weighted loss under `reduction='mean'` in PyTorch, correctly handling partial final batches.

### Cells 47, 52, 55, 58: Experiments & Final Evaluations
- **Weight Initialization (Cell 47):** Correctly implements all 5 schemes and zeros biases.
- **Optimizer Comparison (Cell 52):** Controlled experiment with fixed seed, batch size, learning rate ($0.001$), and epochs ($20$).
- **Regularization (Cell 55):** Evaluates training accuracy with dropout disabled using `train_eval_loader` in evaluation mode for a fair comparison.
- **Test Evaluation (Cell 58):** Selects the top configuration strictly based on validation accuracy and evaluates on the test set once.

---

## 3. Question-by-Question Review & Final Answers

All student answers must be enclosed in `<span style="color:red">...</span>` per assignment instructions.

---

### Question 1 — Exploring the Dataset (Cell 8)

> **Prompt:** Describe the shape of each class. Could a single straight line separate the two classes perfectly? Explain using the plot.

- **Audit:** Existing draft had typographical errors ("banna shaped", "interchanged", "non separablle") and lacked formal geometric reasoning.
- **Verified Answer:**
```html
<span style="color:red">
1. Each class forms an interleaving crescent (half-moon) shape in the 2D plane. The two crescents are intertwined such that the concave interior of one crescent envelops the tip of the other. Because the classes are non-convex, interlocking, and overlap with noise, no single straight line (hyperplane) can separate them perfectly; any straight line cutting through the feature space will inevitably misclassify points located within the curved concavities.
</span>
```

---

### Question 1 — Training the Linear Model (Cell 18)

> **Prompt:**  
> 1. Describe the decision boundary. Which regions of the dataset are hardest for logistic regression to classify?  
> 2. Why can training for more epochs not make a linear classifier represent an arbitrary curved boundary?

- **Audit:** Existing draft had spelling mistakes ("boundry", "strait", "degreese") and did not state the mathematical form of the linear decision surface.
- **Verified Answer:**
```html
<span style="color:red">
1. The decision boundary is a single straight line defined by the linear equation $W\mathbf{x} + \mathbf{b} = 0$ (where class logits are equal). The hardest regions to classify are the curved tips and concave inner arcs of both crescents, where points of one class curl deep into the region occupied by the other class. Because a straight line cannot bend, it cuts across these interlocking ends, leaving points on the wrong side.
<br>
2. A linear classifier's hypothesis space is strictly restricted to affine hyperplanes. Training for more epochs only adjusts the parameters $W$ and $\mathbf{b}$ to find the optimal orientation and position of that hyperplane minimizing the cross-entropy loss. It cannot alter the functional capacity or introduce non-linear curvature regardless of training time.
</span>
```

---

### Question 1 — Introducing a Feedforward Network (Cell 23)

> **Prompt:**  
> 1. Which network produces a decision boundary that better follows the Two Moons structure?  
> 2. Explain why stacking several linear layers without nonlinear activations is still equivalent to a single linear transformation.

- **Audit:** Existing draft had typos ("decession boundry", "layes", "liear combinations") and omitted the matrix composition proof.
- **Verified Answer:**
```html
<span style="color:red">
1. The network with ReLU activations produces a curved, non-linear decision boundary that closely follows the crescent geometry of the Two Moons dataset, achieving over 96% validation accuracy compared to ~87.5% for the linear models.
<br>
2. Any composition of affine transformations is itself strictly an affine transformation. Mathematically, chaining three linear layers without activations yields:
$$\mathbf{z} = W_3(W_2(W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2) + \mathbf{b}_3 = (W_3 W_2 W_1)\mathbf{x} + (W_3 W_2 \mathbf{b}_1 + W_3 \mathbf{b}_2 + \mathbf{b}_3) = W_{\text{eff}}\mathbf{x} + \mathbf{b}_{\text{eff}}$$
Because matrix multiplication is associative and closed, the entire multi-layer network collapses to a single linear layer with effective weight $W_{\text{eff}}$ and bias $\mathbf{b}_{\text{eff}}$, offering no additional expressive power.
</span>
```

---

### Question 1 — Depth and Width Comparison (Cell 26)

> **Prompt:**  
> 1. Did the deeper network outperform the shallower network with the same number of parameters? Base your answer on the plots.  
> 2. Does increasing the number of layers or parameters always improve validation performance? Explain.

- **Audit:** Existing draft had minor grammatical mistakes ("raised", "oscilated", "numgbers of layers or parametes") and only mentioned overfitting for part 2.
- **Verified Answer:**
```html
<span style="color:red">
1. No. Both the shallower wide network `[32]` and the deeper narrow network `[10, 10]` (both having exactly 162 parameters) achieved very similar final validation accuracy (~96.5% - 97%) and converged at similar rates. Their plotted decision boundaries are nearly identical, showing that on this 2D dataset, depth provided no significant advantage over width at equal parameter budgets.
<br>
2. No. Increasing layers or parameters does not guarantee improved validation performance for two key reasons:
   - **Overfitting:** Excess parameter capacity allows the network to memorize noise in the training set rather than learning generalizable patterns, causing validation performance to degrade.
   - **Optimization challenges:** Adding depth makes the loss landscape more non-convex and can introduce gradient vanishing/explosion or slower convergence, making the model harder to train without specialized architectures (e.g., residual connections or normalization).
</span>
```

---

### Question 1 — Final Evaluation Report (Cell 29) — *Previously Missing*

> **Prompt:** Report the selected model, validation accuracy, and test accuracy.

- **Verified Answer:**
```html
<span style="color:red">
### Question 1 Final Evaluation Report
- **Selected Model:** Multi-Layer Perceptron with two hidden layers: `[32, 32]` (using ReLU activations).
- **Validation Accuracy:** 96.67%
- **Test Accuracy:** 96.89%

**Summary:** The `[32, 32]` model achieved the highest validation accuracy among all candidates (96.67%, compared to 87.56% for Logistic Regression). When evaluated once on the unseen test set, it attained 96.89% accuracy. The test accuracy closely aligns with the validation accuracy, verifying that the model generalized well without overfitting.
</span>
```

---

### Question 2 — Training the Baseline (Cell 42)

> **Prompt:**  
> 1. What happened to the training and validation accuracy over the 20 epochs? Is there a visible gap between them?  
> 2. Why do we compute validation metrics with `model.eval()` and without gradients?

- **Audit:** The existing answer was inaccurate: it claimed the gap was negligible after epoch 1. In reality, at epoch 20, training accuracy reaches $99.5\%$ while validation accuracy plateaus at $97.4\%$, showing a persistent $2.1\%$ gap. Part 2 also missed the technical roles of `model.eval()` and `torch.no_grad()`.
- **Verified Answer:**
```html
<span style="color:red">
1. Both training and validation accuracy rose rapidly during the first 3 epochs. However, after epoch 5, validation accuracy plateaued around 97.0% - 97.4%, whereas training accuracy continued to climb steadily to 99.5%. There is a visible generalization gap of approximately 2.1% by epoch 20, indicating mild overfitting to the training set. (In the very first epoch, validation accuracy appeared higher because it was measured at the end of the epoch, while training accuracy was averaged over the entire epoch starting from random weights).
<br>
2. We evaluate with `model.eval()` and `torch.no_grad()` because:
   - `model.eval()` switches layers such as `nn.Dropout` and `nn.BatchNorm` to evaluation mode, ensuring deterministic, reproducible predictions and using the full network capacity.
   - `torch.no_grad()` disables tracking operations in the autograd computation graph, which significantly reduces memory consumption and speeds up computation during inference.
</span>
```

---

### Question 2 — Backpropagation and Gradient Flow (Cell 45) — *Previously Missing*

> **Prompt:**  
> 1. Which activation produced the weakest gradients in the early layers? Explain how the activation derivatives contribute to the result.  
> 2. Does a small gradient necessarily imply that a model is unable to learn? Explain briefly.

- **Verified Answer:**
```html
<span style="color:red">
1. **Sigmoid** produced the weakest gradients in the early layers by a wide margin (norm ~0.0035 in Layer 1 vs ~0.062 for ReLU and ~0.197 for Tanh).
   - **Explanation:** By the chain rule, gradients backpropagated to layer 1 are multiplied by the derivative of each intermediate activation: $\frac{\partial L}{\partial W_1} \propto \prod_{l=1}^L \phi'(z_l)$. The derivative of the sigmoid function is $\sigma'(z) = \sigma(z)(1 - \sigma(z))$, which has a maximum value of only $0.25$ (at $z=0$). Stacking multiple sigmoid layers causes the gradient to be multiplied repeatedly by values $\le 0.25$, exponentially shrinking gradient magnitudes towards the input (the vanishing gradient problem). In contrast, ReLU has a derivative of $1$ for all active inputs ($z > 0$), preserving gradient flow across layers.
<br>
2. No, a small gradient does not necessarily mean the model cannot learn:
   - **Adaptive optimizers:** Optimizers like Adam, RMSprop, or Adagrad normalize updates by the running magnitude of gradients ($g_t / \sqrt{v_t + \epsilon}$), allowing parameters to make meaningful updates even when gradient norms are small.
   - **Learning rate & direction:** If the gradient is non-zero and points in a consistent descent direction, training can still progress given a suitable learning rate or enough epochs.
   - However, if gradients vanish completely to zero (e.g. saturated sigmoids or dying ReLUs) or fall below floating-point precision under standard SGD, updates stall and learning fails.
</span>
```

---

### Question 2 — Exploring Weight Initialization (Cell 50) — *Previously Missing*

> **Prompt:**  
> 1. Which initialization methods gave the highest and lowest validation accuracy? Explain the differences using the learning curves.  
> 2. Why does zero initialization create a problem for the hidden neurons?  
> 3. How did the two unscaled distributions compare with He and Xavier initialization?

- **Verified Answer:**
```html
<span style="color:red">
1. **Highest:** **Xavier** (97.5%) and **He** (97.4%) achieved the highest validation accuracy. Their learning curves rose sharply within the first 2-3 epochs and converged smoothly to >97%.
   - **Lowest:** **Zeros** yielded the lowest validation accuracy (~11.3%, matching random guessing among 10 classes). Its learning curve remained completely flat across all 20 epochs.
<br>
2. Zero initialization causes the **symmetry problem**:
   - When all weights and biases are initialized to zero, every neuron in a given hidden layer computes identical activations ($z = W\mathbf{x} + \mathbf{b} = 0$) and receives identical gradients during backpropagation.
   - As a result, all neurons receive identical parameter updates at every step, preventing them from learning distinct features. The entire 128-neuron layer collapses to behaving like a single neuron. Furthermore, for ReLU networks, $\text{ReLU}(0) = 0$, causing complete gradient starvation in earlier layers.
<br>
3. The unscaled distributions performed significantly worse than He and Xavier:
   - **Uniform [0, 1]** reached only 80.0% validation accuracy and learned much more slowly. Because all weights are positive, activations strictly grow and shift across layers, causing poor gradient conditioning.
   - **Standard Normal $\mathcal{N}(0, 1)$** reached 90.7% validation accuracy. With a fixed standard deviation of $\sigma=1$, the variance of layer inputs scales with layer width ($\operatorname{Var}(z) \approx 784$ in layer 1), causing activation values to blow up and destabilizing early training.
   - In contrast, **He** ($\operatorname{Var} = \frac{2}{\text{fan}_{\text{in}}}$) and **Xavier** ($\operatorname{Var} = \frac{2}{\text{fan}_{\text{in}} + \text{fan}_{\text{out}}}$) scale variance inversely with layer fan-in, maintaining stable activation and gradient scales throughout the deep network.
</span>
```

---

### Question 2 — Exploring Optimization Methods (Cell 53) — *Previously Missing*

> **Prompt:**  
> 1. Which optimizer improved validation accuracy fastest during the first few epochs? Which reached the highest final validation accuracy?  
> 2. Explain why keeping the learning rate fixed makes this a useful comparison, but not necessarily the best setting for every optimizer.

- **Verified Answer:**
```html
<span style="color:red">
1. **Convergence speed:** **Adam** and **RMSprop** improved validation accuracy fastest, both exceeding 93.5% in the very first epoch and reaching >95% by epoch 2.
   - **Final accuracy:** **RMSprop** achieved the highest final validation accuracy (97.6%), closely followed by **Adam** (97.5%), then **Adagrad** (94.2%), and lastly **SGD** (82.5%).
<br>
2. Keeping the learning rate fixed at $\text{lr}=0.001$:
   - **Why it is useful:** It provides a controlled, isolated experiment where the only variable is the update rule and gradient adaptation mechanism, illustrating how adaptive learning rates (RMSprop, Adam) automatically adjust step sizes per parameter.
   - **Why it is not optimal for all:** Different optimizers operate on different update scales. For standard SGD (without momentum or adaptive scaling), a learning rate of $0.001$ is far too small, leading to slow convergence (reaching only 82.5% in 20 epochs), whereas SGD typically requires $\text{lr} \in [0.01, 0.1]$ to perform competitively. Conversely, $0.001$ is the standard default for Adam.
</span>
```

---

### Question 2 — Exploring Regularization (Cell 56) — *Previously Missing*

> **Prompt:**  
> 1. Which model reached the lowest training loss? Did it also have the lowest validation loss?  
> 2. Compare the final training–validation accuracy gaps (measured in evaluation mode). Did weight decay or dropout improve validation performance in your experiments?  
> 3. Why must dropout be turned off when evaluating the validation or test set?

- **Verified Answer:**
```html
<span style="color:red">
1. The unregularized model (**None**) reached the lowest training loss (~0.009). However, it did **not** have the lowest validation loss; its validation loss curve exhibited large spikes and volatility, ending around 0.13. **Dropout** achieved the lowest and most stable validation loss (~0.095), successfully preventing the loss spikes observed in the other models.
<br>
2. **Accuracy gaps and validation performance:**
   - **None:** Train = 99.8%, Validation = 97.6%, Gap = **2.2%**
   - **Dropout (0.25):** Train = 99.6%, Validation = 97.6%, Gap = **2.0%**
   - **Weight Decay (0.001):** Train = 95.0%, Validation = 94.3%, Gap = **0.7%**
   - **Impact:** Weight decay narrowed the generalization gap most aggressively (to 0.7%), but with $\lambda=0.001$ it over-regularized the network, degrading validation accuracy from 97.6% down to 94.3%. Dropout maintained top validation accuracy (97.6%) while slightly reducing the generalization gap (to 2.0%) and smoothing the validation loss trajectory. On this dataset, neither regularization method produced a higher raw validation accuracy than the baseline, illustrating that regularization prevents overfitting but does not necessarily increase validation accuracy on simple benchmark tasks.
<br>
3. Dropout must be turned off during evaluation because:
   - **Deterministic predictions:** At test time, we want deterministic, reproducible predictions rather than stochastic outputs that fluctuate depending on which random units are masked.
   - **Full ensemble capacity:** During training, dropout acts as an ensemble of thinned subnetworks. At evaluation, retaining all neurons allows the model to compute the exact expected ensemble output (since inverted dropout scales activations by $\frac{1}{1-p}$ during training, $\mathbb{E}[\tilde{h}_i] = h_i$).
</span>
```

---

### Question 2 — Final Evaluation (Cell 59) — *Previously Missing*

> **Prompt:** Was the test accuracy close to the validation accuracy of the selected model? Explain briefly.

- **Verified Answer:**
```html
<span style="color:red">
1. Yes, the test accuracy (**97.95%**) was very close to (and slightly higher than) the validation accuracy (**97.61%**), differing by only 0.34 percentage points. This confirms that:
   - The validation set was representative of the true data distribution and was not overfitted during hyperparameter selection.
   - The selected configuration (Xavier initialization, RMSprop optimizer, no excessive regularization) exhibits strong generalization on unseen MNIST test digits.
</span>
```

---

## 4. IntelliJ Cross-Computer Chat Sharing

Regarding the question of sharing chat sessions between IntelliJ instances on different machines:

1. **AI Chat Sessions (Antigravity / Gemini / JetBrains AI Assistant):**
   - There is no native cloud synchronization of running chat sessions across distinct computers.
   - Chat transcripts, logs, and artifacts are stored locally on disk under `~/.gemini/antigravity-acp/brain/<conversation-id>/` (for Antigravity) or in local IDE configuration caches (for JetBrains AI).
   - *Workaround:* Share markdown reports, commit code updates to Git, or copy the conversation transcript JSONL file.
2. **Collaborative Developer Chat:**
   - Use JetBrains **Code With Me** (`Tools -> Code With Me`) to initiate a shared peer programming session with synchronized editors, terminals, and a real-time built-in chat window.
