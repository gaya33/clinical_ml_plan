
The Entire Math of Machine Learning in 4 Equations

Suppose we want a machine to learn a simple clinical rule from a single measurement—say, predicting a patient's risk score \(y\) from their resting heart rate \(x\):

1. The Model (A Straight Line)
^{y} = w * x + b

- \(x\): Input data (known).
- \(w\) (weight) and \(b\) (bias): Tunable parameters (initially random guesses).
- \(\^{y}\) ("y-hat"): The model's prediction.

2. The Loss Function (How Wrong Are We?)

We measure error using Mean Squared Error (MSE)—squaring the difference so positive and negative errors don't cancel out, and big errors get penalized harder:
\(L=(\^{y}-y)^{2}=(w\cdot x+b-y)^{2}\)
- If \(\hat{y} = y\), then \(L = 0\) (perfect).
- Our entire goal is to find values of \(w\) and \(b\) that make \(L\) as close to \(0\) as possible.


1. What a Derivative Actually Means (Sensitivity)

Suppose you have a simple function \(f(u) = u^2\).
If you nudge \(u\) up by a tiny amount \(h\) (say \(h = 0.0001\)), how much does \(f(u)\) change?
\(\frac{f(u+h)-f(u)}{h}=\frac{(u+h)^{2}-u^{2}}{h}=\frac{u^{2}+2uh+h^{2}-u^{2}}{h}=2u+h\)
As \(h\) shrinks toward \(0\), that leftover \(+h\) vanishes, leaving \(2u\).
• Rule 1 (Power Rule): The derivative of \(u^{2}\) with respect to \(u\) is \(2u\).
• Rule 2 (Linear Rule): For \(g(w) = w \cdot x + b\) (treating \(x\) and \(b\) as fixed constants while we test nudging \(w\)):
	• If \(w\) increases by \(h\), \(w \cdot x\) increases by \(h \cdot x\), while \(b\) doesn't change at all (\(0\)).
	• So the derivative with respect to \(w\) is \(x\), and the derivative with respect to \(b\) is \(1\).

2. Why "Partial" Derivative (\(\partial \) instead of \(d\))?

Our loss \(L\) depends on two knobs at the same time: \(w\) and \(b\).
• \(\frac{\partial L}{\partial w}\) means: "Freeze \(b\) completely, nudge ONLY \(w\), and measure how fast \(L\) changes."
• \(\frac{\partial L}{\partial b}\) means: "Freeze \(w\) completely, nudge ONLY \(b\), and measure how fast \(L\) changes."

3. The Chain Rule (Connecting Two Functions Together)

Look at our model as a two-step pipeline where \(w\) never touches \(L\) directly—it only affects \(L\) through \(\^{y}\):
\(w\xrightarrow{\;\^{y}=wx+b\;}\^{y}\xrightarrow{\;L=(\^{y}-y)^{2}\;}L\)
The Chain Rule says that to get the total sensitivity from start (\(w\)) to finish (\(L\)), you simply multiply the sensitivities of each pipe:
\(\frac{\partial L}{\partial w}=\underbrace{\frac{\partial L}{\partial \^{y}}}_{\text{Pipe\ 2\ sensitivity}}\cdot \underbrace{\frac{\partial \^{y}}{\partial w}}_{\text{Pipe\ 1\ sensitivity}}\)

Let's compute each pipe separately:

1. Pipe 2 (\(\frac{\partial L}{\partial \^{y}}\)):
Here \(L = (\hat{y} - y)^2\). Let \(u = (\hat{y} - y)\), so \(L = u^2\).
By our Power Rule from Step 1, the derivative of \(u^{2}\) is \(2u\):
\(\frac{\partial L}{\partial \^{y}}=2(\^{y}-y)\)
2. Pipe 1 (\(\frac{\partial \^{y}}{\partial w}\)):
Here \(\hat{y} = w \cdot x + b\). By our Linear Rule from Step 1:
\(\frac{\partial \^{y}}{\partial w}=x\)

Multiply Pipe 2 \(\times \) Pipe 1:

\(\frac{\partial L}{\partial w}=2(\^{y}-y)\cdot x\)
And for \(b\), Pipe 2 is identical, while Pipe 1 is \(\frac{\partial \hat{y}}{\partial b} = 1\):
\(\frac{\partial L}{\partial b}=2(\^{y}-y)\cdot 1\)

4. Plug in Real Numbers to See It Work

Suppose for one patient:
• Input \(x = 3.0\), true target \(y = 10.0\)
• Our current guess is \(w = 2.0\), \(b = 1.0\)
1. Forward pass: \(\hat{y} = (2.0)(3.0) + 1.0 = 7.0\) (we guessed \(7\), true value is \(10\)—we are too low by \(-3\)).
2. Loss: \(L = (7.0 - 10.0)^2 = (-3)^2 = 9.0\).
3. Gradients:
	• \(\frac{\partial L}{\partial w} = 2(7.0 - 10.0) \cdot 3.0 = 2(-3) \cdot 3.0 = \mathbf{-18.0}\)
	• \(\frac{\partial L}{\partial b} = 2(7.0 - 10.0) \cdot 1.0 = 2(-3) \cdot 1.0 = \mathbf{-6.0}\)
4. Why is the gradient negative (\(-18.0\))?
Because increasing \(w\) pushes \(\^{y}\) up toward \(10\), which shrinks the error \(L\) (a negative change in loss).
5. Update step (lr = 0.05):
	• \(w_{\text{new}} = 2.0 - 0.05(-18.0) = 2.0 + 0.9 = \mathbf{2.9}\)
	• \(b_{\text{new}} = 1.0 - 0.05(-6.0) = 1.0 + 0.3 = \mathbf{1.3}\)
	• New prediction: \(\hat{y}_{\text{new}} = (2.9)(3.0) + 1.3 = \mathbf{10.0}\) (Loss drops from \(9.0\) to \(0.0\) in a single step!).
