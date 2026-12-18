
The Entire Math of Machine Learning in 4 Equations

Suppose we want a machine to learn a simple clinical rule from a single measurement—say, predicting a patient's risk score \(y\) from their resting heart rate \(x\):

1. The Model (A Straight Line)

\(\^{y}=w\cdot x+b\)
- \(x\): Input data (known).
- \(w\) (weight) and \(b\) (bias): Tunable parameters (initially random guesses).
- \(\^{y}\) ("y-hat"): The model's prediction.

2. The Loss Function (How Wrong Are We?)

We measure error using Mean Squared Error (MSE)—squaring the difference so positive and negative errors don't cancel out, and big errors get penalized harder:
\(L=(\^{y}-y)^{2}=(w\cdot x+b-y)^{2}\)
- If \(\hat{y} = y\), then \(L = 0\) (perfect).
- Our entire goal is to find values of \(w\) and \(b\) that make \(L\) as close to \(0\) as possible.
