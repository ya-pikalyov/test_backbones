import matplotlib.pyplot as plt

# Formula for the focal-weighted Huber loss
formula = r"""
$H_{\beta}(d) =
\begin{cases} 
  \frac{d^2}{2 \beta}, & d < \beta, \\ 
  d - \frac{\beta}{2}, & d \geq \beta 
\end{cases} \quad
F_{\gamma}(d) =
\begin{cases}
  (\tanh(\beta d))^{\gamma}, & \text{activation = tanh}, \\ 
  (2 \sigma(\beta d)-1)^{\gamma}, & \text{activation = sigmoid}
\end{cases} \quad
\sigma(z) = \frac{1}{1 + e^{-z}}$
"""

# Create the figure
fig = plt.figure(figsize=(10, 2))
plt.text(0.5, 0.5, formula, fontsize=12, ha='center', va='center', wrap=True)
plt.axis('off')  # Remove axes

# Save as PNG
plt.savefig("focal_weighted_huber_loss.png", dpi=300, bbox_inches='tight')
plt.show()