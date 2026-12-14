# AIC354 — Machine Learning Fundamentals (Assignment 03)

**Student:** Muhammad Saad Khalid  
**Registration No:** `SP24-BCS-061` (`SP24-BCS-A`)  
**Course Instructor:** Mam Raheela Shahzadi  
**Institution:** COMSATS University Islamabad, Sahiwal Campus  

📄 **[View / Download Completed Assignment (`Assignment-03.pdf`)](./Assignment-03.pdf)**

---

## 1. Overview: Unsupervised Clustering & Artificial Neural Networks

### Unsupervised Clustering Methods
**Clustering** is an unsupervised learning paradigm that uncovers hidden patterns in unlabeled datasets by partitioning records into distinct groups based on similarity, hierarchical distance, or local density without relying on predefined target classes:

| Clustering Technique | Primary Mechanism | Requires Preset `K`? | Supported Geometry | Noise & Outlier Handling |
| :--- | :--- | :---: | :--- | :--- |
| **K-Means** | Iterative centroid assignment & Euclidean distance minimization | Yes (selected via Elbow Method) | Spherical / convex clusters | Sensitive (outliers distort cluster means) |
| **Hierarchical** | Agglomerative merging or divisive splitting via a Dendrogram | No (determined by tree cut line) | Flexible (varies by linkage rule) | Sensitive under Single Linkage |
| **DBSCAN** | Density-reachability using radius `ε` and threshold `MinPts` | No (inferred from density) | Arbitrary / non-convex shapes | Native (`Noise` points isolated automatically) |

![Unsupervised Clustering Comparison](Images/Clustering.png)

### Artificial Neural Networks (ANN) & Backpropagation
An **Artificial Neural Network (ANN)** is a supervised, layered computational model composed of an **input layer**, one or more **hidden layers**, and an **output layer**. Each connection applies a learnable **weight** (`w`) and **bias** (`b`) before passing through a non-linear **activation function** (such as `ReLU` in hidden units and `Sigmoid` at the output for binary classification). Learning occurs over repeated training cycles across four core steps:

1. **Forward Propagation:** Input features flow forward through weighted sums (`z = ∑ wᵢxᵢ + b`) and activation functions to generate the predicted probability `ŷ`.
2. **Loss Evaluation:** A differentiable objective function (such as Binary Cross-Entropy) measures the discrepancy between the model's prediction `ŷ` and the ground-truth label `y`.
3. **Backpropagation:** Applying the **Chain Rule** of calculus, error gradients (`∂L/∂w`, `∂L/∂b`) travel backward from the output node through hidden layers to quantify each parameter's contribution to total loss.
4. **Gradient Descent Optimization:** Parameters are updated opposite to their error gradients scaled by learning rate `η` (`w ← w − η · ∂L/∂w`, `b ← b − η · ∂L/∂b`) to iteratively minimize loss.

![Artificial Neural Network and Backpropagation](Images/ANN-Backpropagation.png)

---

## 2. Core Takeaways & Practical Insights

- **Feature Scaling & Centroid Sensitivity in K-Means:** Normalizing input variables prevents high-magnitude attributes (like annual income) from dominating bounded scores; evaluating **Within-Cluster Sum of Squares (WCSS)** across candidate `K` values pinpoints optimal segmentation at the **Elbow Point**, whereas extreme outliers pull mean-based centroids away from dense cores.
- **Density-Based Spatial Detection with DBSCAN:** By defining neighbourhood radius **Epsilon (`ε`)** and minimum point count **`MinPts`**, DBSCAN classifies observations into **Core Points**, **Border Points**, and **Noise Points**, making it ideal for irregular spatial hotspots and filtering out isolated anomalies without pre-specifying cluster counts.
- **Multi-Level Cohort Analysis via Hierarchical Clustering:** Bottom-up (agglomerative) and top-down (divisive) approaches construct a **dendrogram** illustrating nested similarity, where slicing across the largest vertical inter-cluster gap identifies natural groupings, and **Complete Linkage** prevents the elongated chaining effect seen in **Single Linkage**.
- **Gradient Flow & Step Size (`η`) in ANNs:** Because hidden-layer nodes lack explicit ground-truth targets, backward gradient propagation is mandatory for updating internal representations; tuning the **learning rate (`η`)** balances convergence speed against stability—preventing sluggish training (`η` too small) and weight divergence (`η` too large).

---

## 3. Repository Structure

```text
AIC354-ML-Assignment/
│
├── README.md
├── Assignment-03.pdf
│
└── Images/
    ├── Clustering.png
    └── ANN-Backpropagation.png