# Module 2 - PCA from first principles = the shape detector (centerpiece)

**Notebook:** `02_pca_shape.ipynb`

## What this module does
Re-derives FERA's PCA shape detector with the book's exact linear algebra. The
first three principal components are **level / slope / curvature**, and the
**k-PC reconstruction error is the shape-anomaly score**, fit on calm and scored
out-of-sample.

## Map to the Quant Bible

| Step | Bible anchor | Detail |
|---|---|---|
| `Z_calm = U D V^T`; verify `Z^T Z = V D^2 V^T` | §4.4, **p. 18** | SVD = the eigen-decomposition; residual of the identity ~1e-12. |
| Principal components `z_i = Z v_i`, variance ∝ `d_i^2` | §4.4, **p. 19** | PC1 80%, PC2 10%, PC3 8% for THE. |
| PC1=level, PC2=slope, PC3=curvature | §4.4, **pp. 18-19** | The classic forward-curve decomposition falls straight out of `V`. |
| Reconstruction error `‖z - z V_k V_k^T‖` = anomaly score | §4.4, **pp. 19-20** (PCR truncates trailing PCs) | The part of today's shape that lives outside the calm subspace. |
| Ridge = proportional shrinkage `d_i^2/(d_i^2+λ)`; PCR = hard truncation | §4.4, **pp. 19-20** | Same spectrum, soft vs hard filter; FERA's detector is the hard (PCR) one. |
| Duplicate rows -> identical `V`, identical EVR, singular values ×√2 | §4.5, **p. 21** (double the data -> same betas/PCs) | Brainteaser made empirical: EVR diff ~1e-16, PC alignment ~1.0. |
| Bias-variance framing of the score | §4.1-4.2, **pp. 12-15** | A structured (higher-bias/lower-variance) detector - see Module 6. |

## Key numbers
- THE variance explained: PC1 **80.3%**, cumulative 3-PC **98.2%**.
- Top shape-anomaly days (k=3): **late-Aug 2022** - the autumn European gas spike.
- Robustness: EVR identical to 1e-16; singular values scale by exactly √2.

## Outputs
`figs/02_level_slope_curvature.png`, `02_recon_error_THE.png`, `02_ridge_vs_pcr.png`.
