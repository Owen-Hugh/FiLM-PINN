# Feature-wise Conditioning for Physics-Informed Neural Networks in Solid Mechanics
### Yunhao Wu, Dongxin Bai, Kai Zhang, Yong Li, Yaohong Suo
**Abstract:** 
Physics-informed neural networks (PINNs) offer a flexible approach to solid mechanics, but representing different materials and physical fields and reusing trained models under changing conditions remain challenging. This work presents a PINN framework with general feature conditioning based on feature-wise linear modulation (FiLM). Problem information is incorporated through scaling and shifting of intermediate features, allowing a shared backbone to represent different materials and physical fields. The framework supports adaptation of pretrained models through a limited set of modulation parameters and the use of conditioned surrogates to provide initial geometry and displacement field estimates for inverse analysis. Numerical examples involving heterogeneous elasticity and thermoelasticity, boundary loading transfer, and internal defect identification are used to evaluate prediction accuracy and computational efficiency. Overall, the results show improved computational efficiency while maintaining comparable prediction accuracy in most cases, although adapting pretrained models by updating only the modulation parameters may reduce accuracy under certain conditions. These findings demonstrate the potential of feature conditioning for shared field representation and reuse of learned network features in solid mechanics.

## Method Overview

Section 3 of the manuscript combines a mixed-variable physics-informed formulation with feature-wise conditioning to represent physical fields and reuse learned features across related problems.

### Mixed-Variable PINN

The network takes spatial coordinates, together with time for transient problems, as inputs. For two-dimensional mechanics, it independently predicts displacement and stress:

$$
\boldsymbol{q}_{\boldsymbol{\omega}}^{m}
= (u_x, u_y, \sigma_{xx}, \sigma_{yy}, \sigma_{xy}).
$$

Automatic differentiation provides the field derivatives. Constitutive consistency links the predicted stress to the displacement-derived strain, including thermal strain for thermoelasticity. Governing-equation residuals, boundary conditions, and material-interface continuity provide the physical constraints; initial conditions are included where applicable. Temperature is represented as a separate thermal field and couples to mechanics through thermal expansion.

Section 3 also describes an energy-based alternative for elastic problems. The active loss terms and their weights depend on the example; the schematic does not imply that every run jointly optimizes residual and energy losses.

[![Mixed-variable PINN architecture, physical outputs, and training objectives](assets/section3/sec3-fig1.png)](assets/section3/sec3-fig1.pdf)

*Figure 1. Mixed-variable PINN architecture and physics-informed training process.* [Original PDF](assets/section3/sec3-fig1.pdf)

### Feature-Wise Conditioning

A FiLM generator maps a physical condition vector to layer-wise scaling and shifting parameters:

```math
\begin{aligned}
\left\lbrace\boldsymbol{\gamma}^{(l)},\boldsymbol{\beta}^{(l)}\right\rbrace_{l=1}^{L}
&= \mathcal{M}_{\boldsymbol{\eta}}(\boldsymbol{c}), \\
\widetilde{\boldsymbol{h}}^{(l)}
&= \boldsymbol{\gamma}^{(l)} \odot \boldsymbol{h}^{(l)} + \boldsymbol{\beta}^{(l)}.
\end{aligned}
```

Here, the condition vector contains material or geometric parameters and, where needed, field indicators. Rather than only concatenating conditions with coordinates, FiLM modulates intermediate features of a shared backbone. The backbone supplies a common field representation, while the scaling and shifting parameters adapt it to the specified conditions. The symbol $\odot$ denotes element-wise multiplication.

[![FiLM generator, shared PINN backbone, feature modulation, and physics-informed loss](assets/section3/sec3-fig2.png)](assets/section3/sec3-fig2.pdf)

*Figure 2. Feature-conditioned PINN framework and backpropagation through the shared backbone and FiLM generator.* [Original PDF](assets/section3/sec3-fig2.pdf)

### Training and Reuse

- **Material and geometry conditioning:** the backbone and modulation network are trained jointly. Material properties distinguish heterogeneous regions; field indicators can distinguish thermal and mechanical responses.
- **Boundary-loading transfer:** the pretrained backbone is kept fixed, and FiLM scaling and shifting parameters are directly optimized for the target loading problem.
- **Defect identification:** FEM displacement data for different defect geometries train a geometry-conditioned surrogate. Boundary displacement observations are then used to estimate the unknown geometry, and the corresponding predicted field provides an initialization for subsequent inverse refinement.

These are distinct uses of feature conditioning, rather than a single training procedure shared by every example. Detailed objectives and training settings are given in Section 4 of the manuscript. The acceleration measures below are a separate implementation update.

---

December 1, 2026
Several acceleration measures have been added to speed up the inversion process, as detailed below:
1. The displacement field is refined using mechanical equilibrium, eliminating the need to retrain the neural network for each individual case. For a given candidate hole geometry, an initial displacement field is generated by FiLM, which is then augmented with a correction field to ensure the total field satisfies discrete elastic equilibrium. Under linear elastic conditions, this step can be solved directly as a system of linear equations; FiLM provides a starting point, while the subsequent mechanical solver ensures high precision.
2. High-precision computation is focused near the hole, while calculations for distant regions are reused. Fine-scale corrections are applied in the vicinity of the hole boundary and fixed-support corners, whereas a coarser scale is used for the remaining areas. During the final refinement stage, the displacements of nodes surrounding the hole are represented using the multi-scale features derived from FiLM, effectively eliminating far-field degrees of freedom. When minor adjustments are made to the hole boundary, only the affected local region needs to be recomputed, yet the displacement field for the entire plate can still be reconstructed.
3. The hole geometry is treated as a five-dimensional search problem. Since a circular hole lacks a distinct orientation, the shape is parameterized by the hole center, the mean semi-axis length, and the elliptical deformation along two orthogonal axes. This allows for a smooth transition from a perfect circle to an oriented ellipse. Once the solution approaches the target, candidate geometries are further screened by analyzing stiffness variations in the triangular elements near the hole boundary. Candidate selection is based solely on the residuals at measurement points, while ground-truth data is reserved exclusively for post-hoc evaluation.
