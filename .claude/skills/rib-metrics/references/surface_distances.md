# Medical Surface Distance Metrics: HD95 & ASSD

In medical image segmentation, volumetric overlap metrics (Dice, IoU) are insensitive to boundary errors and thin contour irregularities. Surface distance metrics provide boundary fidelity assessment.

## 1. 95th Percentile Hausdorff Distance (HD95)

Given the boundary surface points $S(X)$ of the predicted binary mask and $S(Y)$ of the ground truth mask, the directed distance from point $x \in S(X)$ to surface $S(Y)$ is:

$$d(x, S(Y)) = \min_{y \in S(Y)} \|x - y\|_2$$

The bidirectional Hausdorff Distance is the maximum of the directed distances. However, the maximum is highly sensitive to outliers (e.g., a single false-positive stray pixel far from the rib). The **HD95** replaces the maximum with the 95th percentile:

$$\text{HD95}(X, Y) = \max \left( P_{95\%}\big(\{d(x, S(Y)) : x \in S(X)\}\big), \; P_{95\%}\big(\{d(y, S(X)) : y \in S(Y)\}\big) \right)$$

Unit: Millimeters ($\text{mm}$) when pixel spacing is provided, or pixels otherwise. A smaller value indicates closer boundary agreement.

## 2. Average Symmetric Surface Distance (ASSD)

The ASSD measures the average distance between boundary surfaces, providing a stable measure of contour alignment:

$$\text{ASSD}(X, Y) = \frac{\sum_{x \in S(X)} d(x, S(Y)) + \sum_{y \in S(Y)} d(y, S(X))}{|S(X)| + |S(Y)|}$$

Unit: Millimeters ($\text{mm}$) or pixels.

## 3. RibMap-X Protocol Rules for Edge Cases

1. **Both $X$ and $Y$ are empty**: True Negative. Dice = 1.0, IoU = 1.0, HD95 = 0.0, ASSD = 0.0.
2. **Ground truth $Y$ is present, but prediction $X$ is empty**: False Negative. Dice = 0.0, IoU = 0.0, HD95 = Penalty value (e.g., maximum diagonal of image), ASSD = Penalty value.
3. **Ground truth $Y$ is missing/unlabeled**: The channel must be excluded from the macro average (do not penalize unverified channels).
4. **Spatial scaling**: Compute distances using the original pixel spacing ($\text{mm/pixel}$) from the DICOM metadata rather than resized $512 \times 512$ space when possible.
