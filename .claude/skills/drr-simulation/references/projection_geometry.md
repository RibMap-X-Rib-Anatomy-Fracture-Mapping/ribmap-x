# DRR Projection Geometry & Attenuation Physics

## 1. Physical Model (Beer-Lambert Law)

A Digitally Reconstructed Radiograph (DRR) models the line integral of linear attenuation coefficients $\mu(x, y, z)$ along X-ray paths from an X-ray source point $\mathbf{s}$ through a patient's CT volume to an image detector plane:

$$I = I_0 \exp\left( -\int_{L} \mu(\mathbf{r}(s)) \, ds \right)$$

Taking the negative logarithm gives the linear projection $P$:

$$P = -\ln\left(\frac{I}{I_0}\right) = \int_{L} \mu(\mathbf{r}(s)) \, ds$$

In practice, CT intensities are given in Hounsfield Units (HU), which relate to water attenuation:

$$\text{HU} = 1000 \times \frac{\mu - \mu_{\text{water}}}{\mu_{\text{water}}}$$

$$\mu = \mu_{\text{water}} \left( 1 + \frac{\text{HU}}{1000} \right)$$

For bone windowing and rib contrast enhancement:
* Set air/background threshold ($\text{HU} < -1000 \rightarrow \mu = 0$).
* Clip soft tissue and amplify cortical bone contrast ($\text{HU} \in [100, 1500]$).

## 2. Projection Geometry (PA Chest Radiograph)

In Posteroanterior (PA) chest radiography:
* **Source-to-Detector Distance (SDD)**: Typically $1800\text{ mm}$ ($1.8\text{ m}$).
* **Source-to-Isocenter Distance (SOD)**: Approximately $1500\text{ mm}$.
* **Ray orientation**: Enters posterior thorax, exits anterior thorax onto detector.
* **Detector resolution**: Projected to $512 \times 512$ pixel grid with isotropic spacing matching real CXR scale ($0.7 - 0.8\text{ mm/pixel}$).

## 3. Multi-label Rib Mask Projection

When projecting 3D rib segmentations (RibSeg v2: 20 separate classes for R1–R10, L1–L10) to 2D:
* **The Overlap Invariant**: In 2D projection, ribs naturally cross each other (e.g., posterior ribs crossing anterior ribs).
* **Collision Prevention**: Do NOT project 3D multi-class volumes into a single 2D integer class mask using argmax or maximum intensity. Instead, project each 3D rib mask **independently** into a 2D binary channel:

$$M_{k}(u, v) = \mathbb{I}\left( \int_{L(u, v)} m_k(\mathbf{r}(s)) \, ds > \tau \right), \quad k \in \{1, \dots, 20\}$$

where $\tau$ is a ray-hit threshold (e.g., ray intersection length $\ge 1.0\text{ mm}$ or voxel count $\ge 1$).
This preserves valid anatomical 2D overlaps without class competition.
