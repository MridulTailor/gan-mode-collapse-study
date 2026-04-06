# GAN Mode Collapse Analysis

A PyTorch project evaluating several Generative Adversarial Network (GAN) architectures and objective functions on a multimodal 2D toy dataset (8-mode Gaussian ring). 

The goal of this project is to explore and mitigate "mode collapse"—a common failure mode where standard GANs only generate a subset of the true data distribution.

## Investigated Architectures and Objectives
1. **Vanilla GAN (Saturating Loss)**
2. **Vanilla GAN (Non-Saturating Loss/NS-GAN)**
3. **Wasserstein GAN (WGAN) with RMSProp optimizer**
4. **Wasserstein GAN (WGAN) with Adam optimizer**

## Features and Insights
- **Mode Coverage Tracking**: The training loop actively monitors how many of the 8 Gaussian target modes the generator covers throughout the training process.
- **Decision Boundary Visualization**: Exposes the discriminators' evaluation landscape dynamically with countour heatmaps.
- **WGAN Stability**: Demonstrates the training stability enhancements of the Wasserstein distance (with Earth-Mover distance bounds) and weight-clipping over traditional JS-divergence approximations.

## Requirements
- PyTorch
- `numpy`, `matplotlib`, `seaborn`

## Usage
Run the main script to execute the training routines and generate visualization plots.
```bash
python main.py
```

The script will dump a series of PNG plots in the `outputs/` folder visualizing:

### Real Data Distribution
![](outputs/real_data.png)

### Mode Coverage Progress
![](outputs/cov_saturating.png)
![](outputs/cov_ns.png)

### Discriminator Landscapes
![](outputs/disc_heatmap_Saturating_GAN.png)
![](outputs/disc_heatmap_NS_GAN.png)

### Training Loss Curves
![](outputs/loss_vanilla_sat.png)
![](outputs/loss_wgan_adam.png)

### Final Architecture Comparisons
![](outputs/fig2_comparison.png)

### Seed Robustness Grid
![](outputs/fig3_seed_grid.png)
