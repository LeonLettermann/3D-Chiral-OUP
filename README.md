# Three-dimensional chiral active Ornstein-Uhlenbeck model for helical motion of microorganisms

This repository contains the computational implementation and data analysis code for the paper:

**"Three-dimensional chiral active Ornstein-Uhlenbeck model for helical motion of microorganisms"**  
by Leon Lettermann, Falko Ziebert, Mirko Singer, Friedrich Frischknecht, and Ulrich S. Schwarz

## Overview

This repository implements a theoretical model for understanding the helical motion of microorganisms (such as bacteria, algae, and parasites like malaria sporozoites) in three-dimensional space. The model treats these organisms as chiral active particles with Ornstein-Uhlenbeck (OU) processes governing their rotational dynamics.

### Key Features

- **3D Chiral Active Particle Model**: Implementation of the stochastic differential equations for helical motion
- **Ornstein-Uhlenbeck Rotational Noise**: Models finite correlation times in torque generation
- **Analytical Solutions**: Theoretical predictions for mean trajectories and mean squared displacement (MSD)
- **Numerical Simulations**: JAX-based high-performance simulations with GPU acceleration

## Scientific Background

Active movement is essential for microorganism survival, enabling them to seek favorable conditions. Many microorganisms exhibit helical trajectories in 3D, including:
- Swimming bacteria (e.g., *E. coli*)
- Swimming algae
- Gliding parasites (e.g., malaria sporozoites)

Our model addresses the case where internal force-generation processes have finite correlation times, using an Ornstein-Uhlenbeck process to model torque fluctuations. This leads to helical trajectories that can be "straighter than a straight line" - achieving larger long-time mean squared displacement than non-rotating particles at the same propulsion speed.

## Repository Structure

```
├── README.md                 # This file
├── LICENSE                   # MIT License
├── environment.yml           # Conda environment specification
├── Examples.ipynb            # Jupyter notebook with usage examples
├── SimulationFunctions.py    # Core simulation functions
├── TheoreticalResults.py     # Analytical solution implementations
└── .git/                     # Git repository data
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (optional but recommended for performance)

### Environment Setup

1. Clone this repository:
```bash
git clone https://github.com/LeonLettermann/3D-Chiral-OUP.git
cd 3D-Chiral-OUP
```

2. Create and activate the conda environment:
```bash
conda env create -f environment.yml
conda activate JaxCOUP
```
Note: This installs a default JAX Version, for full support of your GPU follow the JAX installation guideline (https://docs.jax.dev/en/latest/installation.html).

### Key Dependencies
- **JAX**: High-performance numerical computing with GPU acceleration
- **diffrax**: Differential equation solving in JAX
- **NumPy**: Numerical computing
- **Matplotlib**: Plotting and visualization
- **Jupyter**: Interactive notebooks

## Usage

### Quick Start

Open and run the `Examples.ipynb` notebook to see the model in action:

```bash
jupyter notebook Examples.ipynb
```

### Basic Example

```python
import numpy as np
import SimulationFunctions as sim_funcs
import TheoreticalResults as theory_res
import matplotlib.pyplot as plt

# Define model parameters
params = {
    'OU_k': 0.2,    # OU potential strength
    'h': 0.3,        # Noise amplitude
    'Om0': 1.0,      # Mean angular velocity magnitude
    'alpha': np.pi/6 # Angle between velocity and angular velocity
}

# Set up time grid
t_max, n_t = 100, 2001
ts = np.linspace(0, t_max, n_t)

# Run simulations
results = sim_funcs.run_sims(params, ts, NSims=5, NCores=1)

# Compare with analytical predictions
msd_theory = theory_res.MSD(params, ts)
msd_simulation = np.mean(np.sum(results[:,:,3,:]**2, axis=2), axis=1)

# Plot results
plt.plot(ts, msd_theory, label='Theoretical MSD')
plt.plot(ts, msd_simulation, label='Simulated MSD')
plt.xlabel('Time')
plt.ylabel('Mean Squared Displacement')
plt.legend()
plt.show()
```

## Model Details

### Mathematical Framework

The model describes a particle with:
- Body-fixed translational velocity **V₀**
- Angular velocity **Ω** following an OU process around mean **Ω₀**

The equations of motion in the lab frame are:

```
dΩ = -k(Ω - Ω₀n₁)dt + h dΛ
dn₁ = (Ω × n₁)dt  
dn₂ = (Ω × n₂)dt
dr = (cos(α)n₁ + sin(α)n₂)dt
```

Where:
- `k` (OU_k): OU potential strength
- `h`: Noise amplitude  
- `α` (alpha): Angle between velocity and angular velocity
- `n₁, n₂`: Orientation vectors
- `dΛ`: 3D Wiener process

### Key Parameters

| Parameter | Symbol | Description |
|-----------|---------|-------------|
| `OU_k` | k | OU potential strength (1/time) |
| `h` | h | Noise amplitude (1/time^1.5) |
| `Om0` | Ω₀ | Mean angular velocity magnitude (1/time) |
| `alpha` | α | Angle between velocity and angular velocity (radians) |

## Functions Documentation

### SimulationFunctions.py

- `eom(t, x, params)`: Equations of motion for the system
- `run_sims(params, ts, NSims, NCores)`: Run multiple parallel simulations
- `build_eom_term(key, ts, NSims)`: Construct ODE solver terms
- `noise_amps(t, y, args)`: Noise amplitude matrices

### TheoreticalResults.py  

- `decay_eigval_units(params)`: Compute decorrelation eigenvalue λ
- `MSD(params, t)`: Mean squared displacement
- `mean(params, t)`: Mean trajectory
- `z_mean(params, t)`: Mean z-coordinate
- `MSD_large_t(params)`: Asymptotic diffusion constant


## Performance Notes

- Simulations are optimized with JAX for GPU acceleration
- Parallel execution across multiple CPU cores supported
- Typical simulation of 100 trajectories over 100 time units takes ~seconds to minutes on consumer grade hardware

## Citation

If you use this code in your research, please cite:

```bibtex
@article{lettermann2025chiral,
  title={Three-dimensional chiral active Ornstein-Uhlenbeck model for helical motion of microorganisms},
  author={Lettermann, Leon and Ziebert, Falko and Singer, Mirko and Frischknecht, Friedrich and Schwarz, Ulrich S.},
  journal={Physical Review Letters},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For questions about the model or code, please open an issue on GitHub or contact Leon Lettermann.
