# Simulation (LaueTools notebooks)

| notebook | purpose |
|---|---|
| `laue_from_hkl_intensity.ipynb` | Laue pattern (white beam) of an intensity distribution I(h, k, l) given at float positions of reciprocal space (diffuse scattering, mosaicity, strain gradients): projection on the detector with `lauecore.calcSpots_fromHKLlist()` |
| `slip_system_nn.ipynb` | activated slip system and misorientation from the shapes of 2 to 4 Laue spots of a grain of known UB: neural network (torch, optional extra `ml`) trained on simulated streaks |

Copy a notebook before running it (`NAME.local.ipynb` copies are not tracked by git).
