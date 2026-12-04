# Where decisions are taken

The table lists, in the order of the analysis, the decisions that remove or keep something, the parameter, the function where it applies, and the symptom of a bad value. Defaults and the complete list are in the parameter tables (next chapter). Every function named here was checked to exist by the build script.

@@decisions@@

## Reading a failure backwards

| Symptom | First places to look |
|---|---|
| no peak in an image | `NumberMaxofFits` exceeded, background, `Saturation_value` |
| few spots indexed, many strong spots left | calibration, `AngleTolLUT`, `e_max`, wrong material |
| random orientations ("salt and pepper") | `MinimumNumberMatches`, `solution_criteria`, `MinimumMatchingRate` |
| same grain appears twice | `symmetry`, `duplicate_angle`, `DUPLICATE_ANGLE` |
| many valid grains in a grain-cluster refinement but long | `min_rate` too low |
| strain noisy and not random | spread of the spots, `spot_rejection`, calibration |
| grains above the depth zero | `clean_observations()`, depth range per material |
| spots without depth | `max_mismatch`, `ybeam_range`, `skip_images`, `.calib` |
| smeared reconstruction | `wire_positions: corrected`, `wire_motion()` |
| inferred depth no better than the baseline | `min_spots`, missing harmonics, wrong coating |
