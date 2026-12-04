# Glossary

**Abacus** — plot of the image index of the dips against pixel Y; one line per wire, shifted for a deeper source.

**Archipelago** — group of touching spots, reconstructed together.

**B0** — upper triangular matrix of the reciprocal vectors of the reference cell.

**Baseline** — in the depth inference, the median depth of all patterns: the trivial guess to beat.

**Box (probe box)** — pixels of the detector averaged into the signal of a spot.

**Candidate** — orientation matrix proposed by the pair recognition, before refinement.

**CCDLabel** — key of the detector description (`dict_CCD`).

**Censored inference** — use of the spots expected and not detected (`cens`).

**Central spot** — spot of set A.

**Clear gap** — empty band beside the zone line that gives the energy scale of an unknown cell.

**Cluster (grain-cluster)** — set of matrices of neighbouring points with close orientations; a set of reflections in spot clusters.

**Completeness** — fraction of the expected spots that are observed.

**Core** — volume of the sample crossed by the beam of one wire scan.

**`.cor`** — peak list with 2θ, χ and the calibration.

**DAXM** — differential aperture X-ray microscopy: depth resolution with a scanned wire.

**Depth layer** — group of spots of a wire scan at similar `ybeam`.

**Depth segment** — interval of depth of a spot, where its depth profile is high.

**Deviatoric strain** — strain without its hydrostatic part; the only one measured by Laue.

**Dip** — drop of the intensity of a spot while a wire masks it; entry and exit edges.

**Dominant grain** — grain with most indexed spots at a map point; g0 of the refined folders.

**Envelope** — line of the shallowest sources of a wire in the abacus; also the outline of a grain.

**Extinction rule** — systematic absences of a material.

**FiLM** — feature-wise modulation of a network by external parameters.

**Footprint** — map points where a grain is seen.

**GROD** — grain reference orientation deviation.

**Harmonics** — reflections n (hkl) of one direction, superimposed in one spot.

**hklclassifier** — network that recognises the hkl of a spot.

**IPF** — inverse pole figure.

**Jaccard index** — common / union.

**KAM** — kernel average misorientation.

**LMedS** — least median of squares.

**LT, LT2** — LaueTools laboratory frames (beam along x, along y).

**LUT** — look-up table of angles between reciprocal directions.

**Map grain** — grain completed over a whole map.

**Matching rate** — percentage of simulated spots matched with measured ones.

**MLEM** — maximum likelihood expectation maximisation.

**Monitor** — counter of the incident flux.

**NNLS** — non-negative least squares.

**Observation** — a grain indexed in one layer of one core.

**Occupancy** — fraction of the map points where a spot has a peak; also the matrix reflections × voxels of the spot clusters.

**Parameters cell** — first code cell of a notebook, tagged `parameters` for papermill.

**pixDev (pixel deviation)** — distance between measured and calculated spot position.

**Quadruplet** — four spots that determine a matrix without fit; κ, its error amplification.

**Quick DAXM** — depth of spots from their dips without reconstruction.

**Reflection (spot clusters)** — spots at the same pixel in several scans.

**Reliability index** — number between 0 and 1 from the number of spots and the pixel deviation.

**Representative matrix** — mean orientation of a grain-cluster.

**Screening** — fast matching of all the clusters on all images.

**Seed** — point indexed from scratch, or starting matrix.

**Set A, set B** — spots of the pairs used for the recognition.

**Spectral depth, survival depth** — depths of a grain from the intensities, from the presence of its spots.

**Spot rejection** — removal of suspicious spots before the final fit.

**Stage 2** — grain-cluster refinement on all the images.

**Stack** — grains crossed by the beam at one map point, in depth order.

**Transmission** — fraction of the intensity that passes the wires.

**UB** — orientation and distortion matrix, q = UB B0 (hkl).

**Unresolved** — intensity whose depth is not determined by the wire scan.

**Wire parameters** — `h`, `p0`, `f1`, `f2`, `R`; `u1`, `u2` for the trajectory.

**ybeam** — position of a source along the beam.

**Zone axis** — direction common to several lattice planes; their spots are aligned in gnomonic projection.
