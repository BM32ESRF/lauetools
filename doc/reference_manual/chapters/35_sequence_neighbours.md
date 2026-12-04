# Sequences of materials

## Principle

A sequence is a list of steps; each step indexes grains of one material, with its own parameters, on the spots not yet indexed. Typical uses: a substrate then a film, several phases, one material with a strict then a loose search.

:::fig f_sequence

## Strategies

| `strategy` | Behaviour | Stops when |
|---|---|---|
| `ordered` | steps one after the other, each up to `nbGrainstoFind` | `next` rule (`always`, `if_found`, `if_not_found`) |
| `round_robin` | one grain of each step per round; a step without kept grain is abandoned | a round adds fewer than `min_gain_indexed_spots` spots |
| `best_of` | one grain searched with each step on the same spots; the best is kept (`best_of_criterion`) | the best adds fewer than `min_gain_indexed_spots` spots |

`max_grains` stops everything; `max_grains_per_material` is a number or one value per material, e.g. `{Cr: 3, Zr: 5}`.

## Acceptance of a grain

`accept: {min_nb_indexed, min_matching_rate, max_pixdev}` in each step. All conditions must be fulfilled. With `remove_spots: true` a spot belongs to one grain only.

```yaml
sequence:
  strategy: ordered
  max_grains_per_material: {Cr: 3, Zr: 5}
  steps:
  - {name: coating, key_material: Cr, nbGrainstoFind: 3, accept: {min_nb_indexed: 15}}
  - {name: bulk, key_material: Zr, nbGrainstoFind: 5, accept: {min_nb_indexed: 15}}
```

> **Advice.** For a coated material, index the coating first, then the bulk on the remaining spots. For the depth layers of a wire scan, search the coating material only in the depth range where it exists.

`.fit` files are written in `fitfiles_{folder}` of each step. Notebooks `1b` (substrate) and `1c` (several materials); `1c` compares the three strategies on a test image.

# Indexing guided by the neighbours

## Principle

Checking and refining a matrix takes seconds, searching from scratch a large cell takes minutes. Neighbouring points of a map mostly share the same grains. Seeds are indexed from scratch; every other point first tries the matrices of the accepted points around, then a library of the orientations of the map, then given reference matrices.

:::fig f_neighbours

## Decisions

| Parameter | Default | Role |
|---|---|---|
| `seed_grid`, `seed_step`, `seed_spacing`, `seed_images` | rectangular, 10 points | where the seeds are; a rectangular grid with `seed_step = 2 x radius` puts a seed within `radius` of every point |
| `radius` | 2 points | neighbours tried, nearest first |
| `library_size` | 20 | most frequent orientations tried |
| `max_candidates` | 8 | limit of the candidates of a point |
| `check_angle_tol`, `check_min_matching_rate` | null | fast check of the raw matrix; null means the tolerance and rate of the indexing |
| `min_nb_matches` | 30 | indexed spots needed to accept after refinement |
| `min_matching_rate` | 0 % | same, matching rate |
| `dispatch` | `front` | points next to the most accepted points first; `tiles`: map tiles |
| `front_attempts` | 2 | a point without accepted guess is deferred this number of times before indexing from scratch |
| `library_refresh` | 60 s | reading of the library written by the other processes |
| `seeds_file` | null | validated seeds: the seed pass is skipped |

Candidates closer than 0.5° are tested once. The matrices are shared through files (`ub_store`), so that several nodes work together.

> **Risk.** A wrong seed propagates. Validate the seeds first (step 2 of notebook `1d`): `min_nb_matches` is the guard, and `solution_criteria` adds a stricter one.
