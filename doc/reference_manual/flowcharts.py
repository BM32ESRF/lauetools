"""Flowcharts of the reference manual (graphviz). Node kind = first letter of its name:
i input, o output, p process, d decision (with its parameters), s store (files), n note."""
import subprocess
from pathlib import Path

STYLE = {'i': 'shape=parallelogram fillcolor="#dbe9f6" color="#2b6cb0"', 'o': 'shape=parallelogram fillcolor="#dff2e1" color="#2f855a"',
         'p': 'shape=box style="filled,rounded" fillcolor="#f7f7f7" color="#555555"',
         'd': 'shape=diamond fillcolor="#fdeecb" color="#b7791f" margin="0.02,0.02"',
         's': 'shape=cylinder fillcolor="#e9e3f5" color="#6b46c1"', 'n': 'shape=note fillcolor="#fffbe6" color="#999999"'}
FLOWS = {}


def F(name, caption, nodes, edges, rankdir='TB', extra=''):
    FLOWS[name] = (caption, nodes, edges, rankdir, extra)


def to_dot(name):
    caption, nodes, edges, rankdir, extra = FLOWS[name]
    out = [f'digraph G {{ rankdir={rankdir}; nodesep=0.28; ranksep=0.32; {extra}',
           'node [fontname="DejaVu Sans" fontsize=10 style=filled penwidth=1.1]; edge [fontname="DejaVu Sans" fontsize=9 color="#444444" arrowsize=0.7];']
    for line in nodes.strip().split('\n'):
        key, label = [x.strip() for x in line.split(':', 1)]
        label = label.replace('"', "'").replace('|', '\\n')
        out.append(f'{key} [label="{label}" {STYLE[key[0]]}];')
    for line in edges.strip().split('\n'):
        line = line.strip()
        if not line:
            continue
        chain, _, lab = line.partition(' / ')
        attr = f' [label=" {lab.strip()} "]' if lab else ''
        out.append(chain.replace('>', '->') + attr + ';')
    return '\n'.join(out) + '\n}'


def render(folder):
    folder = Path(folder)
    for name in FLOWS:
        dot = to_dot(name)
        (folder / f'{name}.dot').write_text(dot)
        for fmt, opt in (('svg', []), ('png', ['-Gdpi=170'])):
            subprocess.run(['dot', f'-T{fmt}', *opt, '-o', str(folder / f'{name}.{fmt}')], input=dot, text=True, check=True)


F('f_global', 'Global data flow of LaueTools 3.3, from detector images to grain maps and 3D microstructures', '''
i_img: RAW_DATA images|(2D map: one image per point)
i_wire: RAW_DATA images|(wire scan: one image per wire position)
i_det: .det calibration|dd xcen ycen xbet xgam
p_ps: peak search|peaksearch_batch
s_cor: .cor peak lists|2theta chi X Y I
p_gi: grain imaging without indexing|grainimaging
p_ix: indexing + strain refinement|indexing_batch, indexing_sequence,|indexing_neighbours, indexing_pairs_refine
s_fit: .fit files per grain|hkl, UB, strain
p_pp: post-processing maps|fitfilereader, ipfmap
p_seg: segmentation|orientationclustering
p_csr: grain-cluster refinement|cluster_strain_refinement
s_ref: fitfiles_(material)_refined
p_gst: completion + 3D stacking|grain_stacking
p_int: depth from intensities|Daxm/intensity_depth
p_wc: wires calibration|daxm notebook 1
p_qd: quick DAXM|Daxm/quickdaxm
p_rec: depth reconstruction|Daxm/daxmrec
p_g3: 3D grains|Daxm/grains3d
p_sc: spot clusters|Daxm/spotclusters
o_maps: maps, statistics, reports
o_3d: 3D microstructures
''', '''
i_img > p_ps
i_det > p_ps
p_ps > s_cor > p_ix > s_fit
i_img > p_gi > o_maps
s_fit > p_pp > o_maps
s_fit > p_seg > o_maps
p_seg > p_csr > s_ref > p_pp
p_seg > p_gst > o_3d
s_fit > p_int > o_3d
i_wire > p_wc > p_qd
i_wire > p_qd > p_g3 > o_3d
p_qd > p_rec > p_g3
p_qd > p_sc > o_3d
''')
F('f_layers', 'Software layers: what calls what', '''
p_nb: notebooks (papermill parameters cell)
p_gui: GUI/ (wxPython) and FileSeries/
p_wf: workflow layer|map_workflow, daxm_workflow, reports,|scripts/workflows, scripts/workflowlauncher
p_ba: batch layer (YAML)|peaksearch_batch, indexing_batch,|indexing_sequence, indexing_neighbours,|indexing_pairs_refine, cluster_strain_refinement
p_an: analysis layer|orientationclustering, ipfmap, grain_stacking,|grainimaging, spot_selection, unknowncell, Daxm/*
p_ml: learning layer (optional torch)|hklclassifier, lauenngpu,|matchingrate_gpu, lmeds_gpu
p_co: core|lauecore, LaueGeometry, CrystalParameters,|indexingAnglesLUT, indexingSpotsSet, matchingrate, FitOrient
p_io: input / output|IOimagefile, readmccd, IOLaueTools, fitfilereader,|dict_LaueTools + materials.yaml
''', '''
p_nb > p_wf
p_gui > p_co
p_wf > p_ba
p_nb > p_ba
p_ba > p_an
p_ba > p_ml
p_ba > p_co
p_an > p_co
p_ml > p_co
p_co > p_io
''')
F('f_notebooks', 'Map of the notebooks: order of use and files exchanged', '''
p_q: 0_quickstart/laue_maps_quickstart|(everything in one notebook)
p_p: 2_peaksearch/peaksearch_map
p_m: 1_optional_mosaicgrainimaging/mosaic_grainimaging
p_1: 01_index_refine
p_1b: 01b_index_refine_substrate
p_1c: 01c_index_refine_multimaterials
p_1d: 01d_index_refine_neighbours
p_12: x12_unknown_cell_four_spots
p_11: x11_rerun_stage2_maps|x10, x10b hardware benchmarks
p_2: 02_postprocess_maps
p_3: 03_segmentation_grains
p_4: 04_grains_depth_stacking
p_s: x_spotshape/rotation_axes_from_spot_shapes
p_si: x_simulation/laue_from_hkl_intensity|x_simulation/slip_system_nn
p_d1: x_daxm/1_wires_calibration
p_d2: x_daxm/2_quick_daxm
p_d3: x_daxm/3_quick_daxm_grid
p_d4: x_daxm/4_daxm_reconstruction
''', '''
p_q > p_p
p_q > p_m
p_p > p_1 / .cor
p_p > p_1b / .cor
p_p > p_1c / .cor
p_p > p_1d / .cor
p_p > p_12 / .cor, no cell known
p_1 > p_2 / .fit
p_1b > p_2
p_1c > p_2
p_1d > p_2
p_1 > p_11
p_11 > p_2 / refined .fit
p_2 > p_3 > p_4
p_1 > p_s / .fit + image
p_si > p_s
p_d1 > p_d2 / .calib
p_d2 > p_d3 > p_d4
''')
F('f_start', 'Start of a map notebook: how the configuration of the map is found (MapStart)', '''
i_set: parameters cell|CONFIG, BROWSE_CONFIGS, EXP_ID, SCAN_FILTER, SCAN_INDEX
d_c: CONFIG|given?
d_b: BROWSE_CONFIGS?
p_menu: YamlBrowser|menu of the YAML files
p_tab: list_maps() / list_scans()|table of the BLISS scans
d_i: SCAN_INDEX|given?
p_pick: menu of the table
d_y: configs/*.yaml|exist?
p_make: make_configs()|DETFILE 'auto' = last .det before the map
p_load: load_config() + check_config()|unknown keys are errors
o_cfg: cfg of the map
''', '''
i_set > d_c
d_c > p_load / yes
d_c > d_b / no
d_b > p_menu / True
p_menu > p_load
d_b > p_tab / False
p_tab > d_i
d_i > p_pick / None
d_i > d_y / given
p_pick > d_y
d_y > p_load / yes
d_y > p_make / no
p_make > p_load > o_cfg
''')
F('f_peaks', 'Peak search of one image, with the decision parameters', '''
i_im: image|CCDLabel
p_bg: background|background, formulaexpression
d_m: local_maxima_search_method
p_0: 0 threshold|IntensityThreshold
p_1: 1 shifted arrays|PixelNearRadius
p_2: 2 convolution|thresholdConvolve, paramsHat
d_n: candidates <=|NumberMaxofFits?
o_none: no peak
p_fit: fit of each candidate|boxsize, fit_peaks_gaussian, xtol
d_ok: FitPixelDev, PeakSizeRange,|MinIntensity, Saturation_value,|reject_negative_baseline ok?
p_rm: peak left out
d_bl: near gap (npixels), blacklist_file|(maxPixelDistanceRejection),|exclusion_boxes?
o_dat: .dat peak list
d_det: detfile?
o_cor: .cor (2theta, chi)
''', '''
i_im > p_bg > d_m
d_m > p_0
d_m > p_1
d_m > p_2
p_0 > d_n
p_1 > d_n
p_2 > d_n
d_n > o_none / no
d_n > p_fit / yes
p_fit > d_ok
d_ok > p_rm / no
d_ok > d_bl / yes
d_bl > p_rm / yes
d_bl > o_dat / no
o_dat > d_det
d_det > o_cor / yes
''')
F('f_indexspots', 'Indexing of one image from scratch or from known orientations (indexingSpotsSet.IndexSpotsSet)', '''
i_cor: .cor spots
d_stop: spots left <= 3, or|nbGrainstoFind reached?
o_end: result
d_prev: known UB to test?|(usepreviousUB)
p_test: AssignHKL of next known UB|MATCHINGRATE_ANGLE_TOL, e_max_MR
d_mr: rate >|MinimumMatchingRate?
d_inh: skipindexing?
p_A: spots set A|'central spots indices'
p_B: spots set B|MAXINDEXPROBED or 'spots set B'
p_lut: pair angle looked up in the LUT|nlutmax, AngleTolLUT
p_cand: candidate UB and their matching rate|MATCHINGRATE_ANGLE_TOL, e_max_MR
d_best: matches >= MinimumNumberMatches?|stop at stop_Nb_Matches
p_ref: refinement steps|(next flowchart)
d_ok: all steps passed?
o_fit: _g(k).fit written|its spots leave the list
''', '''
i_cor > d_stop
d_stop > o_end / yes
d_stop > d_prev / no
d_prev > p_test / yes
p_test > d_mr
d_mr > p_ref / yes
d_mr > d_prev / no, next
d_prev > d_inh / none left
d_inh > o_end / true
d_inh > p_A / false
p_A > p_B > p_lut > p_cand > d_best
d_best > o_end / none
d_best > p_ref / best UB
p_ref > d_ok
d_ok > o_fit / yes
o_fit > d_stop / next grain
d_ok > d_stop / no, known UB
d_ok > o_end / no, from scratch
''')
F('f_refine', 'Refinement steps of one grain and acceptance of the solution', '''
i_ub: starting UB
p_steps: steps: 'list matching tol angles'|or refinement_steps
p_link: link spots closer than tol|step 1: e_max_MR, next: e_max
p_fit: 8 parameter fit (FitOrient)|5 strain + 3 rotations|UseIntensityWeights, nbSpotsToIndex, depth
p_rel: links again with the refined UB
d_min: rate >= MatchingRate_List,|nb >= min of the step,|(rate > 10 % or nb >= 6)?
d_last: last step?
o_no: grain dropped
p_str: deviatoric strain, lattice parameters,|full strain (stress_zz = 0)
d_crit: solution_criteria?|verify_solution()
d_pass: nb of spots and|solution_max_pixdev ok?
d_rej: solution_reject?
o_fit: .fit file
''', '''
i_ub > p_steps > p_link > p_fit > p_rel > d_min
d_min > o_no / no
d_min > d_last / yes
d_last > p_link / no, smaller tol
d_last > p_str / yes
p_str > d_crit
d_crit > o_fit / none
d_crit > d_pass / given
d_pass > o_fit / yes
d_pass > d_rej / no
d_rej > o_no / true
d_rej > o_fit / false, reported
''')
F('f_setA', "Choice of the spots set A: providers of 'central spots indices'", '''
i_sp: spots not yet indexed
d_c: 'central spots indices'
p_n: n, 'to12', list|most intense or given spots
p_z: zones|rank_spots_by_zones()|'proposal zones tol'
p_t: triplets|rank_spots_by_triplets()|'proposal triplets tol'
p_ne: neighbours|rank_spots_by_neighbours()|network of unknowncell
p_h: hklclassifier|propose_for_spotsset()|'proposal model', 'proposal min score',|'proposal max index sum'
p_mix: union for zones+triplets,|intense+neighbours
d_2: at least 2|proposed?
p_fb: fallback:|most intense spots
o_A: set A (set B = set A|if 'spots set B' is null)
''', '''
i_sp > d_c
d_c > p_n
d_c > p_z
d_c > p_t
d_c > p_ne
d_c > p_h
p_z > p_mix
p_t > p_mix
p_ne > p_mix
p_mix > d_2
p_h > d_2
d_2 > o_A / yes
d_2 > p_fb / no
p_fb > o_A
p_n > o_A
''')
F('f_hklnet', 'hkl classifier: from a spot to its hkl class, in-plane angle and orientation', '''
i_q: spots (2theta, chi)
p_nb: neighbours within rho_max = 16 deg|gnomonic plane of the spot
d_vis: visible fraction >=|min_visible (0.9)?
n_skip: neighbour only, not queried
p_img: polar image 32 rho x 72 phi|+ detector visibility mask
p_cnn: circular convolutions along phi|(rotation equivariant)
p_cond: FiLM: 2theta, chi, Emin, Emax
o_cls: hkl class probabilities
o_psi: in-plane angle psi
o_same: same-grain probability|of each neighbour
o_A: set A: score >= min_score,|index sum <= max_index_sum
p_or: orientation candidates|from one spot
p_vote: votes within vote_tol
d_acc: min_matched, min_matching_rate,|min_significance?
o_gr: grains (U)
''', '''
i_q > p_nb > d_vis
d_vis > n_skip / no
d_vis > p_img / yes
p_img > p_cnn
p_cond > p_cnn
p_cnn > o_cls
p_cnn > o_psi
p_cnn > o_same
o_cls > o_A
o_cls > p_or
o_psi > p_or
p_or > p_vote > d_acc
d_acc > o_gr / yes
''')
F('f_pairs', "Strategy 'pairs, then refine' (indexing_pairs_refine)", '''
i_map: .cor files of the map
i_mod: one classifier per material
p_pred: hkl predictions, main process|GPU, nspots
p_img: one process per image
p_mat: next material of sequence
p_pair: pairs among n_top spots|min_score, pair_tol
p_uba: UB of each pair, spots matched|ang_tol, min_matches
p_ref: refinement of the seeds|skipindexing: true
d_acc: accept:|min_nb_indexed?
d_fb: grains missing|and fallback?
p_A: set A step (same classifier)
d_more: other material?
s_fit: pairs_refine/fitfiles_(material)
o_rep: records.json, report
''', '''
i_map > p_pred
i_mod > p_pred
p_pred > p_img > p_mat > p_pair > p_uba > p_ref > d_acc
d_acc > d_fb
d_fb > p_A / yes
d_fb > d_more / no
p_A > d_more
d_more > p_mat / yes
d_more > s_fit / no
s_fit > o_rep
''')
F('f_sequence', 'Sequences of indexing steps: the three strategies (indexing_sequence)', '''
i_sp: spots of one image, steps
d_s: strategy
p_o: ordered|step by step, up to nbGrainstoFind
p_r: round_robin|one grain per step and round
p_b: best_of|one grain searched with each step,|best_of_criterion keeps one
p_g: candidate grain
d_a: accept: min_nb_indexed,|min_matching_rate, max_pixdev
d_l: max_grains,|max_grains_per_material,|min_gain_indexed_spots
p_k: grain kept; spots removed|(remove_spots)
d_n: next: always,|if_found, if_not_found
o_f: fitfiles_(folder) per step
''', '''
i_sp > d_s
d_s > p_o
d_s > p_r
d_s > p_b
p_o > p_g
p_r > p_g
p_b > p_g
p_g > d_a
d_a > d_l / accepted
d_a > d_n / rejected
d_l > p_k / within limits
d_l > o_f / limit reached
p_k > p_g / next grain
p_k > d_n
d_n > p_g / next step
d_n > o_f / stop
''')
F('f_neighbours', 'Indexing guided by the neighbours (indexing_neighbours)', '''
i_map: map points
p_seed: seeds: seed_grid, seed_step or|seed_spacing, seed_images
p_scr: seeds indexed from scratch
s_ub: ub_store: UB per image|and library
p_next: next point, dispatch front or tiles
p_cand: candidates: points within radius,|library (library_size), reference_UBs|at most max_candidates
d_raw: raw check: check_angle_tol,|check_min_matching_rate
p_ref: refinement, same steps|as from scratch
d_acc: >= min_nb_matches and|>= min_matching_rate?
d_def: attempts <|front_attempts?
p_defer: deferred
p_fs: indexed from scratch|(new orientation in library)
o_fit: .fit files
''', '''
i_map > p_seed > p_scr > s_ub > p_next > p_cand > d_raw
d_raw > p_ref / pass
d_raw > p_cand / fail, next candidate
p_ref > d_acc
d_acc > o_fit / yes
o_fit > s_ub
d_acc > d_def / no
d_def > p_defer / yes
p_defer > p_next
d_def > p_fs / no
p_fs > o_fit
''')
F('f_unknown', 'Unknown cell from one Laue pattern: four-spot method (unknowncell)', '''
i_q: unit q vectors, sorted by intensity|one grain, good calibration
p_rank: ranking: zone lines + empty|5 deg neighbourhood (network)
p_choose: choose_spots: nb_top,|max_per_zone
p_quad: quadruplets A B C D|A, B, C basis; D = (a b c), |a| <= max_coef
p_super: sub and superlattices|index <= 4
p_score: Jaccard index over the|energy cutoff
p_ref: refinement of the nb_refined best
p_scale: absolute scale: clear gaps|of the zones = emax
p_sym: conventional cell (2-fold axes)
o_cell: cell, UB, B0, system, score
'''.replace('|a| <=', 'abs <='), '''
i_q > p_rank > p_choose > p_quad > p_super > p_score > p_ref > p_scale > p_sym > o_cell
''')
F('f_segment', 'Segmentation of an orientation map (orientationclustering)', '''
i_fit: .fit files of the map
p_rot: UB to nearest rotation (polar)
p_sym: symmetry operators|symmetry: auto / material / none
p_pairs: pairs at same or neighbouring points|connectivity_type
d_th: misorientation <|threshold, same material?
p_link: linked
p_cc: connected components
d_sz: size >= min_cluster_size?
o_cl: clusters (grains), reference matrix
p_kam: KAM: max_angle, connectivity
p_grod: GROD: reference
p_bnd: boundaries, pairs, sigma 3
o_map: maps and tables
''', '''
i_fit > p_rot > p_sym > p_pairs > d_th
d_th > p_link / yes
p_link > p_cc > d_sz
d_sz > o_cl / yes
o_cl > p_kam
o_cl > p_grod
o_cl > p_bnd
p_kam > o_map
p_grod > o_map
p_bnd > o_map
''')
F('f_stage2', 'Grain-cluster refinement on all the images of a map (stage 2, cluster_strain_refinement)', '''
i_fit: .fit files of the indexing (read only)
i_cor: .cor files of all the images
p_cl: clustering: threshold,|min_cluster_size scaled by step area
p_rep: mean orientation of each cluster|+ local matrices
p_scr: screening: clusters x images|ang_tol, emax_screen (GPU if any)
d_k: matches >= min_matches and|rate >= min_rate?
n_drop: pair not refined
p_ref: refine_grains(): local matrix first,|else mean orientation
d_rej: spot_rejection?
p_rejs: outliers rejected, refit|(spot rejection flowchart)
p_val: valid: spots >= MIN_SPOTS,|pixdev <= MAX_PIXDEV
p_dup: duplicates: DUPLICATE_ANGLE
o_tab: grains_(material).csv, summary.json,|two times, report
s_ref: fitfiles_(material)_refined|g0 = dominant grain
''', '''
i_fit > p_cl > p_rep > p_scr
i_cor > p_scr
p_scr > d_k
d_k > n_drop / no
d_k > p_ref / yes, or point of the cluster
p_ref > d_rej
d_rej > p_rejs / method
d_rej > p_val / None
p_rejs > p_val > p_dup > o_tab
p_dup > s_ref
''')
F('f_reject', "Rejection of suspicious spots, method 'lmeds+rls' (spot_selection)", '''
i_g: indexed spots of one grain-image
p_ls: least squares, all spots|8 parameters
p_q: nb_quads random quadruplets|analytic UB.B0 of each
p_k: nb_lmeds best conditioned|(smallest kappa)
p_med: solution of smallest median|distance to all the spots
d_out: distance > max(k x scale,|min_threshold_px)?
p_lim: at most max_removed,|>= min_spots kept
p_refit: least squares on the kept spots
p_recl: all spots judged again|from this fit
d_same: kept set unchanged|or 6 refits?
o_k: kept spots, refit in LaueTools
''', '''
i_g > p_ls > p_q > p_k > p_med > d_out
d_out > p_lim / yes
d_out > p_refit / no
p_lim > p_refit > p_recl > d_same
d_same > p_refit / no
d_same > o_k / yes
''')
F('f_complete', 'Grains completed over a map, then stacked in 3D (grain_stacking)', '''
i_seg: grains of the segmentation
i_cor: .cor files of the map
p_comp: complete_grains(): refine each grain|on ALL images, min_size, start
d_acc: min_nb_indexed, max_pixdev,|max_misorientation ok?
p_dup: duplicates: duplicate_angle
o_mg: MapGrains: footprints
p_surv: survival depth: expected spots|found vs energy
p_spec: spectral depth: intensities vs|mu(E) and exit path
p_sign: estimate_beam_sign()
p_fit: fit_stacking(): capped Laguerre cells|lam_depth, n_sweeps, steps
d_iou: IoU of projections|acceptable?
o_3d: Stacking3D: labels, depth intervals
n_w: more sweeps, other geometry,|merge grains
''', '''
i_seg > p_comp
i_cor > p_comp
p_comp > d_acc
d_acc > p_dup / yes
p_dup > o_mg
o_mg > p_surv
o_mg > p_spec
o_mg > p_sign
p_surv > p_fit
p_spec > p_fit
p_sign > p_fit
p_fit > d_iou
d_iou > o_3d / yes
d_iou > n_w / no
''')
F('f_intensity', 'Depth of a grain from the intensities of its Laue spots (intensity_depth)', '''
i_fit: .fit spots: hkl, E, I, angles
p_h: harmonics(): order up to max_order,|structure factors, attenuation, exit path
d_gt: depths known (DAXM)?
p_cal: calibrate(): spectrum S(E) on knots,|coating thickness (smooth, f_scale)
p_miss: missing_spots(): expected,|not detected (tolerance, gap_margin)
p_det: calibrate_detection():|threshold, width, eps
p_self: self_calibrate(): free scales,|n_iter iterations
p_inf: infer(): grid z1 x thickness|delta (Huber), min_spots
o_abs: abs: calibrated scale
o_rel: rel: free scale per pattern
o_cen: cens: detected + missing spots
p_cv: cross_validate(): folds of|grid columns
o_sc: scores(): MAE, bias, Spearman
o_3d: inferred_observations() and|reconstruct(): 3D grains
''', '''
i_fit > p_h > d_gt
d_gt > p_cal / yes
d_gt > p_self / no
p_cal > p_miss > p_det > p_inf
p_self > p_inf
p_cal > p_cv > o_sc
p_inf > o_abs
p_inf > o_rel
p_inf > o_cen
o_abs > o_3d
o_rel > o_3d
o_cen > o_3d
''')
F('f_wires', 'Calibration of the wires (daxm notebook 1)', '''
i_scan: wire scan (Ge or the sample)
i_det: .det file
d_m: CRUDE_METHOD
p_dips: dips (Ge): sources at ybeam = 0|wires_from_dips()
p_env: envelope (sample): shallowest|sources = 0, wires_from_envelope()
p_fl: fluorescence dips|wires_from_fluo()
p_ref: former calibration moved|wires_from_reference()
p_bands: bands of dips to wires|nb_wires, min_dips
p_fit: fit of var = h, p0, f1, R|(f2 per wire; u1, u2 common)
d_f: fine calibration?
p_fine: fluorescence refinement|fluo_element, fluo_thickness, fluo_layer
o_cal: .calib file|excluded_wires
''', '''
i_scan > d_m
i_det > d_m
d_m > p_dips / dips
d_m > p_env / envelope
d_m > p_fl / fluo
d_m > p_ref / reference
p_dips > p_bands
p_env > p_bands
p_fl > p_bands
p_bands > p_fit
p_ref > p_fit
p_fit > d_f
d_f > p_fine / yes
p_fine > o_cal
d_f > o_cal / no
''')
F('f_quick', 'Quick DAXM: depth of each Laue spot from the dips of its intensity', '''
i_im: images of the wire scan
i_c: .calib and .det files
p_sp: spots in the max projection|spots_threshold, spots_max_number,|background_size, gap_margin
p_pr: profile of each spot: probe box - border|boxsize, boxsize_probe (or rois)
p_dip: dips: low_fraction, min_edge_fraction,|min_snr, min_signal, min_width,|edge_window, skip_images
p_edge: entry and exit edges at half height|onset_fraction
p_wire: wire tangent to the ray: ybeam|of each edge and wire
d_w: ybeam in ybeam_range and|entry-exit <= max_mismatch?
n_no: dip without depth
o_y: ybeam, depth, extent per spot
p_sl: slices: slice_step, slice_thickness,|slice_min_spots
o_cor: .cor per slice or per layer
p_ch: checks: wire_motion(), check_acquisition()
''', '''
i_im > p_sp > p_pr > p_dip > p_edge > p_wire
i_c > p_wire
p_wire > d_w
d_w > n_no / no
d_w > o_y / yes
o_y > p_sl > o_cor
p_pr > p_ch
''')
F('f_grid', 'Grid of wire scans to 3D grains (daxm notebook 3, grains3d)', '''
i_g: wire scans of a grid
p_run: run_quickdaxm_grid()|local or SLURM, scans_in_parallel
p_ck: grid_checks()
p_lay: depth layers: LAYER_BANDWIDTH,|LAYER_MIN_SPOTS, LAYER_PROMINENCE
p_ix: indexation of the layers
p_obs: grid_observations(): own depths|of each grain
p_cl: clean_observations(): min_spots,|max_pixdev, overlap
d_seg: segment_grains(): same material,|threshold, max_distance?
p_gr: 3D grain = connected group
p_vox: voxelize(): voxel, max_distance,|along_beam, smooth
o_h5: grains3d.h5
o_v: browsers, statistics
''', '''
i_g > p_run > p_ck
p_run > p_lay > p_ix > p_obs > p_cl > d_seg
d_seg > p_gr / yes
p_gr > p_vox > o_h5 > o_v
''')
F('f_spotclusters', '3D microstructure without indexing (spotclusters)', '''
i_qd: quick DAXM results of all the scans
p_prof: depth profile of each spot: bin_um, smooth
p_seg: depth segments: fraction, min_weight
p_ref: reflections: same pixel in all|the scans (tolerance)
p_occ: occupancy: scan x depth bin
p_sim: similarity: kind jaccard, cosine, overlap
p_cl: hierarchical clustering:|threshold, method, min_reflections,|min_scans, min_voxels
p_vox: voxels: min_fraction, min_spots
o_obs: observations (grains3d format)
o_3d: grains3d_spots.h5
o_cor: one clean .cor per cluster|(to index afterwards)
''', '''
i_qd > p_prof > p_seg > p_ref > p_occ > p_sim > p_cl > p_vox > o_obs > o_3d
p_cl > o_cor
''')
F('f_rec', 'Depth reconstruction around the spots (daxmrec)', '''
i_r: quick DAXM results, images, .calib
p_box: boxes and pixels of the spots:|boxsize, blob_*, box_min, box_max
p_mot: wire positions: wire_positions|motor or corrected, skip_images
p_col: pixels of the boxes in all images
p_bg: background linear along X in each row|background, bg_columns, bg_rows, bg_search
p_T: transmission of all the wires|ybeam_range, ybeam_step, oversampling, energy
d_mod: modulation >= min_modulation?
p_un: 'unresolved' term
p_nn: non negative least squares|per pixel
o_rec: rec.h5: intensity (pixel, depth)
p_cmp: compare_quickdaxm()
p_sl: write_depth_peaklists(): step,|thickness, min_fraction, min_spots
o_ix: .cor per slice, indexing,|3D grains
''', '''
i_r > p_box > p_col > p_bg > p_T > d_mod
i_r > p_mot > p_T
d_mod > p_nn / yes
d_mod > p_un / no
p_un > p_nn
p_nn > o_rec
o_rec > p_cmp
o_rec > p_sl > o_ix
''')
F('f_multigrain', 'Several grains per pattern without spot removal, refined on their own spots (multigrain)', '''
i_cor: .cor file of the image|(all the spots)
i_ref: candidates: screened grain-clusters,|neighbours' matrices, laws
p_cand: candidates closer than|same_candidate tested once
p_chance: chance level: random orientations|nb_chance, nsigma
d_new: best candidate explains enough|new spots? min_new, tol_match
p_keep: keep the grain; spots within|tol_exclusive are no longer new
d_max: max_grains reached?
p_set: best_setting: pseudo-symmetric|settings, pseudo_tol
p_ex: exclusive refinement: blacklist of spots|within tol_exclusive of another grain
p_lab: labels: label_angle, label_merge
o_fit: one .fit per grain (grain_###),|grains table, multigrain_refinement.json
''', '''
i_cor > p_chance
i_ref > p_cand > d_new
p_chance > d_new
d_new > p_keep / yes
p_keep > d_max
d_max > d_new / no
d_max > p_set / yes
d_new > p_set / no
p_set > p_ex > p_lab > o_fit
''')
F('f_imaging', 'Grain imaging without indexing (grainimaging)', '''
i_m: images of a map
p_roi: ROIs: picked, most intense peaks, grid
p_cnt: ROI counters of all the images
o_mos: mosaic
o_map: maps of ROI intensity
p_gr: find_grains(): ROIs lit at the same points
i_pk: peak lists of the map
p_cls: spot_classes(): constant,|intermittent, free spots
p_sg: spot_grains()
o_cor: .cor without constant spots|or with one grain only
''', '''
i_m > p_roi > p_cnt
p_cnt > o_mos
p_cnt > o_map
p_cnt > p_gr
i_pk > p_cls
p_cls > p_sg
p_cls > o_cor
p_sg > o_cor
''')
F('f_shape', 'Lattice rotations and slip systems from spot shapes (spotshape_rotations)', '''
i_s: image + .fit (UB, hkl)
p_roi: pixels of each spot
p_rot: pixel to rotation component|perpendicular to G
d_m: method
p_mom: rotation_moments(): second moments|(fast, maps)
p_tom: RotationTomography: MLEM|3D rotation density
p_mdf: misorientation distribution
p_slip: slip decomposition (NNLS)
o_ax: axes, angles, slip systems
''', '''
i_s > p_roi > p_rot > d_m
d_m > p_mom / fast
d_m > p_tom / full
p_mom > p_slip
p_tom > p_mdf > p_slip > o_ax
''')
F('f_gui', 'Main GUI: boards and the files they read and write', '''
p_main: mainGUI (lauetools)
p_pk: PeakSearchGUI
p_cal: DetectorCalibration
p_auto: AutoindexationGUI
p_man: ManualIndexFrame
p_sim: LaueSimulatorGUI
p_mat: MaterialsEditor
p_res: ResultsIndexationGUI
p_ref: PlotRefineGUI
p_shape: SpotShapeRotationsGUI
s_dat: .dat / .cor / .psp
s_det: .det
s_fit: .fit / .irp
s_yaml: materials.yaml
''', '''
p_main > p_pk > s_dat
p_main > p_cal > s_det
p_main > p_auto > p_res > p_ref > s_fit
p_main > p_man > p_res
p_main > p_sim
p_main > p_mat > s_yaml
s_dat > p_cal
s_dat > p_auto
s_det > p_auto
p_ref > p_shape
''')
F('f_slurm', 'Where a workflow runs: kernel, local job or SLURM', '''
i_w: step of a workflow
d_done: results already there|and not REDO?
o_load: results reloaded
d_ex: EXECUTION / resource
p_ker: this kernel: nb_cpus processes
p_loc: local job
p_slu: SLURM job: machine, nb_cpus,|time, mem_per_cpu, nchunks
d_gpu: GPU step?
p_gres: --gres on the GPU nodes
p_stat: status, resume after time limit
o_res: results in PROCESSED_DATA
''', '''
i_w > d_done
d_done > o_load / yes
d_done > d_ex / no
d_ex > p_ker / local, kernel
d_ex > p_loc / local job
d_ex > p_slu / slurm
p_slu > d_gpu
d_gpu > p_gres / yes
p_gres > p_stat
d_gpu > p_stat / no
p_stat > o_res
p_ker > o_res
p_loc > o_res
''')

if __name__ == '__main__':
    render(Path(__file__).parent / 'figures')
    print(len(FLOWS), 'flowcharts')
