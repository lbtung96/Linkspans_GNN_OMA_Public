# Population-trained graph neural network for modal identification of floating linkspan bridges

Code for [CITATION: paper reference to be added].

A graph neural network that identifies the first two bending and the first two torsion modes (B1, T1, B2, T2:
frequencies and mode shapes) of floating linkspan bridge decks from ambient-vibration records. Every network is trained
on a simulated population of 5500 linkspan decks (2 to 5 girders). Each simulated structure has its own excitation
record: 60 s of white support noise drawn from its own seed.

The paper's main network is an edge-attention graph network (`EdgeGATConv`). Its edge inputs are the 800-value complex
coherency between the two nodes plus the edge orientation (802 values). It is trained with a sign-invariant mode-shape
loss plus 0.25 x the frequency error. A GraphSAGE network is included for the architecture comparison.

## Requirements

- Python 3.11 (the results were produced with 3.11.6 on Windows).
- Exact package versions: `requirements_lock.txt` (CPU PyTorch 2.3.0, DGL 2.2.1, NumPy 1.26.4, SciPy 1.17.1, pandas 3.0.1,
  matplotlib 3.10.8). Install them into a fresh environment, for example `pip install -r requirements_lock.txt`
  (CPU wheels of PyTorch and DGL may need their own index URLs; see the PyTorch and DGL installation pages).
- CPU only. A GPU does not speed this model up.
- Memory: one N = 2000 training run holds about 7 GB of RAM. Do not run more than three at once on a 32 GB machine.
- Disk: the population and the excitation records take tens of GB.

## Repository layout

| Path | What it holds |
|---|---|
| `generate_population_dataset_modes4.py` | population generator: draws deck geometries, solves each FE model, matches B1/T1/B2/T2 to reference templates (`ref_modes_*.npz`) |
| `grid_modal_Kinematic_MPC.py`, `structures.py` | the finite-element model of a linkspan deck (girders, cross beams, supports) |
| `simulate_uniform_inertial_u3_white_noise.py` | response simulation from the modal model (support excitation, sensor records) |
| `standalone_mode_matching_mmi.py`, `label_sets.py` | mode matching and the label sets (`v2` is the default) |
| `EdgeGATConv_Modal_GNN.py`, `GraphSAGE_Modal_GNN.py` | the two network architectures and their training loop |
| `infer_*.py`, `phase3_utils.py`, `build_phase3_graphs.py`, `export_projected_graph.py`, `process_field_modal_filtering.py` | inference and the real-bridge graph and input builders |
| `pipeline/` | the stages that build the data sets, train, score and analyse (one script per stage) |
| `tools/run_stage.py` | runs a stage from the repository root and writes a log to `logs/` |
| `tools/verify_records.py` | re-simulates stored records in memory and checks them against the files on disk |
| `data/splits/` | the train / validation / test lists of the paper (shipped) |
| `data/inputs/` | two small shipped inputs: the population-generation rejection counts and the chosen measurement-noise level |

Everything else under `data/`, and `runs/`, `results/`, `logs/` and `outputs/`, is written by the stages.

## How to run a stage

Run every stage from the repository root through the runner:

    python tools/run_stage.py pipeline/<stage>.py [arguments]

Most stages accept `--mock`, which runs a tiny version end to end (a few structures, a few epochs) and writes to
`_mock/` folders. Use it to check your installation before a full run.

## Regenerating the paper's results

The steps below are in dependency order. Each stage's docstring (the top of the file) explains its options, inputs,
outputs and built-in checks. Times are given only where they were measured.

**1. Population** (5500 structures, 1375 per girder count, generator seed 20260507):

    python tools/run_stage.py pipeline/s0_generate_population.py --arm broadband

Writes `data/population/`. The geometry, FE solution and labels of each structure are kept. Its stored response uses
one shared record, which is replaced in step 2.

**2. Own excitation records** (one seeded record per structure; seeds below):

    python tools/run_stage.py pipeline/h_prepare.py --part gate --workers 10
    python tools/run_stage.py pipeline/h_prepare.py --part data --workers 10
    python tools/run_stage.py pipeline/k_prepare.py --part gate --workers 10
    python tools/run_stage.py pipeline/k_prepare.py --part data --workers 10
    python tools/run_stage.py pipeline/k_prepare.py --part crosscheck

These write the training, validation and test records (`data/T11`, `data/T13`).

**3. Labels** (the corrected two-girder balcony labels, label set `v2`):

    python tools/run_stage.py pipeline/z_relabel.py --run --workers 6
    python tools/run_stage.py pipeline/z_relabel.py --gates

**4. Additional test sets**: 500 unseen in-range structures, 500 outside the training range, and the 500-structure
held-out in-range set:

    python tools/run_stage.py pipeline/z_gen_unseen.py --run in --workers 6
    python tools/run_stage.py pipeline/z_gen_unseen.py --run out --workers 6
    python tools/run_stage.py pipeline/z_gen_unseen.py --run t26 --workers 4
    python tools/run_stage.py pipeline/z_check_t26.py --seal

**5. Robustness test sets** (coloured, narrow-band and spatially correlated support excitation, measurement noise,
30 s records):

    python tools/run_stage.py pipeline/y_prepare.py --check
    python tools/run_stage.py pipeline/y_prepare.py --run --workers 16

About 19 min on 16 workers, 8.3 GB.

**6. Splits and the 5000-structure pool:**

    python tools/run_stage.py pipeline/d_splits.py
    python tools/run_stage.py pipeline/d_splits.py --draws
    python tools/run_stage.py pipeline/d_pool5000.py --part gate --workers 6
    python tools/run_stage.py pipeline/d_pool5000.py --part data --workers 6
    python tools/run_stage.py pipeline/d_pool5000.py --part final --workers 6

`d_splits.py` builds the paper's nested splits from the shipped lists in `data/splits/`.

**7. Sensor-mask training pools** (outer-girder layouts, 1 to 8 stations per girder):

    python tools/run_stage.py pipeline/d_mask_prepare.py --part data --menu t28outer --workers 6
    python tools/run_stage.py pipeline/d_mask_prepare.py --part load --menu t28outer

About 56 min and 11 GB.

**8. Training** (CPU, two torch threads per process, at most three N = 2000 runs at once with `--slots 3`):

    python tools/run_stage.py pipeline/d_train.py --list
    python tools/run_stage.py pipeline/d_train.py --launch t27main t27sweep --slots 3
    python tools/run_stage.py pipeline/d_train.py --launch t28mask --slots 3
    python tools/run_stage.py pipeline/d_train.py --launch t26grid t26nsweep t26seedsplit --slots 3
    python tools/run_stage.py pipeline/d_train.py --collect

- `t27main` is the main network: N = 2000 (1700 training, 300 validation), 5000 epochs, seeds 123 to 125. The
  checkpoint is the epoch with the lowest total validation loss.
- `t27sweep` is the training-set-size sweep (N = 100 to 5000).
- `t28mask` is the sensor-mask network.
- `t26*` are the architecture (EdgeGATConv / GraphSAGE) x edge-input comparison and the torsion study.

`--list` shows every job before you launch it. Finished runs are skipped, and an interrupted run resumes.

**9. Scoring on the test sets:**

    python tools/run_stage.py pipeline/d_score.py --group t27main --results T27 --test-set paper_varexc
    python tools/run_stage.py pipeline/d_score.py --group t27main --results T27 --test-set T24_unseen_in
    python tools/run_stage.py pipeline/d_score.py --group t27main --results T27 --test-set T24_unseen_out
    python tools/run_stage.py pipeline/d_score.py --group t27main --results T27 --test-set T26_sealed_in
    python tools/run_stage.py pipeline/d_score.py --group t27sweep --results T27 --test-set paper_varexc

[CHECK: scoring commands for the `t28mask` and `t26*` groups.]

**10. Downstream analyses:**

    python tools/run_stage.py pipeline/d_sparse.py --group t27main --results T27 --test-set paper_varexc
    python tools/run_stage.py pipeline/d_robust.py --group t27main --results T27
    python tools/run_stage.py pipeline/t28_sparse_ng.py
    python tools/run_stage.py pipeline/t26_torsion.py
    python tools/run_stage.py pipeline/t27_ec17_build.py --run
    python tools/run_stage.py pipeline/t27_ec36_build.py --run
    python tools/run_stage.py pipeline/t27_ec_score.py --study ec17
    python tools/run_stage.py pipeline/t27_ec_score.py --study ec36
    python tools/run_stage.py pipeline/t27_ec_report.py --study ec17
    python tools/run_stage.py pipeline/t27_ec_report.py --study ec36

These cover sparse measurement, excitation robustness, the sensor budget per girder count, torsion identification,
mode truncation (`ec17`) and support stiffness (`ec36`).

**11. FDD baseline** (plain frequency-domain decomposition with a rank labelling rule; no network):

    python tools/run_stage.py pipeline/t29_fdd_plain.py --step val
    python tools/run_stage.py pipeline/t29_fdd_plain.py --step ec17
    python tools/run_stage.py pipeline/t29_fdd_plain.py --step ec36
    python tools/run_stage.py pipeline/t29_fdd_plain.py --step robust
    python tools/run_stage.py pipeline/t29_fdd_plain.py --step out
    python tools/run_stage.py pipeline/t29_fdd_plain.py --step sealed
    python tools/run_stage.py pipeline/t29_fdd_plain.py --step report

The `val` step chooses the peak-prominence threshold on the validation structures (the paper uses 1.2;
`--thetas` sets the grid). The later steps use the chosen value.

**12. Figures:**

    python tools/run_stage.py pipeline/d_figures.py --results T27
    python tools/run_stage.py pipeline/t26_figures.py --torsion
    python tools/run_stage.py pipeline/t27_paper_figures.py
    python tools/run_stage.py pipeline/t27_paper_figures.py --t28
    python tools/run_stage.py pipeline/t27_paper_figures.py --robustness

The schematic figures of the paper (architecture and framework diagrams) are drawings and are not generated.

[CHECK: map each step to the paper's table and figure numbers.]

## Seeds

Every simulated record uses `numpy.random.SeedSequence([base, structure index])`.

| Base | Used for |
|---|---|
| 20260507 | population parameters (generator) |
| 20261125 | training-pool and validation records; the 5000-structure pool |
| 20261131-20261133 | the second to fourth record pools |
| 20261126 | test records (`paper_varexc`, `paper_varexc_T120`) |
| 20261130 | per-epoch record draw during training |
| 20261200-20261203, 20261290-20261296 | robustness sets: measurement noise, colour, narrow-band component, spatial correlation |
| 20261300 / 20261301 | unseen in-range set: structure parameters / records |
| 20261302 / 20261303 | unseen outside-range set: structure parameters / records |
| 20261410 / 20261411 | held-out in-range set: structure parameters / records |
| 20261320, 20261430 | sensor-mask layout draws (first mask arm / outer-girder mask arm) |
| 20261321 | split draws 1 to 7 |
| 20261340 | random sensor layouts (equal-budget comparison) |
| 20261401 / 20261402 | permutation test and bootstrap in the label-quality analyses |

## Data not included

The field recordings of the real bridges, their SSI identification results, the real-bridge graphs and the FE targets
of the real bridges are not public. They are available from the authors on reasonable request. The stages that use them
(real-bridge zero-shot identification and its decomposition, fine-tuning, and the field analyses `t27_ec28_propagation.py`
and `t27_ec33_sampling.py`) expect them in:

| Folder | Content |
|---|---|
| `field_measurements_raw/` | raw field recordings (`.mat`) |
| `SSI_modal_infor/` | SSI modal results and sensor grids |
| `phase3_real_graphs/` | real-bridge graph packages |
| `data/field_inputs_v2/` | network inputs built from the field recordings (`pipeline/s5a_field_inputs.py`) |
| `data/real_fe_targets/` | FE target modes of the real bridges |

Everything else is generated by the stages above.

## Running notes

- **Threads and bit-reproducibility.** Training uses two torch threads per process. Inference results differ in the
  last float32 bit between thread counts, so keep the thread count fixed when you compare runs.
- **Tolerances.** Inference on stored inputs is bit-reproducible at a fixed thread count. Anything that re-solves the
  FE model (`eigsh` with no fixed start vector) reproduces to about 1e-7; the stages check such results to 1e-5.
- **Process pools.** Stages with many tasks use a fresh process pool per batch. Do not use
  `ProcessPoolExecutor(max_tasks_per_child=...)`: on Python 3.11 / Windows it stopped replacing workers after about
  1500 tasks and hung without an error.
- **The held-out set.** The in-range held-out set (seed bases 20261410 / 20261411) was scored once for the paper, with
  the final configuration fixed beforehand. If you regenerate it, you get the same records, but they are no longer
  unseen for you.
- **Torsion at small N.** Many networks trained on small populations do not identify the torsion modes (validation
  MAC below 0.8). This is a result of the paper, not a fault; the stages keep every seed in every mean.

## License

[LICENSE: to be chosen by the author]
