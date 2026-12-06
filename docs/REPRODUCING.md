# Reproducing CCRC-MI

Run commands from the repository root. The supplement defines the scientific
protocol; this guide maps it to executable entry points. The release preserves
the experiment implementations, including shared helpers needed to load earlier
checkpoint formats. Historical defaults in some scripts refer to local output
directory names: use the explicit arguments below with your generated paths.

## 1. Environment and data

Use Python 3.12 with `requirements.txt`. The experiments used PyTorch 2.6.0 with
CUDA 12.4; CPU execution is supported for smoke tests but full training is costly.
The release was smoke-tested in the existing environment, not through a complete
retraining or a fresh installation on every operating system.

Obtain data separately from its provider and comply with its terms:

- BCIC2a / BNCI2014_001: https://bnci-horizon-2020.eu/database/data-sets
- EEGdenoiseNet: https://github.com/ncclabsustech/EEGdenoiseNet
- OpenBMI: https://doi.org/10.5524/100542

BCIC2a uses the BNCI MATLAB files, not GDF input. Place `A01T.mat` through
`A09E.mat` (18 files, T and E for each subject) in:

```text
data/moabb/MNE-bnci-data/~bci/database/001-2014/
```

Alternatively set `MOABB_DATA_ROOT` to the directory containing `MNE-bnci-data`.
Keep all original channels in these input files: the decoder loader uses the
first 22 EEG channels, while the natural EOG experiment reads the excluded EOG
channels separately.

Place the EEGdenoiseNet arrays in:

```text
external/EEGdenoiseNet/data/EEG_all_epochs.npy
external/EEGdenoiseNet/data/EOG_all_epochs.npy
external/EEGdenoiseNet/data/EMG_all_epochs.npy
```

OpenBMI has a dedicated preparation command below. Do not add data, checkpoints,
or generated trial-level results to Git.

## 2. Train the 18 BCIC2a configurations

The final suite combines eleven base configurations and seven architecture-specific
configurations. The model keys and class aliases are in [MODELS.md](MODELS.md).
The three seeds are 2026, 2027, and 2028; all nine LOSO folds are used.

Run the following base command once per seed, replacing `2026` in both places.
The output path printed by the command includes a timestamp; record the resulting
directory as `BASE_2026`, `BASE_2027`, or `BASE_2028` for later commands.

```sh
python src/train_audit_sota_loso.py --output-dir outputs/base_seed_2026 --seed 2026 --models deepconvnet,shallowconvnet,eegnet,fbcnet,eegconformer,eegdg,atcnet,eegitnet,agtcnet,sinceegnet,eegtcnet,eeginception,stmambanet,tfocnet,scsnmmd,mirepnet,lmdanet,eegnex --epochs 80 --patience 80 --optimizer adam --batch-size 48 --lr 0.0009 --weight-decay 0.001 --gradient-clip-val 3 --scheduler linear_warmup_cosine --warmup-epochs 5 --t-max 80 --eta-min 0.000001 --preproc-profile mi_sota_car_250 --skip-workbook
```

The workbook exporter is a historical optional reporting helper, not part of the
paper's numerical pipeline. Use `--skip-workbook`; training still writes CSV and
checkpoint outputs without needing the optional Node-based workbook renderer.

The base command retains the original full model order because the random-number
stream advances during training. Only eleven of its configurations enter the
final audit; the seven listed below are replaced by architecture-specific
checkpoints. Training only the eleven base configurations is a cheaper new run,
but does not preserve the original random-number sequence for later models.

Train the seven architecture-specific configurations:

```sh
python src/train_architecture_specific_checkpoints.py --output-dir outputs/architecture_specific_checkpoints --models eegconformer,atcnet,eegitnet,agtcnet,eegtcnet,stmambanet,mirepnet --seeds 2026,2027,2028 --folds 1,2,3,4,5,6,7,8,9 --epochs 80 --patience 12 --batch-size 48 --resume --device cuda:0
```

For each seed, combine the eleven base checkpoint subdirectories and the seven
architecture-specific subdirectories into a new directory. The helper below
checks that all 18 models and nine folds exist and never overwrites an existing
destination. `BASE_2026` is a placeholder for the actual directory printed above.

```sh
python tools/assemble_checkpoints.py --base BASE_2026 --architecture outputs/architecture_specific_checkpoints/seed_2026 --output outputs/checkpoints/seed_2026
```

Repeat for seeds 2027 and 2028. The checkpoint loader reads the saved builder
metadata to restore the architecture-specific implementation. Do not substitute
the seven legacy `HealthStabilizedEEGNetAdapter` fallbacks.

The training script also emits older diagnostic CSV fields for compatibility.
The final TD, band-specific AR, and geometry-conditioned A coordinates are
computed by the following validation/audit entry point, not by the old PCS/ADS
summary fields.

## 3. Main audit, band-matched source validation, and task specificity

```sh
python src/frequency_aligned_artifact_validation.py --output-dir outputs/frequency_aligned_artifact_validation --checkpoint-runs 2026=outputs/checkpoints/seed_2026 --checkpoint-runs 2027=outputs/checkpoints/seed_2027 --checkpoint-runs 2028=outputs/checkpoints/seed_2028 --models DeepConvNet,ShallowConvNet,EEGNet,FBCNet,EEGConformer,EEG-DG,ATCNet,EEG-ITNet,AGTCNet,Sinc-EEGNet,EEG-TCNet,EEG-Inception,STMambaNet,TFOC-Net,SCSN-MMD,MIRepNet,LMDA-Net,EEGNeX --resume --device cuda:0
python src/task_operator_specificity_validation.py --output-dir outputs/task_operator_specificity_validation --coordinate-folds outputs/frequency_aligned_artifact_validation/frequency_aligned_coordinate_folds.csv --checkpoint-runs 2026=outputs/checkpoints/seed_2026 --checkpoint-runs 2027=outputs/checkpoints/seed_2027 --checkpoint-runs 2028=outputs/checkpoints/seed_2028 --resume --device cuda:0
```

The first command writes coordinate folds, source-injection folds, matching
diagnostics, model summaries, and rank/interval analyses. Probability-distance
columns are the final response statistic. Additional flip/common-response columns
are retained for sensitivity analyses; they are not substitutes for the final
TV-distance coordinates. `task_operator_specificity_validation.py` reuses the
same checkpoint and coordinate coverage.

Core reusable functions:

| Operation | Module |
| --- | --- |
| Band removal and covariance task operator | `counterfactual_ops.py` |
| Seven geometry-derived channel mappings | `spatial_nulls.py` |
| Final-view features, validation scaling, control views | `conditional_geometry_matching_analysis.py` |
| Select three matched views and compute TV response | `frequency_aligned_artifact_validation.py` |
| Crossed architecture/subject/seed resampling | `cluster_resampling.py` |

Filtering is zero-phase within the current trial. Trial-sequential operation
means no future target trials or target-batch statistics; it is not sample-causal
filtering. Source-fitted parameters remain fixed during the target audit.

## 4. Known-dependence checkpoints and IG comparison

The primary experiment has two encodings, two q levels, four architectures,
three seeds, and nine folds: 432 checkpoints. Both primary encodings use **0 dB**.
The intermediate q=0.375 experiment is separate from this primary count.

```sh
python src/controlled_shortcut_validation.py --output-dir outputs/shortcut_spectral --models eegnet,fbcnet,eegconformer,agtcnet --seeds 2026,2027,2028 --folds 1,2,3,4,5,6,7,8,9 --levels 0.25,0.50 --snr-db 0 --shortcut-encoding spectral --epochs 60 --patience 12 --architecture-builders --save-checkpoints --compute-ig --ig-steps 16 --ig-batch-size 8 --resume --device cuda:0
python src/controlled_shortcut_validation.py --output-dir outputs/shortcut_spatial --models eegnet,fbcnet,eegconformer,agtcnet --seeds 2026,2027,2028 --folds 1,2,3,4,5,6,7,8,9 --levels 0.25,0.50 --snr-db 0 --shortcut-encoding spatial --epochs 60 --patience 12 --architecture-builders --save-checkpoints --compute-ig --ig-steps 16 --ig-batch-size 8 --resume --device cuda:0
python src/competitive_explainer_analysis.py --spectral outputs/shortcut_spectral/controlled_shortcut_runs.csv --spatial outputs/shortcut_spatial/controlled_shortcut_runs.csv --primary-levels 0.25,0.50 --output-dir outputs/shortcut_comparisons
```

The analysis produces leave-one-architecture-out shift-loss predictions,
paired RMSE differences, encoding AUROC comparisons, and crossed-cluster
intervals. IG is implemented in `explanation_audit_baselines.py` and evaluated
along the target and matched-control paths. Numerical and output-scale checks
are in `ig_step_sensitivity_analysis.py` and `ig_output_sensitivity_analysis.py`.
Use each script's `--help` to point it at the newly generated shortcut directories.

## 5. LIMESegment-style multivariate surrogate

This is the paper's fixed four-segment multivariate adaptation, not a claim to
reproduce the original univariate LIMESegment algorithm without modification.
It uses the same checkpoints and the same target/control paths.

```sh
python src/limesegment_budget_sweep.py --spectral-run outputs/shortcut_spectral --spatial-run outputs/shortcut_spatial --output-dir outputs/limesegment_budget_curve --mask-budgets 10,16,32 --mask-seeds 20260719 --resume
python src/limesegment_budget_sweep.py --spectral-run outputs/shortcut_spectral --spatial-run outputs/shortcut_spatial --output-dir outputs/limesegment_mask_stability --mask-budgets 32 --mask-seeds 20260719,20260720,20260721,20260722,20260723 --folds 1,5,9 --resume
python src/limesegment_budget_analysis.py --spectral-run outputs/shortcut_spectral --spatial-run outputs/shortcut_spatial --rows outputs/limesegment_budget_curve/limesegment_budget_rows.csv --stability-rows outputs/limesegment_mask_stability/limesegment_budget_rows.csv --output-dir outputs/limesegment_budget_analysis
```

The first command covers all 432 primary checkpoints at three mask budgets.
The second tests five mask seeds on the fixed fold 1/5/9 subset.

## 6. Natural EOG and independent-session replication

These commands require section 3's coordinate CSV at its stated default path and
the combined checkpoints from section 2. Original EOG channels remain excluded
from decoder inputs.

```sh
python src/natural_eog_method_comparison.py --output-dir outputs/natural_eog_method_comparison --checkpoint-run 2026=outputs/checkpoints/seed_2026 --checkpoint-run 2027=outputs/checkpoints/seed_2027 --checkpoint-run 2028=outputs/checkpoints/seed_2028 --resume --device cuda:0
python src/natural_eog_cross_session_replication.py --trial-csv outputs/natural_eog_method_comparison/method_comparison_trials.csv --output-dir outputs/natural_eog_cross_session_replication
```

The endpoint distinguishes the synchronous EOG-derived component from three
energy-matched time shifts. The second command analyzes the two sessions
separately and compares their rankings.

## 7. OpenBMI

```sh
python src/openbmi_dataset.py --subjects 1-54 --sessions 1,2 --workers 4
python src/openbmi_dataset.py --subjects 1-54 --sessions 1,2 --validate-only
python src/openbmi_external_validation.py --cache-root data/openbmi/processed_250hz_car --output-dir outputs/openbmi_external_validation --models eegnet,fbcnet,eegconformer,agtcnet --seeds 2026,2027,2028 --resume --device cuda:0
python src/analyze_openbmi_external_validation.py outputs/openbmi_external_validation
```

Preparation retrieves the public MATLAB sources, extracts the offline MI phase,
and stores the processed cache. Raw downloads are removed after successful
extraction unless `--keep-raw` is specified. The experiment fixes the documented
34/10/10 subject split and evaluates both sessions. It writes the exact split,
parameters, and source fingerprints into its output directory. The analysis
includes all geometry diagnostics and natural-signal endpoints, not only those
highlighted in the main paper.

## 8. Additional analyses and release verification

- Operator design and endpoint sensitivity: `operator_design_sensitivity.py`
  and `operator_endpoint_sensitivity.py`.
- Prediction-state and response variants: `shortcut_checkpoint_state_analysis.py`,
  `prediction_state_robustness_analysis.py`, and `distributional_response_sensitivity.py`.
- Intermediate dose response: `shortcut_dose_robustness_analysis.py`, after
  resuming the controlled experiment with `--levels 0.375`.
- Runtime and access: `audit_runtime_benchmark.py` and
  `explainer_cost_access_analysis.py`.

Use `--help` to set each analysis's input paths. Several analyses require complete
factor grids and intentionally reject partial runs. Running only a subset is a
development check, not reproduction of the reported estimates.

The public release was checked for local-import closure and runnable command-line
parsers. Six audit smoke tests exercise the 18 final model builders, TV distance,
per-trial operator independence, geometry-energy preservation, top-three matching,
and preservation of paired conditions in crossed resampling. Two additional tests
check exact checkpoint assembly and refusal to overwrite existing outputs. A
serialization regression test checks the scalar checkpoint registry field.
Only load checkpoints you generated or obtained from a trusted source: the legacy
checkpoint loader accepts Python objects through `torch.load`.
Publishing the code did not rerun the full experiments or alter their numerical
implementations. One release-only serialization correction writes
`builder_registry` as the scalar registry name in newly generated base checkpoints,
instead of the corresponding pandas manifest column. This correction affects
checkpoint metadata and loading, not training or audit computations. Existing
experimental checkpoints were not modified.
