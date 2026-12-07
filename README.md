# CCRC-MI

Code and supplementary material for **CCRC-MI: Geometry-Conditioned Counterfactual Response Auditing of Frozen Motor-Imagery EEG Decoders**, accepted at AAAI-27.

**Authors:** Zhengliang Li and Jianwei Tai (corresponding author).

- Zhengliang Li: School of Mathematical Sciences, Anhui University, Hefei, Anhui, China.
- Jianwei Tai: School of Internet, Anhui University, Hefei, Anhui, China; Hefei Institute for Public Safety Research, Tsinghua University, Hefei 230601, Anhui, China.

## Supplementary Material

[Read or download the supplementary material](supplement.pdf).

The supplement contains:

1. Complete audit protocol and final-view matching definitions.
2. Known-dependence interventions and explanation baselines.
3. Frequency-aligned source validation and natural EOG checks.
4. Task-operator specificity tests.
5. OpenBMI cross-session validation.
6. Audit uncertainty, operator sensitivity, and runtime measurements.
7. Implementation provenance for the audited configurations.

Version: camera-ready supplementary material, December 7, 2026 (author affiliation updated).
Section and table numbers refer to this standalone supplement.

## Code

The release includes the configured implementations of all 18 audited models,
counterfactual operators, final-view geometry matching, checkpoint training,
controlled-shortcut experiments, explanation baselines, natural EOG validation,
OpenBMI validation, and statistical analyses.

- [Reproduction instructions](docs/REPRODUCING.md)
- [Model implementation index](docs/MODELS.md)
- [License scope and third-party notices](THIRD_PARTY_NOTICES.md)

The 18 model implementations share `src/train_audit_sota_loso.py`; they are not
18 separate upstream repositories. The final protocol uses the
`ARCHITECTURE_MODEL_BUILDERS` registry. Seven checkpoint-compatible legacy
fallbacks remain loadable for compatibility and are not the final configured
models. The reproduction guide specifies the correct training and loading paths.

### Installation and smoke tests

Use Python 3.12 and install a PyTorch 2.6.0 build appropriate for the target CPU or
CUDA runtime, then install the remaining dependencies:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Smoke tests use synthetic inputs, exercise all 18 configured forward passes,
and check operator and geometry-control invariants. They do not train models or
download datasets. Full experiments require separately obtained datasets and
substantial training time. No raw EEG, trained weights, private experiment logs,
review correspondence, or submission forms are distributed here.

## License

Original project code is released under the [MIT License](LICENSE).
Third-party material retains its original license; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The code license does **not**
apply to the paper or `supplement.pdf`, and does not grant rights to external
datasets or upstream repositories.

## Contact

- Zhengliang Li: zhengliang.li.ahu@gmail.com
- Jianwei Tai: 24012@ahu.edu.cn
