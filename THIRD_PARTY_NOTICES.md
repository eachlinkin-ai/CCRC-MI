# License Scope and Third-Party Notices

The root MIT license applies to original CCRC-MI software and its software
documentation, subject to the exceptions below. It does not apply to the paper,
supplementary PDF, external datasets, or separately downloaded software.

## MNE-Python montage coordinates

`STANDARD_1005_XYZ` in `src/spatial_nulls.py` contains rounded electrode positions
obtained from the standard-1005 montage in MNE-Python 1.12.1. These derived
coordinates retain the MNE-Python BSD-3-Clause notice reproduced in
[`licenses/MNE-Python.txt`](licenses/MNE-Python.txt). The remainder of that module
implements CCRC-MI geometry controls.

## Model references and optional upstream software

The bundled model classes are local PyTorch implementations or adaptations;
their identities and architectural references are listed in
[`docs/MODELS.md`](docs/MODELS.md) and the supplement. They are not redistributed
copies of the complete upstream baseline repositories. Optional
`FBCNetOfficialWrapper` loads code from an independently obtained FBCNet checkout
and is not part of the 18-configuration reproduction protocol. That upstream
code, if obtained separately, retains its own license.

The IG implementation and the multivariate LIMESegment-style surrogate are local
implementations. The latter adapts masking, locality weighting, and a ridge
surrogate; it is not the original univariate LIMESegment implementation.
The reference repository is https://github.com/TortySivill/LIMESegment.

## Dependencies and datasets

Python, NumPy, SciPy, pandas, scikit-learn, PyTorch, MNE-Python, matplotlib, and
openpyxl are installed separately and retain their respective licenses.
BCIC2a, EEGdenoiseNet, and OpenBMI must be obtained from their original providers
under the applicable terms. This repository distributes neither raw nor processed
participant EEG, and its MIT license does not relicense any dataset.
