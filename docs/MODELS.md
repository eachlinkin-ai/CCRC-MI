# Audited Model Implementations

All classes below are defined in `src/train_audit_sota_loso.py`. Use
`ARCHITECTURE_MODEL_BUILDERS` for the final configured implementations. Class
aliases beginning with `Architecture` preserve the architecture-specific class
before legacy checkpoint-compatible names are bound later in the module.

| Paper label | CLI model key | Builder in final registry |
| --- | --- | --- |
| DeepConvNet | deepconvnet | DeepConvNetTorch |
| ShallowConvNet | shallowconvnet | ShallowConvNetTorch |
| EEGNet | eegnet | EEGNetTorch |
| FBCNet | fbcnet | FBCNetTorch |
| EEGConformer | eegconformer | ArchitectureEEGConformerTorch |
| EEG-DG-SO | eegdg | EEGDGTorch |
| ATCNet | atcnet | ArchitectureATCNetTorch |
| EEG-ITNet | eegitnet | ArchitectureEEGITNetTorch |
| AGTCNet | agtcnet | ArchitectureAGTCNetTorch |
| Sinc-EEGNet | sinceegnet | SincEEGNetTorch |
| EEG-TCNet | eegtcnet | ArchitectureEEGTCNetTorch |
| EEG-Inception | eeginception | EEGInceptionTorch |
| ST-MambaNet | stmambanet | ArchitectureSTMambaNetTorch |
| TFOC-Net | tfocnet | TFOCNetTorch |
| SCSN-MMD-SO | scsnmmd | SCSNMMDTorch |
| MIRepNet-SO | mirepnet | ArchitectureMIRepNetTorch |
| LMDA-Net | lmdanet | LMDANetTorch |
| EEGNeX | eegnex | EEGNeXTorch |

The source-only (-SO) variants do not perform target-domain adaptation or target
fine-tuning. CSV and checkpoint directory names retain `EEG-DG`, `SCSN-MMD`, and
`MIRepNet` for compatibility. Likewise, `STMambaNet` is the internal label for
ST-MambaNet. These labels do not change the evaluated configuration.

The supplement's implementation-provenance section documents architectural
choices, references, and differences from original recipes. `baseline_manifest.py`
records upstream reference URLs when available. The benchmark compares these
configured implementations under the stated protocol, not the original methods'
published performance numbers. Optional `fbcnetofficial` is not an additional
member of the reported 18-model suite.
