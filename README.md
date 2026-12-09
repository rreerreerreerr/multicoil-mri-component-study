# Multi-coil magnetic resonance reconstruction component study

Research implementation of learned initialization, compact score refinement and matched CG-SENSE comparisons on scanner-acquired MRI. The companion archive contains the frozen checkpoints, source manifests and per-slice measurements.

## Reproducing the evaluation

Use Python 3.12, CPU PyTorch 2.9.1 and the versions in requirements.txt. Place the three primary measurements under raw/ and the companion checkpoints under weights/. The companion manifest identifies the external T2 volumes from eight M4Raw participants. Data sources include [NYU fastMRI](https://fastmri.med.nyu.edu/), [M4Raw Brain](https://doi.org/10.5281/zenodo.8056074) and the [prospective knee study](https://doi.org/10.59275/j.melba.2022-6g33).

```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=3
mkdir -p repeat
for factor in 4 8; do
    python controls.py raw/brain.h5 raw/brain_external.h5 weights config.json repeat --factor "$factor"
    python tune_sense.py raw/brain.h5 raw/brain_external.h5 weights repeat --factor "$factor"
done
python sensitivity.py raw/brain.h5 weights repeat --factor 8
python check_sensitivity.py weights repeat/R8_sensitivity.json repeat/sensitivity_test.csv raw/brain_external.h5 raw/m4raw/*_T201.h5
python external_t2.py weights repeat raw/m4raw/*_T201.h5
python timing.py raw/brain_external.h5 weights config.json repeat/R4_settings.json repeat/timing.json
python prospective_control.py raw/prospective.h5 weights config.json repeat/prospective_diagnostic.json
```

Run timing on an idle machine. The final command produces the five-panel prospective figure and its measured residuals.
