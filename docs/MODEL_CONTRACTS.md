# External model contracts

Checked against the public sources on 2026-12-07. Where a repository does not
specify a step, the code refuses instead of inventing it.

## ECGFounder

Source: `PKUDigitalHealth/ECGFounder` `dataset.py`, `util.filter_bandpass`, and
the Hugging Face `config.json` (`input_size` 5000, 500 Hz, 10 s, 12 or 1 lead).

* Lead order after their remap: I, II, III, aVR, aVL, aVF, V1–V6.
* Filter: 50 Hz notch with Q = 30, 4th-order Butterworth 0.67–40 Hz, then
  subtract a median baseline with a 0.4 s kernel.
* Then a z-score. Their loader uses `np.nan_to_num`. Ours raises on non-finite
  samples. Unobserved leads are zeroed only after the z-score, which is computed
  on the observed samples, and the mask is returned.
* The checkpoint is loaded from `founder.checkpoint`. The network class is theirs;
  this repository does not reimplement it.
* Random lead sets during fine-tuning are the five named in the protocol
  (`I`, `I+II`, `I+V2`, `I+II+V2`, `all`), not an arbitrary mask.
* Their single-lead class reads lead I only. A separate fine-tune per lead set
  uses the same tensor code with that set fixed.

## BeatDiff

Source: Bedin et al., NeurIPS 2024, appendix B.1.1, and `LisaBedin/BeatDiff`.

* 250 Hz. Window [R − 192 ms, R + 512 ms] = 176 samples.
* Leads I, II, III, V1–V6. III is derived from I and II when it was not stored.
* Posterior draws come from `EMbeat_diff_inpainting.py` in a local clone.
  `BeatDiffSampler.sample` checks the tensor and then stops. It does not invent
  draws or weights.

## SelfMIS and MCMA

SelfMIS (arXiv 2509.19397) has not released the alignment loss. The training
objective in `models/distill.py` is the published SigLIP sigmoid loss. Its scale
and bias are configuration, and they are not described as SelfMIS's constants.

MCMA's official code was not in a form this checkout can vendor. Generated
waveforms are still scored with the same statement ruler and the same summary
tables as every other generator. A MCMA weight file is not synthesised.
