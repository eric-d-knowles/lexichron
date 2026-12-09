# Upgrading from older versions

Running `new-project` with the new image brings a project up to date (see
[Updating a project](projects.md#updating-a-project-to-a-new-release)). Beyond that:

- **Before 0.14.6**, a project's kernel ran `.venv/host-python` and could not
  submit Slurm jobs; `new-project` now registers one that runs
  `.venv/host-kernel`. Before 0.14.9, `new-project` dropped `--env` and
  `--bind` settings not given again.
- **Before 0.14**, the corpus identifier was `corpus.language`; such files
  and `--set corpus.language=` load as `corpus.name`.
- **Before 0.12**, the filter made lemmas without tags. Run the unigram
  filter again before filtering longer n-grams against its vocabulary; the
  stage refuses a mismatch.
- **Before 0.10**, project launchers had no GPU support.
- **Before 0.9**, a tuning search kept only its tables; its next run or read
  imports them into per-cell score files.

## The older notebooks and modules

The other notebooks predate the `tune`, `train` and `measure` stages and use
the notebook-era `train`, `analyze` and `daviesprep` modules: single aligned
models per year rather than replicate ensembles. They are kept for COCA and
the Movies corpus, which the stages do not read yet, and as references:
`training_workflow.ipynb`, `ngram_change_analysis_workflow_eng.ipynb` and
`_rus.ipynb` (Google Books); `davies_acquisition_workflow.ipynb`,
`coha_training_workflow.ipynb`, `movies_training_workflow.ipynb` and
`coha_change_analysis_workflow.ipynb` (Davies).

The notebook-era `daviesprep` modules and the Davies notebooks below are the
older route. They also read COCA and the Movies corpus, without the checks
above; they are kept until those corpora are read the new way.
