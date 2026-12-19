# lexichron — notes for Claude Code sessions

lexichron turns Google Books n-gram data (and Davies corpora) into per-year
word2vec models for research on semantic change. It is a Python package with a
command line (`lexichron <stage> project.yaml`), a Textual terminal UI
(`lexichron ui`), and a container image; researchers run it on HPC clusters
under Slurm. The README is the end user's manual: what to do, in plain terms, with no
implementation detail or history. The detail lives in `docs/`
(`reference.md` the full account of each stage, the UI and the files;
`methods.md` what is computed and why; `architecture.md` how it works
inside; `projects.md`, `upgrading.md`, `development.md`). All are kept
current; read the section for whatever you are touching before changing
it, and put new detail in `docs/`, with a line in the README only if a
user must act on it.

## Layout

- `src/lexichron/` — the application: `cli.py` (stage registry `STAGES`,
  `inspect`), `config.py` (project YAML → stage call), `stages/` (one plain-
  value entry point per stage: `prepare`, `tune`, `train`, `measure`; `acquire`
  lives in `ngramprep`), `training/` (the shared word2vec core: `corpus` writer,
  `trainer`, `grid`, `scheduler`, `scores`, `ensemble`, `axis`, `stability`,
  `benchmarks`, `measures` which are the within-model scalars the measure
  stage runs), `ui/` (`app.py`, `schema.py` which derives each stage's form
  from its function signature, `slurm.py` which writes batch scripts),
  `arrays.py` (Slurm job-array slicing), `corpora.py` (the corpora under a
  directory and their state, for the UI's corpus bar), `slurm_settings.py`
  (where a job's Slurm settings come from), `safeguards.py`, `resources.py`,
  `provenance.py`, `inspection.py`, `lemma_table.py` (`lexichron lemmas`:
  a language's lemma table from Wiktionary, a utility with no settings
  file; the UI's `LemmaTables` dialog calls the same function on a thread;
  Prepare reads one when `lemma_table` names it:
  `ngram_prepare/lemmatizer.py`'s `TableLemmatizer`, in place of spaCy).
- `src/ngramprep/` — acquisition (`ngram_acquire`) and preparation
  (`ngram_prepare`: the kernel, the combine and keep lists in
  `sequences.py`, the frequency rule in `vocabulary.py`, the run in
  `pipeline.py`) of n-gram databases (RocksDB through `rocks-shim`), with
  Cython kernels; `rangemap` is the engine a Prepare run goes through.
- `src/lexichron/davies/` — reading Davies corpora (COHA) for the acquire
  stage: `formats.py` (file layout per corpus, CLAWS-to-coarse tag map),
  `reader.py` (documents, and the units of text they are cut into),
  `worker.py` (one archive -> one SST file). `stages/acquire_davies.py` is
  the entry point; `cli.STAGES_BY_SOURCE` picks it for `corpus.source: davies`.
- `tests/` — pytest; `fake_rocks.py` stands in for RocksDB and `test_tune_stage.py`
  has a deterministic `fake_train` so stages run without gensim.
- `container/`, `install.sh`, `.github/workflows/container.yml` — the image,
  the one-line installer, CI.

## Working conventions

- The UI form is generated: a stage's keyword arguments become fields. When you
  add a setting, add its label and help to `ui/schema.py` (`LABELS`, `HELP`,
  `ORDER_BY_STAGE`, and `ADVANCED` or `HIDDEN` as appropriate; a Prepare
  setting also goes in the part of `GROUPS_BY_STAGE` it belongs to:
  Transform, Keep as written, Exclude, or Output and run) and document it
  in the function's `Args:` docstring, which is the fallback help.
- Everything a stage writes is resumable and written atomically (`.part` then
  rename). Stages never prompt; the CLI/UI ask about deletions through
  `safeguards.overwrite_risk` before calling them.
- Keep stage functions callable from Python with plain values (strings,
  numbers, lists): the same function serves CLI, UI and notebooks.
- No backwards compatibility is kept: a setting or procedure that is
  replaced is removed outright, with no alias and no migration of old
  settings files or databases. Eric reruns the pipeline instead.
- Prose style in code, docs and commits: plain sentences, say why, no
  marketing. Commit messages describe the change and the reason.

## Tests

```bash
pip install -e '.[dev]'   # builds the Cython extensions the tests import; adds pytest and textual
python -m pytest -q tests
```

CI runs the whole suite inside the freshly built image on every version tag
and on manual builds (`gh workflow run container.yml --ref <branch> -f
tag=<name>`), which is the reliable way to run the suite when a local
environment is incomplete.
The bundled datasets the tune stage expects (SimLex, WordSim, questions-words,
the VADER lexicon) come from `$LEXICHRON_DATA_DIR` or `/opt/lexichron/data`
in the image; tests create their own.

## Releases

1. Bump the version in `pyproject.toml`, `src/lexichron/__init__.py`,
   `CITATION.cff` (and `date-released`), and the version strings in the README.
   The second number is bumped when work made by the previous release is no
   longer read (a settings key removed, a database written differently), and
   `docs/upgrading.md` gets an entry; the third number otherwise. The update
   (`lexichron.update.needs_rerun`, `host_update.sh`) warns on exactly that
   difference, so the numbering is a promise to users.
2. Commit to `main`, tag `vX.Y.Z`, push the tag.
3. CI builds the image, runs the tests inside it, and publishes
   `ghcr.io/eric-d-knowles/lexichron:X.Y.Z` and `:latest`, then creates the
   GitHub Release for the tag (notes: the commits since the previous
   release). A manual workflow run publishes an image under the tag you
   give it, never `latest`, and makes no release.

## Design decisions that are settled

- **A Davies corpus is a second reader in front of the same pipeline, not a
  second pipeline.** `ngram_acquire.core.run_acquisition` is the part of
  acquisition that does not care where files come from; the Davies worker
  hands it the same SST-plus-marker units, so resume, compaction and the
  count check are shared. A corpus is acquired twice, as Google's files come
  twice: `corpus.unit: tokens` is the 1-grams' counterpart and gives the
  vocabulary by being prepared as the 1-grams are; `corpus.unit: sentences`
  is the 5-grams' counterpart. A record is a unit of text under its year in
  the n-gram record shape, so prepare, tune, train and measure only needed to
  be told the layout (`corpora.corpus_layout(source=, unit=)`), which is the
  one place a stage knows what kind of corpus it has; keep it that way.
  `ngram_type` chooses the edition (tagged reads `wlp/` and writes
  `word_TAG`, untagged reads `text/`). Units are cut by a rule on the words
  alone so both editions are cut alike. Genres are fixed at acquire time:
  the database has no place for them. Adding a corpus (COCA, Movies, NOW)
  means a `CorpusFormat` and whatever its document and metadata layout needs
  in the reader, not a new stage.
- **A treatment is a named version of the prepared corpus**
  (`corpus.treatment`, `<corpus directory>/treatments/<name>/`). The raw
  database is acquired once and shared; everything Prepare, Tune, Train and
  Measure write, and the settings file, move under the treatment.
  `corpora.corpus_layout(treatment=)` is the only place that knows this
  (`CorpusLayout.dir` is the treatment's directory, `raw_dir` the
  corpus's); the stages only pass the name on, and Acquire does not take
  it. With no name the paths are the corpus directory's own. A treatment's
  default vocabulary is the same-named treatment of the unigrams (tokens),
  and a missing one is an error, never a fallback to another's: n-grams
  held to a vocabulary made under other rules has to be asked for
  (`vocabulary`). Differences fixed at Acquire (token type, genres) are
  not treatments; they need their own database.
  Acquire's settings are the corpus's, in the `lexichron.yaml` beside the
  raw database: a treatment's file has no `acquire` section, `build_call`
  refuses Acquire when `corpus.treatment` is set, and in the UI pressing
  Acquire on a treatment opens the corpus's own entry (listed as its *raw
  corpus* when its directory holds nothing prepared) and another stage goes
  back. The form's corpus fields are hidden (`#corpus-fields`), so the
  only way to name a treatment in the UI is the corpus bar's treatment
  dropdown (New treatment…).
- **The UI's corpus bar is four dropdowns** (corpus, release, size or
  Davies unit, treatment; `app._refresh_corpus_list`, `_pick_changed`),
  each listing what exists given those to its left. In the UI every stage
  after Acquire works on a named treatment: on the raw corpus those stages
  open the treatment dialog (`_needs_treatment`, `_ask_treatment`), and
  Run, Write and Submit ask too. This is the UI's rule only. The command
  line and Python still take a settings file with no treatment, and a
  corpus prepared that way is shown as *(unnamed)* and works the same;
  do not move the rule into `build_call` or the stages.
- **A list lives in the settings file; a file is how one gets in or out.**
  The UI's list editors (`ListEditor` in `ui/app.py`, the base of
  `KeepListEditor` and `MultigramEditor`) import a text file into the list
  and export the list to one: one entry per line, `#` lines and blank lines
  skipped (`ngramprep/utilities/lists.py`). Measure's word lists (the
  words, each pole, the target) use the keep list's editor under another
  heading (`WordListEditor`), and a word there is taken as written, never
  lowercased, because a kept token may hold a tag or a capital. The editors hold the list as a
  model and make rows only for what the search matches (`EDITOR_ROWS`), so
  hundreds of entries stay usable; read rows back with `_sync` before
  touching `items`. `keep_file` and `combine_file` (both Prepare) read a
  file at run time instead, for the command line and notebooks; they are Advanced on the form, not
  hidden, because a save drops settings the form has no field for. The
  stage reads such a file, and so does the command line before calling it
  (`merge_list_files`), because the provenance record must hold the
  entries and not only the path. Do not make the UI write these paths: a
  treatment's settings file is its full record.
- **The corpus identifier is `corpus.name`**, for every source.
  The UI's tables key a corpus field as `corpus.<key>` first because tune,
  train and measure have their own `name`.
- **Tuning vs training are separate stages.** `tune` runs a grid on a few
  sampled years (adjacent pairs spread over the study period) and scores
  stability (seed, split-half, adjacent-year) and quality (benchmarks,
  coverage) plus the valence-axis family; it suggests a cell per metric family
  and never applies a choice itself. `train` fits one cell for every year as a
  replicate ensemble (Poisson corpus resamples × seeds) and reports a per-year
  noise profile. Tuning metrics must not assume a user's research question; the
  valence axis is the general-purpose yardstick for axis-projection work.
- **Per-replicate models are the product.** Nothing is aligned or averaged in
  `train`; scalar measurements made inside each replicate are rotation-
  invariant. The design is nested (seeds within corpus resamples), and
  `ensemble.variance_components` / `word_components` are its arithmetic.
- **`measure` is the border with a research project, and it stays
  within-model.** It runs one scalar kind (`training/measures.py`:
  projection onto an axis from pole words, similarity to a target centroid,
  frequency) over every replicate of every year for the user's words, and
  writes per-word mean, standard error, variance parts and n per year under
  `models/<ensemble>/measures/<name>/`. One name holds one specification.
  Anything that compares vectors between models (a lexeme's vector over
  time, a tracked centroid, drift as self-cosine) needs an alignment, one
  orthogonal rotation per replicate against a reference and anchor
  vocabulary, and is a separate future kernel; do not fold it into
  `measure`.
- **Acquired counts are summed, and the sum is checked.** Every data record
  goes into a raw database as a *merge* (packed24 sums per year), never a
  put: a Davies corpus's units of text arrive under the same key from
  several documents and several files. Summing is not idempotent, so a file's records and its
  `__processed__/` marker must become durable together: workers hand over
  one sorted SST file per shard and the parent ingests it with a one-key
  marker SST (a put) in a single call. Each marker carries the totals of
  what its worker kept; after the (mandatory) compaction
  `ngram_acquire/verify.py` reads the database once and requires its totals
  to equal the markers'. Workers also enforce ascending years per value
  (the operator assumes it and checks nothing) and count lines they cannot
  read in full. Do not weaken any of this for speed; `spool_format="chunk"`
  is the old replay path, kept as the reference the SST path is tested
  against. The Prepare stage (`rangemap`) follows the same rules: every unit
  is an SST file ingested with its marker, compaction is mandatory, a
  source that was never compacted is refused, and each unit's marker holds
  the totals of what it read, of what it emitted and of what it dropped,
  each counted on its own. The destination must hold the emitted totals,
  the read totals must add up to the source's verified total (a key range
  skipped or repeated by the partition), and read must equal emitted plus
  dropped (a count lost inside the mapper). A 1-gram run then applies the
  frequency rule to the database itself, and what is left must equal what
  was emitted less what the rule removed (below).
- **Prepare is transform, then exclude, with one list of exemptions.** The
  stage that was called Filter changes tokens (combine listed word
  sequences, lowercase, lemmatize; years are binned) and drops them
  (stopwords, letters only, length, and frequency). `keep` is the one list
  that exempts a token from all of it, and an entry is the token as it
  should appear in the database: the spelling in the data that equals an
  entry is written as it is; with lowercasing on, a lowercase entry also
  takes any capitalization (written lowercased, never lemmatized); and a
  token the transforms turn into an entry passes the rules. So `boys`
  keeps the plural apart, `Boys` keeps that spelling alone, and `boy`
  only guarantees boy its place. There is no second list and no
  match-case switch: an entry with a capital is exact. An entry that ends
  in a part-of-speech tag (`kind_ADJ`, by `sequences.TAGS`, the list the
  kernel splits tokens by) is the word under that tag alone and is the one
  token written with its tag; it is tried before a plain entry, and is
  refused on a corpus acquired without tags. It is still an entry of the
  one list, not a switch that tags every token: benchmarks and word lists
  are plain words. `combine` is a
  transform of the treatment, not of the raw corpus (Acquire no longer
  combines anything): the kernel does it first, a lowercase sequence folds
  case when lowercasing is on, and the token is kept as made, never
  lemmatized or excluded. The kernel is `ngram_prepare/kernel_cy.pyx`;
  `sequences.py` builds its tables.
- **The vocabulary is a database, and frequency is one more rule.** A
  1-gram run (a Davies corpus's tokens) ends by ranking its own output and
  deleting every token outside the top `vocabulary_size` that `keep` does
  not name (`ngram_prepare/vocabulary.py`). `<n>grams_processed.db` is then
  the vocabulary; `vocabulary.txt` inside it is an export for people and
  for tune's probe words, never an input. The rule's record
  (`__rangemap__/vocabulary`: `removing`, then `done`, with the totals of
  what it removed) is written before the first deletion, so an interrupted
  rule finishes on the next run with the same totals, and a database whose
  record is not `done` is refused as a vocabulary. The count check has a
  fourth part: the database must hold what was emitted less what the rule
  removed. Longer n-grams read the vocabulary from that database
  (`CorpusLayout.vocabulary_db`), and with it how its tokens were made:
  the keep list is taken from the vocabulary's recorded inputs (a
  different one given on the n-grams is an error), and a difference in
  lowercasing, lemmatizing or how lemmas are made is refused, since tokens
  the two treat differently would be dropped without a word. `vocabulary`
  may instead name a word list in a file, which is taken as it is. Changing
  the size means preparing the 1-grams again, and then the n-grams: the
  recorded inputs differ and a resume is refused.
- **Lemmas use the tag only where spaCy's tables vouch for it.** The lookup
  table has one lemma per spelling; `ngram_prepare/lemmatizer.py` lets a
  token's Google tag override it only when an irregular form is listed for
  that part of speech, or the lookup's lemma is not a base form that part
  of speech has (English and French; nouns, verbs, adjectives, adverbs;
  Spanish; nouns and adjectives, with uninflected words left as they are;
  another language joins `TAG_LANGUAGES` once its tables are checked on
  real data). spaCy's rule
  lemmatizer is never run: with a coarse tag alone it strips suffixes from
  words it should leave (business -> busines). French œ/æ are written oe/ae
  before anything else (`spelling.py`), as its tables hold only that
  spelling, and accented capitals are lowercased, in Spanish too (elsewhere A-Z alone);
  both are the language's behaviour, not settings.
- **Scores are files.** A tuning search keeps one JSON file per scored
  cell-year (`scores/`) and per year pair (`pairs/`); `results.tsv`,
  `pairs.tsv`, `summary.*` are exports. Readers derive from the files.
- **Job arrays.** `slurm.jobs > 1` splits `tune`, `train` or `measure` over the tasks of
  a Slurm job array, each task in resume mode. `measure` splits by year: a
  task takes every N-th year (round-robin, `arrays.task_share`) and writes
  only its years. `train` splits by corpus resample, shared out the same
  way: the unit is a (year, resample) corpus file and the models fitted to
  it; each task writes a record of its units (`y<year>/c<cc>.json`), and a
  year's `year.json` is written once, under a claim file, by whichever
  task finds the year's models all on disk. `tune` splits by model (`arrays.task_chunk`:
  the plan cut into runs of about equal cost, one model a task at the
  limit), because a search has few years and many models; each task writes
  its own corpus files under its own spool directory, and what joins
  models is scored by whichever task finds them all on disk (a cell's row
  for a year, a year pair). `mode: restart` is refused under an array:
  the UI deletes first, then submits.
- **The cross-year scheduler** (`training/scheduler.py`) trains one queue of
  models in year order with corpora written ahead, keyed by a task's
  `corpus_key` (the year for tune, year × replicate for train).
- **The image carries JAX for downstream models** (the `jax` extra: JAX with
  the CUDA 12 wheels, NumPyro, BlackJAX), for projects that fit statistical
  models on lexichron's measures (first: occfem_bidir2's Kalman state-space
  models). The stages do not import it; keep it that way, so a broken GPU
  stack never touches the pipeline. The launchers pass `--nv` where a GPU is
  usable (`/dev/nvidiactl` and a device in `nvidia-smi -L`: a CPU job on a
  GPU node has the driver but no device) and set `JAX_PLATFORMS=cpu` elsewhere; `LEXICHRON_NV`
  overrides.
- **The update runs on the host, and the UI only asks for it.** An image
  cannot replace itself, and the host bridge stays Slurm-only: the UI ends
  with exit status 75 (`update.UPDATE_EXIT`) and the launcher that started
  it runs `container/host_update.sh`, then itself again. The UI checks for
  a release (one GET a day, cached in `~/.lexichron/`) only when
  `LEXICHRON_CAN_UPDATE=1` says such a launcher is there. A project is
  moved only when named (`--project`, or its own UI launcher), never as a
  side effect of another's update. Kernel names hold no version
  (`<project>-lexichron`), so an update swaps the image under the name
  notebooks hold; `new-project` removes the project's other kernels.
- **`<UNK>` default is `strip`** in training (drop the token, keep the n-gram
  if two real tokens remain).
- The image rebuilds gensim's `corpus_file` reader without the GIL
  (`scripts/patch_gensim.py`); without it a model is capped at a few cores.
  A development environment needs the same step (`docs/development.md`,
  step 4), and `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
  when a stage runs outside a batch script or the image.

## Running on NYU Torch (Eric's setup)

- Never run a stage on a login node. Tests and the UI are fine there. For a
  smoke test of a stage, run it on a compute node:
  `srun --account=torch_pr_772_general --cpus-per-task=16 --mem=48G --time=01:00:00 lexichron <stage> lexichron.yaml --set ...`
  For anything longer, write a batch script (`write_sbatch`, or the UI's Submit
  tab) and `sbatch` it; inside a job `$SLURM_CPUS_PER_TASK` sets the workers.
- Corpora live under `/scratch/edk202/NLP_corpora/Google_Books/`; the working
  corpus is `eng-us`, release `20200217`, 5-grams, tagged tokens only. Since
  2026-12-08 its filtered files, searches and ensembles are the treatment
  `occfem_bidir2` (`.../eng-us/<N>gram_files/treatments/occfem_bidir2/`,
  moved there by hand at Eric's request; he wants no untreated corpora of
  his own). The combined-English `eng` corpus and the COHA databases were
  deleted the day before on his word. The
  ensemble `training_run1` is the tuning search's axis pick, 100 dims, window
  5, min count 1, 10 epochs, skip-gram, `none` weighting (40 corpus × 2 seed
  replicates). For the occupation-gender project the valence yardstick
  undersells dimensionality: 300 dims raise the projections' correlation
  with CPS women shares from 0.64 to 0.73, so a second ensemble at 300 dims
  and 30 epochs (`vs300_w5_mc1_e30_sg1_wbnone`) is the planned follow-up.
- Put corpus files on node-local disk in jobs (`temp_dir: $TMPDIR`).
- Nothing on a login node should hold large data in memory; the pivoted
  database is hundreds of GB and is read in streaming scans only.
