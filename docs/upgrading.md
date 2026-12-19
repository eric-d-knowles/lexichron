# Upgrading from older versions

Running `new-project` with the new image brings a project up to date (see
[Updating a project](projects.md#updating-a-project-to-a-new-release)). Beyond that:

- **From 0.17.15, lemma tables** (`prepare.lemma_table`) are new and off unless set, so
  nothing made before changes. A corpus moved to a table is prepared again
  from its 1-grams: its vocabulary's lemmas were made by spaCy, and longer
  n-grams are refused a vocabulary made another way.
- **Before 0.17.14**, a Spanish corpus gave many nouns and adjectives the
  lemma of a verb (*parte* as *partir*), kept common stopwords under another
  word's lemma (*para* as *parir*, *como* as *comer*) and left accented
  capitals as they are. Prepare its 1-grams again, then its n-grams, and
  what is made from them. Other languages are unaffected.
- **Before 0.17.13**, Tune and Train scored every corpus on the bundled
  English tests (SimLex, WordSim, analogies, the valence axis). On a corpus
  in another language those scores mean nothing, nor does a cell suggested
  by them: run Tune again with `mode: restart`. English is unaffected.
- **Before 0.17.12**, a French corpus gave the adjectives *motivé*, *dominé*,
  *rusé* and *détesté* to their verb. **Before 0.17.11**, a French corpus kept six stopwords under the lemma of
  another word (*lui* as *luire*, *entre* as *entrer*). **Before 0.17.10**, a French corpus was prepared with accented capitals left
  as they are (*État* apart from *état*) and, before 0.17.9, without
  tag-based lemmas, with œ as printed, and with inflected words written as `['femme']`, which
  the letters-only rule then dropped. Prepare its 1-grams again, then its
  n-grams, and what is made from them. Other languages are unaffected.
- **Before 0.17**, the Prepare stage was called Filter and worked
  differently: word sequences were combined at Acquire, there were two
  always-keep lists, and the vocabulary was a file. Nothing made by an
  earlier version is read. Keep the raw databases (they are still valid
  unless they were acquired with combined sequences, which must be acquired
  again), write the settings anew (`examples/lexichron.yaml`; the section
  is `prepare`, the lists are `keep` and `combine`, the vocabulary settings
  are `vocabulary_size` and `vocabulary_year_range`), and run Prepare,
  Tune, Train and Measure again, the 1-grams first. The UI opens an older
  settings file all the same: it shows the corpus and the sections still
  read, names the ones it does not read (`filter`), and saving writes the
  file anew. The command line refuses such a file, so that a stage never
  runs on defaults in place of settings it did not take. The notebook-era
  `train`, `analyze` and `daviesprep` modules and their notebooks are gone:
  the stages replace them. COCA and the Movies corpus, which only they
  read, and analyses that compare vectors between years (drift, aligned
  projections) are not available until they are built on the stages.
  The image no longer carries the analysis libraries those modules used
  (pandas, matplotlib, scikit-learn, statsmodels, seaborn, openpyxl,
  NLTK): a project that imports one installs it in its own environment,
  `.venv/host-python -m pip install pandas matplotlib statsmodels`.
- **Before 0.14.6**, a project's kernel ran `.venv/host-python` and could not
  submit Slurm jobs; `new-project` now registers one that runs
  `.venv/host-kernel`. Before 0.14.9, `new-project` dropped `--env` and
  `--bind` settings not given again.
- **Before 0.10**, project launchers had no GPU support.
- **Before 0.9**, a tuning search kept only its tables; its next run or read
  imports them into per-cell score files.
