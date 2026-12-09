# Methods: what the stages compute, and why

The [README](../README.md) says what each stage does and how to run it. This
page is the detail a methods section needs: how lemmas are made, what a
tuning search scores and how it picks its suggestions, how the replicate
design gives a standard error, and what `measure` computes.

- [Lemmas and part of speech](#lemmas-and-part-of-speech)
- [Counts after filtering](#counts-after-filtering)
- [Hyperparameter search (`tune`)](#hyperparameter-search-tune)
- [Final models (`train`)](#final-models-train)
- [Your words' time series (`measure`)](#your-words-time-series-measure)
- [Davies corpora: records, tags and time](#davies-corpora-records-tags-and-time)

## Lemmas and part of speech

`lemmatize_by_tag`, on by default; English.
spaCy's lookup table gives one lemma per spelling: *building* becomes *build*
whether it is a noun or a verb. Google's tagged n-grams say which it is, and
the filter uses the tag where spaCy's tables vouch for the answer. For a
noun, verb, adjective or adverb:

1. an irregular form listed for that part of speech wins (*leaves* the noun
   is *leaf*; *better* the adjective is *good*);
2. otherwise the lookup's lemma stands if that part of speech can have it
   (*years* → *year*);
3. otherwise the word keeps its own form: *building* the noun stays
   *building*, *saw* the noun stays *saw*;
4. a word the tables do not know, or no tag: the lookup decides.

Nothing is ever stripped from an unknown word (spaCy's rule lemmatizer, given
only a coarse tag, turns *business* into *busines*). A vocabulary must be
lemmatized the same way as the n-grams filtered against it: each run records
how, and the stage refuses a mismatch, so after changing the setting run the
unigram filter again. Untagged n-grams always get the lookup alone.

## Counts after filtering

When spellings merge under one lemma their volume counts are added, so a
filtered record's volume count is an upper bound on the books it appears in.
Occurrence counts are exact.

## Hyperparameter search (`tune`)

Word2vec is a random fit: two trainings on the same corpus give different
vectors, and in a diachronic design that run-to-run variation is what
masquerades as change over time. `lexichron tune` measures it for a grid of
settings before any final model is trained.

- **The grid.** Each hyperparameter (vector size, window, min count, epochs,
  approach, weighting) takes one or more values; the UI shows them as rows
  of toggles. Every combination is a *cell*.
- **The years.** Not the whole study period: adjacent pairs spread over it
  (four pairs by default: 1968-69, 1985-86, 2001-02, 2018-19 for 1968-2019),
  or years you choose. Adjacent years let year-to-year agreement be measured.
- **The models.** Per cell and year: one model per seed (two by default) on
  the year's corpus, and one on each random half of it. A year's corpus is
  written once per weighting (``<UNK>`` tokens stripped by default; an
  n-gram is repeated log5 of its count times) and deleted afterwards.
- **The scores.** Agreement between two models is the mean overlap of the
  ten nearest neighbours of probe words sampled from every frequency decile,
  within the vocabulary the two share (and a Procrustes-aligned cosine as a
  second view). Three noise contrasts: *seed* (same corpus, another seed),
  *split-half* (the two halves of a year), *adjacent year*; and one change
  contrast, *period* (the first year of each sampled pair against the
  others, six comparisons for four pairs). The *change ratio* is period
  dissimilarity over adjacent-year dissimilarity — the between/within ratio
  of a one-way analysis of the neighbourhood differences — and says how
  far periods differ beyond year-to-year noise without assuming the change
  runs one way over the span (a first-vs-last *distant* pair is kept in
  `pairs.tsv` for reference). Every per-year overlap carries its standard
  error across probe words (`_se` in `results.tsv`), and every summary
  score its spread across years or pairs (`_sd`), shown as `0.590 ±.012` so
  that a difference between cells can be read against it. Quality:
  Spearman correlation on SimLex-999 and WordSim-353, analogy accuracy, and
  coverage of the vocabulary list. The image carries the three datasets
  under `/opt/lexichron/data` (fetched at build from gensim's repository,
  shape-checked, checksums in `SOURCES.md` there); a run records which
  file scored it. Elsewhere, set `similarity_dataset` / `analogy_dataset`
  or let gensim's own copies be found.
- **The axis yardstick.** Much diachronic work measures words by projecting
  them onto an axis between two sets of pole words. How well a model
  supports that is checked with the one axis every space has and every
  rater agrees on, valence: the pleasant/unpleasant lists of the
  implicit-association literature (Greenwald et al. 1998, as in Caliskan
  et al. 2017) define the axis in each model, and a lexicon of human
  valence ratings — the VADER lexicon (Hutto & Gilbert 2014, MIT licence),
  fetched into the image with the other datasets — is projected onto it.
  *Axis ρ* is the Spearman correlation between the projections and the
  ratings (validity); *axis seed*, *split* and *adjacent* the correlation
  of the projections between two models, each on its own axis
  (reliability of that kind of measurement, which is closer to what an
  axis analysis needs than neighbourhood overlap); *axis period* and *axis
  change* the period contrast and change ratio for projections. Any
  `word <tab> rating` file serves as the lexicon (`axis_lexicon`: Warriner
  et al.'s norms, say) and any two-line file as the poles (`axis_poles`),
  for a different axis; nothing in the default assumes a research question.
- **The tables.** `tuning/<name>/results.tsv` (cell x year), `pairs.tsv`
  (year pairs), `summary.tsv` and `summary.json` (per cell, with the
  change ratios). The scores themselves live one per file under
  `scores/` (a cell-year each) and `pairs/` (a year pair each); the tables
  are exports rebuilt from the files, and `lexichron inspect` and the
  Inspect tab read the files, so they are current whoever is still writing. The Inspect tab shows the columns in families
  (benchmarks, neighbourhoods, valence axis, or all) with the ± spreads on
  or off, so the table fits an ordinary window.
- **The suggestions.** Each family stars its own cell by its own rule, and
  says so: *benchmarks* — the highest mean of SimLex, WordSim, analogy and
  axis validity among cells within 0.02 of the best coverage (the best
  general-purpose space); *neighbourhoods* — the most stable by the mean of
  seed, split-half and adjacent-year overlap, within 0.05 of the best
  coverage and SimLex (for analyses built on nearest neighbours); *valence
  axis* — the most reliable axis measurement by the mean of split-half
  agreement (Spearman–Brown corrected to the full corpus) and adjacent-year
  agreement, within 0.02 of the best coverage and 0.01 of the best axis
  validity, and of the cells within one standard error of the best, the
  cheapest to train (for analyses that project words onto axes). Only
  cells scored on the most years are compared. The overall suggested cell
  is the axis family's when axis scores exist, the neighbourhoods' otherwise;
  the choice stays yours, and the columns are there to disagree with.
  With the Tune stage selected, the Inspect tab shows a search's scores:
  one row per cell (sortable by any column, the suggested cell starred),
  how far the search has got, and on selecting a cell its per-year rows
  and year pairs. `lexichron inspect <corpus>/tuning/<name>` prints the
  same table (`--key <cell>` adds that cell's years).
- **While it runs.** A cell is scored as soon as its models for a year are
  on disk, and its year pairs as soon as the later year's model exists, so
  the tables and the Inspect tab show a provisional picture at any point.
  Only one cell's models are in memory at a time: a few hundred MB per
  training process (`workers / workers_per_model` of them) plus the corpus
  writer, whatever the grid's size. The models of all years form one queue,
  costliest first, with corpora written a year ahead (how the queue is
  scheduled: [architecture.md](architecture.md#the-tuning-scheduler)).
- **Growing a grid.** Models are kept under `tuning/<name>/models/`; in
  resume mode a rerun with more values trains only the new cells, and
  scores already in the tables are kept rather than recomputed.
- **Splitting a search over jobs.** With *Jobs* above 1 on the Submit tab
  (or `--set tune.array_task=<i> --set tune.array_count=<N>` on a job you
  write yourself; a hand-written `#SBATCH --array` script may leave them
  to Slurm's variables), each task trains and scores every N-th sampled
  year, counting from its own, so every task gets an even mix of early
  and late years and they finish together. A year pair is scored by
  whichever task finds both years' models on disk, so the pairs are
  complete when the last task is; a task that finishes first reports its
  best cell as "so far". A task cannot restart a search (`mode: restart`
  is refused under an array): delete the search first, as the UI does.

## Final models (`train`)

`lexichron train` fits the cell you chose (the search's suggestion, copied
into the form by *Use its suggested cell*, or any other) for every year of
the study, as an ensemble per year rather than one model: `corpus_replicates`
resamples of the year's corpus, each fitted with `seeds_per_corpus` seeds.

- **Why replicates.** Anything measured on a word2vec model — a word's
  projection on an axis, say — carries two kinds of noise: the sample of
  text the model saw, and the fit (random initialisation and negative
  sampling). One model per year cannot tell either from change over time.
  A corpus replicate redraws every n-gram's repeat count from a Poisson
  with that count as its mean (`resampling: poisson`), which is another
  same-sized sample of books: with the `none` weighting a count-1 n-gram
  survives with probability 1 − 1/e. Two seeds on the same replicate
  isolate the fit's share. The design is nested (seeds within resamples: a
  seed index is a different fit on every resample), a two-level
  random-effects model whose arithmetic gives the error of any measurement
  made the same way on these models. The per-replicate models are the product and
  nothing is aligned: a scalar computed inside one model is unaffected by
  the arbitrary rotation between fits, so replicates are averaged, and
  their spread used, as they are.
- **What is written.** `models/<name>/train.json` records the cell, the
  years with data, the design and the ensemble seed (every replicate's
  resampling and training seeds derive from it and its coordinates, so the
  ensemble is reproducible from the manifest alone). Each year's models land
  in `y<year>/` as `c<corpus>_s<seed>.npz` (words, vectors and counts,
  readable with numpy), with a `year.json` of the corpus and model facts.
- **The noise profile.** `year.json` also carries a general-purpose
  measurement of the year's noise, with no research question assumed, in
  the three families the search scores. Each measures a scalar inside
  every replicate and decomposes its spread across the nested design into
  *corpus variance* (across resamples), *seed variance* (across seeds
  within a resample), the *standard error of the ensemble mean*
  (√(corpus/C + seed/(C·S))) and, where it applies, the *noise share*, that
  error's square against the spread across words. *Valence axis*: the
  valence lexicon's words projected onto each model's own
  pleasant–unpleasant axis (the `tune` yardstick), per word.
  *Neighbourhoods*: the overlap of probe words' nearest neighbours between
  the two seeds of one resample (the fit alone) and between consecutive
  resamples (text and fit together), within the year's common vocabulary,
  on the same footing as the search's seed and split-half overlap.
  *Benchmarks*: SimLex-999 and WordSim-353 correlations per replicate, as
  an ensemble mean with its standard error. The Inspect tab shows the
  years in a table with a *Columns* selector per family, and above it the
  profile of the years complete so far, averaged with the latest year's
  own figure, which says after the first year rather than the last whether
  the design is tight enough; it follows a running job. `lexichron inspect
  models/<name>` prints the same. The Progress tab shows how many of the
  current year's replicates exist. An ensemble trained before a family
  existed gains it from a run in resume mode, which rewrites the records
  from the models on disk without retraining. The same arithmetic on your
  own axis and words is the measurement error of your series: that is the
  `measure` stage, next.
- **Scale.** The default 20 × 2 is 40 models a year; 40 × 2 for a tight
  error estimate. Fifty years of 80 eight-minute models is about 140
  node-hours, so a run spans jobs: `mode: resume` trains only the models
  not on disk, and *Jobs* on the Submit tab splits the years over a job
  array exactly as for `tune` (round-robin, each task its own years, the
  per-year records written by the task that trained the year). Corpus
  resamples are written ahead of training by `corpus_writers` processes
  and deleted as their models finish; `temp_dir: $TMPDIR` keeps them on
  node-local disk.

## Your words' time series (`measure`)

`lexichron measure` is where a research question meets the models. It takes
one trained ensemble, a list of words, and one thing to measure, computes
that scalar inside every model of every year for every word, and writes each
word's series as the ensemble mean per year with its standard error and the
two parts of its variance. The settings file's `measure:` section names the
ensemble, the measure and its words; the Measure stage's form in the UI is
the same, its *Ensemble* setting a list of the corpus's ensembles, newest
first.

- **What can be measured.** Three kinds, all computed inside one model:
  `projection`, each word's cosine with the axis from the *negative* pole
  words' centroid to the *positive* pole words' (the poles as two lists, or
  a `poles_file` of two lines or of one `positive,negative` pair per line;
  pairs and lists give the same axis, since the mean of the pairwise
  differences is the difference of the means); `similarity`, each word's
  cosine with the centroid of the `target` words (one word: the plain
  cosine); and `frequency`, the word's share of the model's tokens, whose
  error is the text's alone. At least three pole words per side must be in
  a model for its axis to be built; the per-year record says how many were.
  A word may be a group, `surgeon|physician|doctor`: one series whose value
  in each model is the mean of the members' values, so its error across the
  ensemble is exact where averaging the members' series afterwards would
  have to take their errors as independent.
- **Why nothing is aligned.** Each of these is a cosine or a count computed
  in one model's own space, so the arbitrary rotation between fits does not
  touch it, and a year's replicates are averaged, and their spread used, as
  they are. That is the border this stage keeps to: a lexeme's *vector*
  over time, or a construct's centroid tracked across years, compares
  vectors between models and needs every replicate rotated into a common
  frame first (one Procrustes rotation per replicate), a different
  operation that lexichron does not yet provide. Most questions of that
  kind have a within-model form, a word's cosine with a fixed set of
  reference words, say, which this stage measures with no alignment and a
  clean error.
- **The error.** Per word and year: the *mean* over the year's replicates,
  the *standard error* of that mean, √(corpus var / C + seed var / n), and
  the two variances, from the same nested arithmetic as the `train` noise
  profile; and *n*, the replicates that had the word, since a rare word can
  miss a resample's min count (it is then averaged over the replicates that
  have it, and a word found in one resample only gets the error of its
  seeds alone, flagged by its n). Per year, the summary gives the *noise
  share*: the squared standard error against the variance of the means
  across your words, how much of the spread between them is noise.
- **What is written**, under `models/<ensemble>/measures/<name>/` (or
  `out_dir`): `measure.json` (the specification and the ensemble it ran on);
  per year, `y<year>.json` (the per-word statistics, pole or target
  coverage, the summary) and `y<year>.npz` (the raw corpus × seed × word
  values, for your own statistics); `series.tsv`, long, one row per year and
  word (`year, word, mean, se, n, var_seed, var_corpus`), and `summary.tsv`,
  one row per year, both rebuilt from the year files after every year. One
  name holds one specification: a run under an existing name with a
  different kind, word list or poles is refused (give it another name, or
  `mode: restart`). A year whose models are not all trained yet is left
  pending and filled in by a later run in resume mode, so a measure can be
  started while `train` is still running. The Inspect tab shows a measure's
  years × words, with *Show* switching between means, standard errors, both
  and n, and the error summary above it; `lexichron inspect
  models/<ensemble>/measures/<name>` prints the same.
- **From Python.** The stage is a plain function and the files are plain:

  ```python
  from lexichron.stages.measure import measure_series
  out = measure_series(5, "20200217", "eng-us", "/scratch/me/NLP_corpora/Google_Books",
                       ensemble="eng-us-final", name="gender", kind="projection",
                       words=["doctor", "nurse", "engineer"],
                       positive=["he", "him", "man", "men"], negative=["she", "her", "woman", "women"])
  import pandas as pd
  series = pd.read_csv(f"{out}/series.tsv", sep="\t")      # year, word, mean, se, n, ...
  ```

  `lexichron.training.measures` has the kernels themselves (`projection`,
  `similarity`, `frequency`, each `(Vectors, Spec) -> values`) for measuring
  one model, and `lexichron.training.ensemble.word_components` turns a
  (corpus, seed, word) cube of any within-model scalar into the same
  per-word statistics.
- **Scale.** Reading the models is the cost: a year of 40 models of 300
  dimensions is a few gigabytes decompressed, read `workers` models at a
  time (8 by default; each holds a whole model in memory). The default
  Slurm settings ask for 8 CPUs and 16 GB; *Jobs* splits the years over a
  job array as for `tune` and `train`.

## Davies corpora: records, tags and time

**What a record is.** A document is cut into units of text whose words
really were next to each other: at sentence-final punctuation (`.`, `?`, `!`
as tokens of their own), at paragraph and headline marks, and wherever the
corpus removed words for copyright (COHA leaves ten `@` for every two
hundred words). None of those tokens is kept. A unit is stored under its
document's year with how often it occurred and in how many documents, the
shape of an n-gram record, so every later stage treats it as a long n-gram.
A stretch with no such break for `max_unit_tokens` (500) tokens is cut
there; in COHA none is that long.

**Tagged or untagged** (`ngram_type`), as for Google's files. `tagged` reads
the word/lemma/part-of-speech edition (`wlp/`) and stores each token with a
coarse tag, `building_NOUN`, mapped from the corpus's CLAWS7 tag (the first
alternative of an ambiguous tag; proper nouns are `NOUN`, as in Google's
files). The filter then makes lemmas by tag exactly as it does for tagged
n-grams, which is what makes a COHA series comparable with a Google Books
one. `untagged` reads the plain-text edition (`text/`) and stores bare
words, which get the lookup lemma. The two editions hold the same text and
are cut into the same units. Use the same `ngram_type` and `genres` for the
tokens and the sentences; a vocabulary lemmatized the other way is refused
at filter time, but nothing checks the genres.

**Genres** are chosen when the corpus is acquired, not later: the database
has no place for them. Another selection is another `db_path_stub`.

**Time.** A document's own year is stored. One year of COHA is little text
(a tuning search on 2004 and 2005 trained usable models, but two halves of a
year's text agreed on almost none of a word's nearest neighbours), so set
the filter's `bin_size` (5 or 10) unless you have a reason not to. Set the
same `bin_size` on the tokens, so the vocabulary's year range asks a word to
occur in every bin rather than every year.

A binned database holds each bin under its first year (1965, 1970, ... for
five-year bins). Tune and train read the bin size from the filter's record
in the database: train makes an ensemble for every bin the study period
touches (1968-2009 gives 1965 ... 2005, the first bin holding 1965-1969),
tune samples bins and scores two bins in a row as adjacent, and chosen
`sample_years` must be bins' first years. A rare word can be present in a
bin and still too thin to measure: check each word's count per bin before
reading its estimates.
