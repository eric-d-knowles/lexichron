# lexichron

Tools for studying semantic change with word embeddings trained on large
historical corpora. lexichron acquires Google Books Ngrams (1- to 5-grams) or
one of Mark Davies' corpora (COHA so far), transforms and filters the text,
searches word2vec hyperparameters for stable models, trains each year as an
ensemble of replicate models, and measures your words' time series with
error bars from those ensembles.

It is for researchers who want those series without building the pipeline
themselves. It is meant to run on an HPC cluster under Slurm, and most of it
can be done from a terminal interface with no YAML or batch scripts to
write.

## Contents

- [The pipeline](#the-pipeline)
- [What you need](#what-you-need)
- [Install](#install)
- [Updating](#updating)
- [Getting started](#getting-started)
- [The terminal interface](#the-terminal-interface)
- [The stages](#the-stages): [Acquire](#acquire), [Prepare](#prepare),
  [Tune](#tune), [Train](#train), [Measure](#measure)
- [Treatments](#treatments)
- [Davies corpora (COHA)](#davies-corpora-coha)
- [Command line and Python](#command-line-and-python)
- [Working from notebooks](#working-from-notebooks)
- [Output files](#output-files)
- [Provenance](#provenance)
- [Further documentation](#further-documentation)
- [Citation](#citation)
- [Support and maintenance](#support-and-maintenance)

## The pipeline

Five stages, each run from the terminal interface, from one settings file
(`lexichron <stage> lexichron.yaml`), or from Python:

| Stage | What it does |
|---|---|
| `acquire` | Downloads a Google Books release (or reads a Davies corpus you hold) into a database of per-year counts. |
| `prepare` | Transforms the tokens (joins word sequences such as "working class" into `working-class`, lowercases, lemmatizes) and excludes what you do not want (stopwords, non-alphabetic, short and rare words). Run on 1-grams it makes the vocabulary; run on 2-5-grams it holds them to that vocabulary and writes them by year, which is what training reads. |
| `tune` | Trains a grid of word2vec settings on a few sampled years and scores each for stability and quality. It suggests a setting and leaves the choice to you. |
| `train` | Trains the chosen setting for every year as an ensemble of replicate models and reports each year's noise. |
| `measure` | Computes a number for your words in every replicate (a projection onto an axis, a similarity, a frequency) and writes each word's series with standard errors. |

N-gram corpora can be English, Chinese (simplified), French, German, Hebrew,
Italian, Russian or Spanish. A Davies corpus goes through the same stages;
only acquisition differs. Every stage resumes after an interruption, and
acquire and prepare check that their output holds exactly the counts they
read.

## What you need

- Linux on an Intel or AMD (x86-64) processor, with Apptainer or
  Singularity. A Slurm cluster is what lexichron is built for.
- On your own computer: a Linux machine works once Apptainer is installed,
  and so does Windows through WSL2 with Apptainer installed there. Macs are
  not supported: Apptainer runs only on Linux, and the image is built for
  Intel and AMD processors, which a current Mac does not have. Without Slurm you run each stage from the interface's
  *Run* tab, which is realistic for a small corpus (COHA, or Google's
  1-grams) and not for the 5-grams.
- Many cores (30 or more recommended for the large corpora).
- Memory: acquisition needs about 3 GB plus up to 1 GB per worker; preparing
  about 0.9 GB per worker plus 4 GB. 80 GB or more is comfortable for 5-grams.
- Disk: several TB for the largest corpora, on fast storage, plus a few GB
  of node-local temporary space (`$TMPDIR`).

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/eric-d-knowles/lexichron/main/install.sh | bash
```

This pulls the current release image (about 4 GB) into `$SCRATCH/lexichron/`
(or `~/.lexichron/`) and puts two commands in `~/.local/bin`:

- `lexichron-ui`: the terminal interface, the easiest way to download and
  process a corpus.
- `lexichron`: the command line, e.g. `lexichron acquire lexichron.yaml`.

Nothing is compiled, and both commands find Apptainer or Singularity
themselves. If the login nodes' network is slow, run the installer on a
compute node. To install a particular version, download `install.sh` and
run `LEXICHRON_VERSION=0.17.14 bash install.sh`. More options, and what to do when a download breaks:
[docs/projects.md](docs/projects.md#the-installers-options).

## Updating

When a newer release exists, the UI shows an **Update to X.Y.Z** button in
its top bar. Press it and the UI closes, downloads the new image in the
terminal, and opens again. From a shell, `lexichron update` does the same,
and `lexichron update --check` only says what exists.

- A release that changes only the third number (0.17.0 to 0.17.1) leaves
  your settings files, corpora, searches and ensembles usable.
- A release that changes the first or second number (0.17 to 0.18) does not
  read work made by the older one: you write the settings again and rerun
  the pipeline from Prepare. The update says so before it installs
  anything. Finish, or set aside, what depends on the older version first.

Jobs already queued or running keep the image they were written for. The
update lists image files nothing uses any more and asks before deleting
them. A project made for notebooks is updated on its own, when its work
allows: see [Working from notebooks](#working-from-notebooks).

## Getting started

This walk-through takes one Google Books corpus from download to a word's
time series, in the terminal interface. Every step can also be run from the
command line with the same settings.

**1. Start the interface.** Run `lexichron-ui` on a login node. It works
over plain SSH.

**2. Say where corpora live.** The top row of the *Corpus* box is the
directory that will hold your corpora. While it is empty it offers the
usual place under your scratch directory; press Tab to accept it.

**3. Acquire the 1-grams.** Press *New corpus*, choose the corpus (for
example `eng-us`) and n-gram size 1, and press *Create*. The Acquire form
opens; its defaults are sensible. On the *Submit* tab, enter your Slurm
account and press *Submit to Slurm*. The *Progress* tab follows the job.

**4. Prepare them into a vocabulary.** In the treatment dropdown choose *New
treatment…* and give it a name (see [Treatments](#treatments); a name for
your project will do). The Prepare form opens. Set the vocabulary size, add
any words you must not lose to *Keep as written*, and submit. What is left
is the set of words everything later is restricted to.

**5. Acquire and prepare the 5-grams.** Press *New corpus* again with n-gram
size 5, and submit Acquire as before. This is the large download. When it
is done press *Prepare*; the interface offers the treatment name you used
for the 1-grams, and the 5-grams are held to that treatment's vocabulary.

**6. Tune.** Choose the *Tune* stage, name the search, pick the values to
try for each hyperparameter, and submit. The *Inspect* tab shows the scores
as they arrive and stars a suggested setting.

**7. Train.** Choose *Train*, name the ensemble, press *Use its suggested
cell* (or enter your own settings), and submit. For a long study period set
*Jobs* above 1 to spread the work over a job array.

**8. Measure.** Choose *Measure*, pick the ensemble, the kind of measure,
your words and (for a projection) the two sets of pole words, and submit.
The result is `series.tsv` under the ensemble's `measures/<name>/`
directory: one row per year and word, with the mean and its standard error.

Without Slurm, the *Run* tab's *Run here* button runs the stage where the
interface is running. Use it for small tests or inside an interactive
allocation, never for a large job on a login node.

## The terminal interface

`lexichron-ui` opens the settings file you saved last;
`lexichron-ui /path/to/lexichron.yaml` opens a particular one.

Two bars sit above the tabs:

- **Corpus**: the corpus everything acts on. The first row is the directory
  that holds your corpora. The second row has a dropdown for each part of a
  corpus's identity: the corpus, its release, the n-gram size (for a Davies
  corpus, tokens or sentences) and the treatment. Each lists what exists
  given the choices to its left. A message appears in the box's bottom
  border only when something is in the way, such as nothing acquired yet.
  *New corpus* sets up one that does not exist yet.
- **Stage**: Acquire, Prepare, Tune, Train or Measure. A stage whose input is
  missing is greyed out, with the reason as its tooltip.

The tabs:

- **Settings**: the stage's form, with rarely used settings under
  *Advanced*. Hover a `?` or press F1 for help on a setting. Problems are
  reported as you type. *Save settings* writes `lexichron.yaml` beside the
  database it describes.
- **Run**: runs the stage here.
- **Submit**: the Slurm account, partition, CPUs, memory and time, with
  defaults for each stage and a note on how to size the job. *Submit to
  Slurm* writes a batch script and submits it; *Write batch script* only
  writes it. *Jobs* above 1 (tune, train and measure) makes a job array.
  The tab asks before submitting a job that looks too small for its
  memory, and before anything that would delete earlier output. Your
  account and partition are remembered for every corpus.
- **Progress**: recent runs, newest first, each with a progress bar, what is
  being worked on, any problems, and the end of the log. Your Slurm jobs
  are listed below with a cancel button. The interface can be closed and
  reopened while a job runs.
- **Inspect**: look inside a database or vocabulary file and see how it was
  made. With Tune, Train or Measure selected, it shows a search's scores,
  an ensemble's years and noise, or a measure's years × words.

## The stages

### Acquire

**What it does.** Downloads one Google Books release for one corpus and
n-gram size and writes `<n>grams.db`, which holds every n-gram with its
count in each year. Worker processes download and parse the files in
parallel; more workers finish sooner.

**Settings that matter.**

- `ngram_type`: tagged n-grams (`working_NOUN`) or untagged. Tagged ones
  give better lemmas later.
- `workers`: how many files are processed at once.

**What can go wrong.**

- *The job is interrupted.* Run it again: it does only the files not yet
  done.
- *A file fails to download* after three attempts. The run finishes the
  others and exits with an error; a rerun fetches only what is missing.
- *The count check fails.* After the download the database's totals must
  equal what the files contributed (`verify_counts`, on by default). A
  failure means the database should not be used; acquire it again.

### Prepare

**What it does.** Turns the acquired database into the one the later
stages read. It changes tokens (*transform*) and drops them (*exclude*),
and the stage runs twice for a corpus:

1. On the **1-grams** it makes the vocabulary. `1grams_processed.db` ends
   up holding the tokens that pass every rule, the vocabulary size last,
   and nothing else. A list of them is written inside it as
   `vocabulary.txt`, for you to read.
2. On the **longer n-grams** it keeps the tokens in that vocabulary and
   writes `<n>grams_pivoted.db`, organized by year, which is what training
   reads.

In the longer n-grams a token that is excluded becomes `<UNK>`, so the
n-gram keeps its shape.

**Settings that matter.** The form groups them by what they do.

- **Transform** is what is done to every token, in this order: joining
  word sequences into one token (`combine`, below), lowercasing, and
  lemmatizing (*women* becomes *woman*). Years can be binned together
  (`bin_size`). For tagged English, French and Spanish n-grams the part-of-speech tag decides
  between lemmas where it can: *building* the noun stays *building*, while
  *building* the verb becomes *build*. In French, œ is always written oe
  (*sœur* becomes *soeur*), so write it that way in Measure's word lists.
- **Keep as written** (`keep`) is one list of tokens that are exempt from
  all of it; see below.
- **Exclude** is what is dropped: stopwords, tokens that are not purely
  letters, tokens shorter than `min_len`, and, for 1-grams, every token
  that is not among the `vocabulary_size` most frequent (optionally
  counting only words present in every year of a range). For longer
  n-grams the one rule is the vocabulary. Last, an n-gram with fewer than
  `min_context_tokens` real tokens left is dropped whole.

**Keep as written** names the tokens your study depends on. Write each one
as it should appear in the database: nothing changes it, and no rule
excludes it, the vocabulary size included.

- `boys` keeps the plural apart from *boy*. Without the entry, lemmatizing
  folds *boys* into *boy*. With it, *boys*, *Boys* and *BOYS* all become
  `boys`.
- `Boys`, with a capital, keeps that spelling alone and writes it as it
  is. An entry with a capital always means exactly that spelling.
- `boy` changes nothing about *boys*, which still becomes *boy*; it
  guarantees `boy` its place however rare it is. So `nurse` is enough to
  keep *nurse* and *nurses* together.
- `kind_ADJ`, with a part-of-speech tag, gives the adjective its own token
  (written `kind_ADJ`) apart from the far commoner noun, which stays
  `kind`. Use that name wherever you list the word later. It needs a
  corpus acquired with tags; see
  [methods](docs/methods.md#tokens-kept-as-written) for the tags and the
  limits.
- A different word needs its own entry: `he` does not keep *him*.

Set the list where the vocabulary is made, on the 1-grams. The longer
n-grams of the same treatment use that list without being told, so the two
are always transformed alike.

**Combine sequences** (`combine`, longer n-grams) joins words that belong
together. `working class` becomes `working-class`, and `a . i . => A.I.`
names the token itself. A sequence written in lowercase matches the words
however the text capitalizes them; one with a capital (`New York`) matches
that spelling alone. The token is written as made: it is never lemmatized
and never excluded, so to fold a plural say so in the entry (`human beings
=> human-being`). Where several n-grams become the same, their counts are
added.

**Long lists.** Both lists are stored in the settings file, which is the
record of how a treatment was made. To bring in a list you have as a text
file (one entry per line; blank lines and lines starting with `#` are
skipped), open the list's editor with *Edit…*, type the file's path and
press *Import*. *Export* writes the list out in the same form, to edit
elsewhere or import into another treatment. From the command line,
`keep_file` and `combine_file` read such a file each time the stage runs.

**What can go wrong.**

- *No vocabulary.* Preparing longer n-grams needs the prepared 1-grams of
  the same treatment. Prepare the 1-grams first.
- *A resumed run is refused.* A resume must use the settings the run
  started with. If you changed the rules, a list or the vocabulary size,
  start over with `mode: restart`. After changing anything on the 1-grams,
  prepare the longer n-grams again too.
- *The vocabulary was made differently.* The 1-grams and the longer
  n-grams must be lowercased and lemmatized alike. Give both the same
  settings.
- *The count check fails.* The run checks that it read everything in the
  source, that what it read equals what it kept plus what it dropped, and
  that the vocabulary holds exactly what the size rule left. A failure
  means the database should not be used.

The lemma rules in full: [docs/methods.md](docs/methods.md#lemmas-and-part-of-speech).

### Tune

**What it does.** Word2vec is a random fit: two trainings on the same text
give different vectors, and in a study over time that run-to-run variation
can pass for change. `tune` measures it, for a grid of settings, before any
final model is trained. It trains each setting on a few sampled years and
scores the results.

**Settings that matter.**

- **The grid.** Each hyperparameter (vector size, window, minimum count,
  epochs, approach, weighting) takes one or more values. Every combination
  is a *cell*.
- **The years.** By default four pairs of adjacent years spread over your
  study period, or years you choose.
- `name`: a search's name. A named search can be resumed, grown with more
  values (only the new cells are trained), and split over a job array:
  *Jobs* on the Submit tab shares the models out, up to one model to a
  job, so a cluster that lets you run hundreds of small jobs finishes a
  search in about the time of its slowest model.

**What it scores.** Three families, each with its own suggested cell:

| Family | What is scored | Use it when |
|---|---|---|
| Neighbourhoods | How far two models agree on words' ten nearest neighbours: across seeds, across two halves of a year's text, and across adjacent years | Your analysis is built on nearest neighbours |
| Benchmarks | Agreement with human similarity ratings (SimLex-999, WordSim-353), analogy accuracy, vocabulary coverage | You want the best general-purpose space |
| Valence axis | How reliably and validly words project onto a pleasant-unpleasant axis, checked against human valence ratings | Your analysis projects words onto an axis |

Each score is shown with its spread, so a difference between cells can be
read against the noise. The overall suggestion is the valence-axis
family's. It is a suggestion: the stage never applies a choice, and the
columns are there for you to disagree with. The human ratings are in English,
so for a corpus in another language only the first family is scored, and its
suggestion is the overall one.

**What it writes.** `tuning/<name>/summary.tsv` (one row per cell),
`results.tsv` (cell by year) and `pairs.tsv` (year pairs). The *Inspect*
tab and `lexichron inspect <corpus>/tuning/<name>` show the same table, at
any point while the search runs.

Every score and suggestion rule, with thresholds and sources:
[docs/methods.md](docs/methods.md#hyperparameter-search-tune).

### Train

**What it does.** Fits the cell you chose for every year of the study, as
an ensemble per year: `corpus_replicates` resamples of the year's text,
each fitted with `seeds_per_corpus` random seeds.

**Why an ensemble.** Anything measured on a word2vec model carries two
kinds of noise: the sample of text the model saw, and the randomness of the
fit. One model per year cannot tell either from change over time. Resampling
the text and repeating the fit shows how much each contributes, and that is
what gives every later measurement a standard error. The models are kept
separate; nothing is averaged or aligned.

**Settings that matter.**

- The six hyperparameters, copied from a search by *Use its suggested cell*
  or entered by hand.
- `corpus_replicates` × `seeds_per_corpus`: the default 20 × 2 is 40 models
  a year; 40 × 2 gives a tighter error estimate.
- `name`: the ensemble's name. A named ensemble can be resumed and split
  over a job array (*Jobs* on the Submit tab): up to one job for each
  year's corpus replicate, each training that replicate's models.
- `temp_dir: $TMPDIR` keeps the resampled text on node-local disk.

**What it writes.** Under `models/<name>/`: `train.json` (the settings and
the seed everything derives from, so the ensemble can be reproduced), and
per year a directory `y<year>/` of models (`c<corpus>_s<seed>.npz`: words,
vectors and counts, readable with numpy) and a `year.json`.

**Reading the noise profile.** Each year's record includes a general
measure of that year's noise, split into the part from the text and the
part from the fit. The *Inspect* tab shows it from the first finished year,
so you can tell early whether the design is tight enough. The arithmetic:
[docs/methods.md](docs/methods.md#final-models-train).

**Scale.** A full study is a large job. A run in resume mode trains only
the models not yet on disk, so it can span several jobs.

### Measure

**What it does.** Takes one trained ensemble, a list of words and one thing
to measure. It computes that number inside every model of every year for
every word, and writes each word's series as the mean per year with its
standard error.

**What can be measured.**

| Kind | The number | You give |
|---|---|---|
| `projection` | Each word's position on an axis running from one set of pole words to another | `positive` and `negative` pole words (at least three of each must be in a model) |
| `similarity` | Each word's cosine similarity to a set of target words | `target` |
| `frequency` | The word's share of the text | nothing more |

A word may be a group, `surgeon|physician|doctor`, measured as one series.
Write each word as it is in the models: `kind`, or `kind_ADJ` for a token
that Prepare kept under its tag. A long list is imported from a text file,
one word per line, in the window that *Edit…* opens beside the words and
beside each pole.

**What it writes**, under `models/<ensemble>/measures/<name>/`:

- `series.tsv`: one row per year and word, with `mean`, `se`, `n` (how many
  replicates had the word) and the two parts of the variance.
- `summary.tsv`: one row per year, including how much of the spread between
  your words is noise.
- `y<year>.npz`: the raw values for every replicate, for your own
  statistics.

One name holds one specification: to measure something else, give it
another name. A measure can be started while `train` is still running;
years not yet trained are filled in by a later run.

**What it does not do.** Every measure here is made inside one model, which
is why no alignment between models is needed and the errors are clean.
Following a word's *vector* across years is a different operation that
lexichron does not provide yet. Most such questions can be asked as a
similarity to a fixed set of reference words instead.

The error arithmetic and the reasoning:
[docs/methods.md](docs/methods.md#your-words-time-series-measure).

## Treatments

Two projects can need the same corpus prepared two ways: another keep list,
other word sequences combined,
other rules, a different vocabulary size. The download does not depend on
any of that, so the raw database is made once and shared. Each prepared
version is a *treatment*: a name under which Prepare, Tune, Train and
Measure keep everything they write.

```
eng-us/1gram_files/
    1grams.db                          acquired once, shared
    lexichron.yaml                     the Acquire settings
    treatments/occfem/
        1grams_processed.db            this treatment's vocabulary
        lexichron.yaml                 its settings
eng-us/5gram_files/
    5grams.db                          acquired once, shared
    lexichron.yaml                     the Acquire settings for the 5-grams
    treatments/occfem/
        5grams_pivoted.db              held to the vocabulary above
        tuning/  models/               its searches and ensembles
        lexichron.yaml
```

- **Starting one.** In the interface, choose *New treatment…* in the
  treatment dropdown and name it (letters, digits, `-` and `_`). Started
  while another treatment is in view, the new one begins as a copy of its
  settings. Pressing Prepare, Tune, Train or Measure on a corpus with no
  treatment chosen asks for one.
- **Use the same name for the 1-grams and the longer n-grams.** A
  treatment's n-grams are held to the vocabulary its own 1-gram
  run made. If that vocabulary is missing the run stops and says so; it
  never borrows another treatment's.
- **One settings file per treatment**, the record of how that version was
  prepared, tuned, trained and measured. The Acquire settings are in the
  corpus's own file, beside the raw database. To reproduce a treatment, a
  colleague needs both files.
- **What a treatment cannot vary** is anything fixed at Acquire: tagged or
  untagged tokens, a Davies corpus's genres. Those
  need a database of their own.
- **Deleting.** `mode: restart` under a treatment deletes that treatment's
  output only. Acquire's `overwrite_db` deletes the database every
  treatment was prepared from, and the prompt lists them.
- **Size.** Each treatment of the longer n-grams has its own prepared
  database, which for the English 5-grams is hundreds of gigabytes. 1-gram
  treatments are small.

From the command line a treatment is `treatment: <name>` under `corpus` in
a settings file with no `acquire` section. A settings file with no
treatment still works there; the interface shows such a corpus as
*(unnamed)*.

## Davies corpora (COHA)

Mark Davies' corpora (english-corpora.org) are licensed, so lexichron never
downloads them: you point it at the files you hold. COHA, the Corpus of
Historical American English, is supported, in the layout of its 2015 files.
The other corpora are not read yet.

```yaml
corpus:
  source: davies
  name: coha
  unit: tokens                 # tokens first, then sentences
  db_path_stub: /scratch/$USER/NLP_corpora/Davies

acquire:
  source_dir: /scratch/$USER/NLP_corpora/english-corpora/COHA   # holds wlp/ and text/; only read
  ngram_type: tagged           # tagged reads wlp/, untagged reads text/
  # genres: [fic, mag]         # default: all four (fic, mag, news, nf)
```

- **Two databases, in this order.** `unit: tokens` holds the corpus's single
  words, like Google's 1-grams: preparing it makes the vocabulary. `unit:
  sentences` holds the running text, which is held to that
  vocabulary and is what tune, train and measure read. Acquire and prepare
  the tokens, then acquire and prepare the sentences.
- **Use the same `ngram_type` and `genres` for both.** Nothing checks the
  genres for you.
- **Genres are fixed when the corpus is acquired.** Another selection needs
  another `db_path_stub`.
- **Bin the years.** One year of COHA is too little text for a stable
  model, so set Prepare's `bin_size` (5 or 10) on both the tokens and
  the sentences. Training then makes one ensemble per bin, named by the
  bin's first year.
- **Rare words.** A word can be present in a bin and still too thin to
  measure. Check each word's count per bin before reading its estimates.

```
{db_path_stub}/coha/
    token_files/       tokens.db, tokens_processed.db (with vocabulary.txt), lexichron.yaml
    sentence_files/    sentences.db, sentences_pivoted.db, tuning/, models/, lexichron.yaml
```

How the text is cut into records, and how tags are mapped:
[docs/methods.md](docs/methods.md#davies-corpora-records-tags-and-time).

## Command line and Python

A settings file describes one corpus: a `corpus` section (release, name
such as `eng-us`, n-gram size, directory, and optionally a treatment) and a
section per stage. `examples/lexichron.yaml` is a commented template, and
the interface's *Save settings* writes the same file.

```bash
lexichron acquire lexichron.yaml                       # download and ingest
lexichron prepare lexichron.yaml                       # prepare the acquired database
lexichron tune lexichron.yaml                          # hyperparameter search
lexichron train lexichron.yaml                         # the final models
lexichron measure lexichron.yaml                       # your words' series
lexichron acquire lexichron.yaml --set acquire.workers=20   # override a setting
lexichron prepare lexichron.yaml --dry-run             # show the call, don't run it
```

Misspelled or missing settings are reported before anything runs. When the
settings would delete earlier output (`acquire.overwrite_db`, or `mode:
restart`), the command says what and how much, and asks first. A batch job
cannot answer, so there it needs `--yes`, and otherwise stops without
deleting anything.

`lexichron inspect` looks inside what the stages wrote. It only reads, so
it is safe on a login node:

```bash
lexichron inspect 5grams_pivoted.db --prefix "[2011] nuclear"   # records in a database
lexichron inspect 5grams_pivoted.db --info                      # how the database was made
lexichron inspect tuning/my-search                              # a search's scores
lexichron inspect models/my-ensemble                            # an ensemble's years and noise
lexichron inspect models/my-ensemble/measures/gender            # a measure's years x words
```

`lexichron lemmas` makes a table of dictionary forms for a language from
Wiktionary (word, part of speech, lemma), with a few choices of convention:

```bash
lexichron lemmas de /path/to/lemma-tables --frequencies /path/to/ger/1gram_files/1grams.db
```

The UI's **Lemma tables** button opens the same thing as a form. The
Prepare stage takes its lemmas from a table when `lemma_table` names one
(spaCy otherwise); see
[docs/reference.md](docs/reference.md#lemma-tables-from-wiktionary).

Each stage is also a plain Python function taking the same settings:

```python
from lexichron.stages.measure import measure_series
out = measure_series(5, "20200217", "eng-us", "/scratch/me/NLP_corpora/Google_Books",
                     ensemble="my-ensemble", name="gender", kind="projection",
                     words=["doctor", "nurse", "engineer"],
                     positive=["he", "him", "man", "men"], negative=["she", "her", "woman", "women"])
import pandas as pd     # not part of lexichron: %pip install pandas
series = pd.read_csv(f"{out}/series.tsv", sep="\t")      # year, word, mean, se, n, ...
```

## Working from notebooks

To use lexichron from your own notebooks and scripts, make a project
environment. Choose a directory for the project and run:

```bash
apptainer run --app new-project $SCRATCH/lexichron/images/lexichron-0.17.14.sif /scratch/$USER/projects/my-project
```

(On a Singularity cluster, type `singularity` for `apptainer`.) This
creates `my-project/.venv`, a Python environment that has lexichron and its
dependencies, installs the directory's `requirements.txt` if there is one,
and registers a Jupyter kernel. Then:

- **Open a notebook** in JupyterLab, Positron or VS Code and pick *Python
  (my-project | lexichron 0.17.14)* from the kernel menu. The `notebooks/`
  folder of the repository has examples to copy.
- **Add packages** with `%pip install <package>` in a notebook. They go
  into the project's `.venv` and persist. The image holds what lexichron
  itself needs and no analysis libraries, so pandas, matplotlib and the
  like are yours to add.
- **Run a script** with `/path/to/project/.venv/host-python my_script.py`,
  which works in Slurm batch scripts too.
- **Update to a new release** with `lexichron update --project
  /path/to/project`, or with the Update button of the project's own UI
  (`.venv/lexichron-ui`). Your packages, data and notebooks are kept, and
  the notebooks keep their kernel: restart it to run the new release.

The image also carries JAX with GPU support, NumPyro and BlackJAX, for
statistical models fitted on lexichron's output. Details of all of this:
[docs/projects.md](docs/projects.md).

## Output files

Everything is written under the directory you give as `db_path_stub`. It
may name environment variables (`/scratch/$USER/NLP_corpora/Google_Books`),
so one settings file serves everyone on a cluster.

```
{db_path_stub}/{release}/{name}/{N}gram_files/
    {N}grams.db                 the n-grams as downloaded (acquire)
    1grams_processed.db         the vocabulary: the prepared 1-grams (prepare)
    1grams_processed.db/vocabulary.txt   a list of its tokens, most frequent first
    {N}grams_pivoted.db         prepared 2-5-grams by year: what training reads (prepare)
    tuning/<name>/              a hyperparameter search (tune)
    models/<name>/              an ensemble of final models (train)
    models/<name>/measures/<name>/      a measure's series (measure)
    logs/                       one log per prepare run
    lexichron.yaml              the settings
    .lexichron/runs/            progress records of every run
```

With a treatment, everything in that listing except the downloaded database
is under `treatments/<treatment>/` in the same directory. A Davies corpus
is laid out as `{db_path_stub}/{name}/token_files/` and `sentence_files/`.

## Provenance

Every database a stage finishes carries a record of how it was made: which
stage and which lexichron version, when and under which Slurm job, every
setting, what it was made from, and the run's figures (records read, kept,
and dropped by each rule). The record travels with the database when it is
copied or archived, and a prepared database's record describes the whole
chain back to Google's files. So the numbers for a methods section come
from the data itself: `lexichron inspect <database> --info` prints the
record, and the *Inspect* tab shows it under *How it was made*.

## Further documentation

| Page | For |
|---|---|
| [docs/methods.md](docs/methods.md) | What the stages compute and why: lemma rules, every tuning score, the replicate design and its error arithmetic |
| [docs/reference.md](docs/reference.md) | The full detail of the command line, acquire, prepare, treatments, Davies corpora, the interface and the output files |
| [docs/projects.md](docs/projects.md) | Project environments, launchers, GPUs and JAX, installer options |
| [docs/architecture.md](docs/architecture.md) | How acquire, prepare and the training scheduler work inside, and how counts are checked |
| [docs/upgrading.md](docs/upgrading.md) | Notes for projects begun on older versions |
| [docs/development.md](docs/development.md) | Installing from source to change the code |

## Citation

If you use lexichron in your research, please cite it:

```bibtex
@software{knowles2026lexichron,
  author = {Knowles, Eric D.},
  title = {lexichron: Scalable tools for temporal linguistic analysis},
  year = {2026},
  url = {https://github.com/eric-d-knowles/lexichron},
  version = {0.17.14}
}
```

Or click "Cite this repository" in the GitHub sidebar for other formats.

## Support and maintenance

This is research software, provided as-is. Issues and pull requests are
welcome, but there is no guarantee of a response or of ongoing maintenance.
If you depend on it, consider maintaining your own fork.
