# Reference: the stages, the interface and the files in full

The [README](../README.md) gives each stage in brief. This page is the full
account of the command line, the acquire and filter stages, treatments,
Davies corpora, the terminal interface, the output layout and the
provenance record. For tune, train and measure see [methods.md](methods.md).

## Command line

A settings file holds the stage settings, named exactly as in each stage's
Python function; `examples/lexichron.yaml` in the repository is a commented template. One file
describes one corpus: a `corpus` section (release, name such as `eng-us`,
n-gram size, database directory; for a Davies corpus see
[Davies corpora](#davies-corpora); optionally a `treatment`, see
[Several versions of one corpus](#several-versions-of-one-corpus)) and a
section per stage.

```bash
lexichron acquire lexichron.yaml                       # download and ingest
lexichron filter lexichron.yaml                        # filter the ingested database
lexichron acquire lexichron.yaml --set acquire.workers=20   # override a setting
lexichron filter lexichron.yaml --dry-run              # show the call, don't run it
lexichron tune lexichron.yaml                          # hyperparameter search
lexichron train lexichron.yaml                         # the final models, as replicate ensembles
lexichron measure lexichron.yaml                       # your words' series, with error bars, from an ensemble
lexichron inspect 5grams_pivoted.db --prefix "[2011] nuclear"   # look at a database
lexichron inspect models/eng-us-final                  # an ensemble's years and noise profile
lexichron inspect models/eng-us-final/measures/gender  # a measure's years x words
```

`lexichron inspect` opens a database read-only (safe on any node) and prints
decoded records: the first ones, those from `--key` on, or those with a
`--prefix`. `--series` adds each n-gram's year counts, and `--info` prints the
database's provenance record. The key layout is detected (`--layout`
overrides it): `[2011] nuclear` in a pivoted database, the n-gram itself in
an n-gram-keyed one, `[fic][2000] text` in a Davies corpus. A vocabulary file
is shown by rank.

Misspelled or missing settings are reported before anything runs. When the
settings would delete earlier output (`acquire.overwrite_db`, or `mode:
restart` for filter, a named search or a named ensemble), the command says
what and how much and asks first. A batch job cannot answer, so it needs
`--yes` and otherwise stops without deleting anything; the UI adds `--yes`
once you have confirmed in its dialog. Inside the container, use
`apptainer exec lexichron.sif lexichron acquire lexichron.yaml`, or a
project's `.venv/host-python -m lexichron.cli acquire lexichron.yaml`.

### The acquire stage

`lexichron acquire` downloads one Google Books release and writes
`<n>grams.db`, keyed by n-gram, with each key's per-year counts. Worker
processes download and parse the files in parallel (`file_range` limits
which; `random_seed` shuffles the order so a partial run samples the alphabet
evenly). The database is then compacted, its counts checked, and, if
`archive_path_stub` is set, archived as a `.tar.zst`.

- **Resuming.** Each file's records go into the database together with its
  "processed" marker, so an interrupted run loses only the files in flight,
  and the next run (`overwrite_db: false`) does the rest. A file that fails
  three attempts does not stop the others; the run reports it and exits with
  an error, and a rerun fetches only the missing files.
- **Combined multigrams** (`combined_multigrams`) turn word sequences into
  one token as the files are read: `working class` becomes `working-class`,
  and `a . i . => A.I.` names the token itself. A long list can come from
  a text file, one sequence per line in that same form, with blank lines
  and lines that start with `#` skipped: see [Long lists](#long-lists).
- **Summed counts.** With `combined_multigrams`, several raw n-grams can
  become one key (`working_NOUN class_NOUN` and `working_NOUN class_VERB`
  both become `working-class_NOUN`), and their counts are added.
- **Checked counts** (`verify_counts`, on by default). Each file's marker
  records the totals its worker kept, and after compaction the database must
  hold exactly their sum, so a file taken in twice or a record lost fails
  the run. Years must arrive in order. A line whose counts cannot be read in
  full is logged and counted, and fails the run unless
  `allow_unparsed_lines: true`. The outcome goes into the database's
  provenance and the UI.
- **Memory.** The log reports the job's memory use after the files and
  around the count check, so a job killed for memory can be explained.

How this works inside: [architecture.md](architecture.md).

### The filter stage

`lexichron filter` turns the acquired database into a normalized one. Each
token is lowercased and lemmatized (*women* → *woman*, with spaCy's tables
for the corpus's language, and for English with the token's tag where there
is one: see [methods.md](methods.md#lemmas-and-part-of-speech)). It is then either checked
against a vocabulary or put through the rule filters: stopwords, tokens that
are not purely alphabetic (ASCII letters only for English), and tokens
shorter than `min_len` become `<UNK>`. N-grams with fewer than
`min_context_tokens` real tokens are dropped, and years can be binned
(`bin_size`). Raw n-grams that become the same processed key have their
counts summed.

The stage runs twice per corpus:

1. **Unigrams**, with no vocabulary, write `1grams_processed.db` and
   `1grams_processed.db/whitelist.txt`: the `output_vocabulary_top_n` most
   frequent lemmas, optionally only those present in every year of
   `output_vocabulary_year_range` (only years the corpus has text for are
   required), and optionally spell-checked (which, with lowercasing, also
   drops proper nouns).
2. **Longer n-grams** are filtered against that vocabulary (a token is kept
   if its lemma is in it) and written as `<n>grams_pivoted.db`, keyed by
   year then n-gram, which is what training reads. (*Pivot by year* off
   writes an n-gram-keyed database instead.)

The stage does two different things to a token, and the form is laid out
that way. **Transform** is what happens to every token: lowercasing,
lemmatizing, and the binning of years. **Exclude** is what is dropped: the
stopword, letters-only and length rules, the vocabulary a longer n-gram's
tokens must be in, and last the rule that drops an n-gram with too few real
tokens left. **Build vocabulary** is the list written from a 1-gram run.
The form shows what applies to the corpus in view: 1-grams are not filtered
against a vocabulary and longer n-grams do not build one, so those settings
are hidden unless the settings file uses them.

**Always keep** (`always_include`, and `always_include_case` for spellings
whose capitalization must match) heads the Exclude rules because it exempts
tokens from them: it names tokens kept whatever those rules say, and they
are transformed like any other. An entry is matched against the token as it appears in the data,
case-folded unless it is on the case list: `he` keeps *He* and *HE*; `AI` on
the case list keeps *AI* but not *ai*. A kept token is still lowercased and
lemmatized. A plural that the lemmatizer folds into a listed singular needs
no line of its own (*nurses* becomes *nurse* before anything is checked);
a spelling that one of the rules would itself drop does (`he` does not
exempt *him*). A unigram run adds the kept words to the vocabulary whatever their
frequency, so listing a word there keeps it in the longer n-grams too. Tokens
made at acquisition (`combined_multigrams`) are kept without being listed and
are never lemmatized: to fold a plural, say so where the token is made
(`human beings => human-being`).

#### Long lists

The keep list and the combined multigrams are kept in the settings file,
which is the record of how a corpus or a treatment was made. A list that
exists as a text file (one entry per line, written as it would be in the
settings file; blank lines and lines that start with `#` skipped) gets
there in one of two ways:

- **In the UI, import it.** The list's editor (*Edit…*) has a box for a
  file's path with **Import** and **Export** beside it. Import adds the
  file's entries to the list, less those on it already; from then on they
  are ordinary rows, saved in `lexichron.yaml`, and any of them can be set
  to Match case. A file with a line that is not an entry is refused whole.
  Export writes the list in the same form, to edit elsewhere or import into
  another treatment (a file has no place for Match case, so those entries
  are written plain). With a long list the editor shows the first 40 rows
  and a search box finds the rest.
- **From the command line or a script, name it**: `always_include_file` for
  Filter, `combined_multigrams_file` for Acquire (under *Advanced* on the
  form). The file is read each time the stage runs and its entries are
  added to the list in the settings, matched whatever their capitalization.
  The run's record keeps the entries themselves. A file named this way is
  not part of the settings file: change it after a run and the next Filter
  run has to start over, as it would if the list had changed, and two
  treatments that name the same file change together.

The lemma rules: [methods.md](methods.md#lemmas-and-part-of-speech).

- **Resuming.** The work is split into key ranges balanced by data volume;
  each range's output and its marker go in together, so an interrupted run
  resumes from the ranges it finished (`mode: resume`). A resume must be
  given what the first run was given (the vocabulary's content, how lemmas
  are made, the keep lists, the rules) and is refused, naming the
  difference, if anything changed; a rebuilt vocabulary needs `mode:
  restart`. A source whose acquisition never finished compacting is refused.
- **Checked counts** (`verify_counts`, on by default). The run checks that
  it read exactly what the source holds, that the destination holds exactly
  what it wrote, and that what it read equals what it kept plus what it
  dropped. A difference fails the run and no vocabulary is written. The
  outcome goes into the provenance and the Progress tab.
- **Memory.** About 0.5 to 0.9 GB per worker on 5-grams (the Submit tab
  allows 0.9 GB plus 4 GB; 0.4 GB per worker for unigrams). Slurm's
  `MaxRSS` reads higher, because it counts shared pages once per worker.

When spellings merge under one lemma their volume counts are added, so a
filtered record's volume count is an upper bound on the books it appears in.
Occurrence counts are exact.

On the Progress tab, a filter run keeps four counts apart: *scanned* (source
records read), *kept* (source records that passed), *year records* (pivoted
runs: one per n-gram and year), and *in database* (after compaction, fewer,
since records with the same key merge). Kept and in database depend only on
the corpus and the rules.

### Several versions of one corpus

Two projects can need the same corpus filtered two ways: another keep list,
other rules, a different vocabulary size. Acquisition does not depend on
any of that, so the raw database is made once and shared. What differs
starts at Filter, and each version of it is a *treatment*: a name, set as
`corpus.treatment`, under which Filter, Tune, Train and Measure keep
everything they write.

```
eng-us/1gram_files/
    1grams.db                          acquired once, shared
    lexichron.yaml                     the corpus's own settings: Acquire's
    treatments/occfem/
        1grams_processed.db            this treatment's unigrams and vocabulary
        lexichron.yaml                 its settings
eng-us/5gram_files/
    5grams.db                          acquired once, shared
    lexichron.yaml                     Acquire's settings for the 5-grams
    treatments/occfem/
        5grams_pivoted.db              filtered against the vocabulary above
        tuning/  models/               its searches and ensembles
        lexichron.yaml
```

- **One settings file per treatment**, in the treatment's directory: the
  record of how that version was filtered, tuned, trained and measured.
- **Acquire belongs to the corpus, not to a treatment.** Its settings are in
  the corpus's own `lexichron.yaml`, beside the raw database, because two
  treatments cannot differ in how that database was acquired. A treatment's
  file has no `acquire` section, and `lexichron acquire` refuses a file
  with `corpus.treatment`. To reproduce a treatment from nothing, a
  colleague needs both files: the corpus's and the treatment's.
- **A treatment's n-grams are filtered against its own vocabulary**: the
  one the 1-gram filter (for a Davies corpus, the token filter) wrote under
  the same name. Filter those first. If that vocabulary is not there the
  run stops and says so; it never falls back to the corpus's untreated
  vocabulary or another treatment's. To use one of those on purpose, give
  its `whitelist.txt` in `vocabulary`.
- **Starting one.** In the UI, choose the corpus and pick **New
  treatment…** in the treatment dropdown of the corpus bar (it is there
  once the corpus has been acquired). It asks for a name, writes the
  treatment's settings file and opens Filter. Chosen while a treatment is
  in view, the new one starts as a copy of that treatment's settings;
  otherwise from the corpus's own. From the command line, copy a settings
  file, add `treatment: <name>` under `corpus`, remove its `acquire`
  section, and run.
- **In the UI every stage after Acquire works on a treatment.** The
  treatment dropdown lists the *raw corpus* first, which is where Acquire's
  settings are, then each treatment with how far it has got. With the raw
  corpus in view, pressing Filter (or Tune, Train, Measure) asks which
  treatment to work on, or for the name of a new one. Pressing Acquire
  while a treatment is in view shows the raw corpus's settings; choosing
  another stage goes back to the treatment. Changing the n-gram size keeps
  the treatment where the other size has it too, so a treatment's 1-grams
  and 5-grams are one choice apart; where it does not, the name is offered
  when you press Filter there.
- **Names** are letters, digits, `-` and `_`.
- **Without a name** nothing changes: the files are in the corpus directory
  itself, as in the layout under [Output files](#output-files). A corpus
  can have that untreated version and named ones side by side. The command
  line still makes and runs untreated corpora; the UI shows one as
  *(unnamed)* in the treatment dropdown and works on it as before, but
  does not start new ones.
- **What a treatment cannot vary** is anything fixed at Acquire: which
  token type was ingested, the multigrams that were combined, a Davies
  corpus's genres. Those need a database of their own.
- **Deleting.** `mode: restart` under a treatment deletes that treatment's
  output only. `acquire.overwrite_db` deletes the database every treatment
  was filtered from, and the prompt lists them.

Each treatment of the longer n-grams has its own pivoted database, which
for the English 5-grams is hundreds of gigabytes; unigram treatments are
small.

## Davies corpora

Mark Davies' corpora (english-corpora.org) are licensed, so lexichron never
downloads them: you point it at the files you hold. COHA, the Corpus of
Historical American English, is supported, in the layout of its 2015 files
(twenty archives per edition, one per decade, 1810s to 2000s). The other
corpora differ in how their files hold documents, years and genres and are
not read yet.

A Davies corpus is described by `source: davies` and a `name`. It has no
release and no n-gram size; a settings file that gives them is refused.

```yaml
corpus:
  source: davies
  name: coha
  unit: tokens                 # tokens first, then sentences (the default)
  db_path_stub: /scratch/$USER/NLP_corpora/Davies

acquire:
  source_dir: /scratch/$USER/NLP_corpora/english-corpora/COHA   # holds wlp/ and text/; only read
  ngram_type: tagged           # tagged reads wlp/, untagged reads text/
  # genres: [fic, mag]         # default: all four (fic, mag, news, nf)
```

**Two databases, as with n-grams.** `unit: tokens` makes a database of the
corpus's single tokens, the counterpart of Google's 1-grams: filtering it
builds the vocabulary, with the same settings (top N, year range, spell
check) as the unigram filter. `unit: sentences` makes a database of running
text, which is filtered against that vocabulary, pivoted by year, and is
what `tune` and `train` read. Each has its own directory and settings file:

```
{db_path_stub}/coha/
    token_files/       tokens.db, tokens_processed.db (with whitelist.txt), lexichron.yaml
    sentence_files/    sentences.db, sentences_pivoted.db, tuning/, models/, lexichron.yaml
```

The order is the n-gram order: acquire and filter the tokens, then acquire
and filter the sentences, then tune, train and measure on the sentences. The
sentences can also be filtered before the tokens are, with `no_vocabulary:
true` (the rule filters alone) or a `vocabulary` file of your own.

**Genres** are chosen when the corpus is acquired, not later: the database
has no place for them. Another selection is another `db_path_stub`.

How a document is cut into records, the tags, and binned years: [methods.md](methods.md#davies-corpora-records-tags-and-time).

## Terminal user interface

`lexichron-ui` is a terminal interface for people who would rather not edit
YAML or write Slurm scripts. It works over plain SSH and needs no setup: fill
in where the corpus should go and what to download, and submit. It starts a
small helper on the host beside it so jobs can be submitted and watched from
inside the container. `lexichron-ui /path/to/lexichron.yaml` opens a settings
file; a project made with `new-project` has its own `.venv/lexichron-ui`.
Started straight from the image (`apptainer run --app ui
lexichron-<version>.sif`), everything works except Submit and the job table.

Two bars sit above the tabs:

- **Corpus**: the corpus everything acts on. Type the directory that holds
  your corpora on the first row; while the field is empty it offers the
  usual place under your scratch directory, and Tab accepts it. The second row has a dropdown for each
  part of a corpus's identity: the corpus, its release, the n-gram size
  (for a Davies corpus, tokens or sentences), and the treatment. Each
  lists what exists given the choices to its left, and a part with only
  one value is shown as plain text. Changing one keeps the others where it
  can and opens that corpus's settings file. Each treatment's entry says
  how far it has got (filtered, searches, ensembles). The box's bottom
  border speaks only when something is in the way: nothing acquired yet,
  or no vocabulary to filter against. *New corpus* sets
  up one that does not exist yet and takes you to Acquire. See [Several
  versions of one corpus](#several-versions-of-one-corpus) for the
  treatment dropdown.
- **Stage**: Acquire, Filter, Tune, Train or Measure. A stage whose input is
  missing is greyed out, with the reason as its tooltip.

The tabs:

- **Settings**: the stage's form, with rarely used settings under
  *Advanced*; hover a `?` or press F1 for help. Problems are reported as you
  type. *Save* writes `lexichron.yaml` beside the database it describes (and
  asks before replacing a file that was not the one opened); *Resolved call*
  shows the exact Python call. Plain `lexichron-ui` reopens the file you
  saved last.
- **Run**: runs the stage here, for small tests or inside an interactive
  allocation.
- **Submit**: account, partition, CPUs, memory, time and, for tune, train
  and measure, the number of jobs. Defaults come from lexichron (per stage,
  and smaller for a Davies corpus), then your account and partition in
  `~/.lexichron/slurm.yaml`, then the corpus file's `slurm:` section; a line
  says where each value came from, and a note says how to size the job.
  *Write batch script* writes `lexichron.<stage>.sbatch`; *Submit* also
  submits it. *Jobs* above 1 makes a job array whose tasks each take every
  N-th year; it needs a named search or ensemble. The tab estimates the
  job's memory and asks before submitting one that looks too small, and it
  asks before anything that would delete earlier output. A script is never
  written without an account.
- **Progress**: recent runs, newest first, whether run here or by Slurm,
  with a progress bar, what is being worked on, problems and what they will
  lead to, meters, and the log's tail. An acquisition's bar measures
  progress by file size, not file count, and its meters keep records *read*,
  *kept* and *held* by the database apart; a filter run shows what each rule
  removed and the count check as it goes. Your Slurm jobs are listed below
  with a *Cancel* button. The UI reads each run's
  `.lexichron/runs/<time>_<stage>/progress.json`, so it can be closed and
  reopened while a job runs.
- **Inspect**: look inside a database or vocabulary file, as `lexichron
  inspect` does (read-only, fine on a login node), and see how it was made.
  With Tune, Train or Measure selected, it shows a search's scores, an
  ensemble's years and noise profile, or a measure's years × words.

## Output files

The n-gram stages lay their outputs out under the `db_path_stub` you give
them. It may name environment variables and start with `~`
(`/scratch/$USER/NLP_corpora/Google_Books`): they are expanded where the
stage runs, the settings file keeps them as written, and one file then
serves everyone on a cluster. A variable that is not set is an error, not a
directory named `$USER`.

```
{db_path_stub}/{release}/{name}/{N}gram_files/
    {N}grams.db                 raw n-grams as downloaded (acquire)
    {N}grams.db/lexichron.json  how the database was made (every database
                                a stage writes carries one; see below)
    1grams_processed.db         filtered unigrams, keyed by lemma (filter)
    1grams_processed.db/whitelist.txt   the vocabulary built from them
    {N}grams_pivoted.db         filtered 2-5-grams keyed year-first, one record
                                per n-gram and year: what training reads (filter)
    {N}grams_processed.db       2-5-grams keyed by n-gram, only when
                                "Pivot by year" is turned off
    logs/                       one log per filter run
    tuning/<name>/              a hyperparameter search (tune): models, scores, tables
    models/<name>/              an ensemble of final models (train): train.json,
                                y<year>/c<corpus>_s<seed>.npz, y<year>/year.json
    lexichron.yaml              the settings the UI saved
    .lexichron/runs/            progress records of every run
```

A Davies corpus is laid out as `{db_path_stub}/{name}/token_files/` and
`sentence_files/`, with `tokens*` and `sentences*` where an n-gram corpus
has `{N}grams*` (see [Davies corpora](#davies-corpora)).

With `corpus.treatment` set, everything in that listing except the raw
database (`{N}grams.db`) is under `treatments/<treatment>/` in the same
directory, the settings file and `.lexichron/` included (see
[Several versions of one corpus](#several-versions-of-one-corpus)).

Nothing temporary is left behind: workers spool their files under the
job's scratch directory, and each is moved into the database (or deleted)
as it is ingested.

## Provenance

Every database a stage finishes carries a `lexichron.json` in its directory:
which stage made it, with which lexichron and rocks-shim versions, when,
where and under which Slurm job; the resolved settings, every option
explicit; what it was made from (for a filter run, the source database with
a fingerprint of *its* record, the vocabulary file with its length and
checksum, the always-kept tokens); the run's figures (lines read, bytes
parsed, records scanned, kept, year records, inserted, dropped per rule);
and the compacted database's record count and size. The record travels
with the database when it is copied or archived, so the numbers for a
methods section come from the artifact itself: `lexichron inspect
<database> --info` prints it, and the Inspect tab shows it under *How it
was made*. A pivoted database's record thus describes the whole chain back
to Google's files. (Runs made by notebooks calling the stage functions
directly get a record only when they pass `progress_path`; the command
line and the UI always do.)
