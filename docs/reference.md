# Reference: the stages, the interface and the files in full

The [README](../README.md) gives each stage in brief. This page is the full
account of the command line, the acquire and prepare stages, treatments,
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
lexichron prepare lexichron.yaml                       # prepare the acquired database
lexichron acquire lexichron.yaml --set acquire.workers=20   # override a setting
lexichron prepare lexichron.yaml --dry-run             # show the call, don't run it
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
restart` for prepare, a named search or a named ensemble), the command says
what and how much and asks first. A batch job cannot answer, so it needs
`--yes` and otherwise stops without deleting anything; the UI adds `--yes`
once you have confirmed in its dialog. Inside the container, use
`apptainer exec lexichron.sif lexichron acquire lexichron.yaml`, or a
project's `.venv/host-python -m lexichron.cli acquire lexichron.yaml`.

### Lemma tables from Wiktionary

`lexichron lemmas LANGUAGE DIRECTORY` makes a table that gives a word's
dictionary form under a part of speech (`frauen NOUN frau`), from the
extract of Wiktionary's entries for that language that kaikki.org
publishes. It is a utility, not a stage: it takes no settings file.

The Prepare stage uses a table when its `lemma_table` setting gives the
table's path (**Lemma table** in the form, under Transform); left blank,
lemmas come from spaCy as before. With a table:

- a token's lemma is the row for its lowercased word and its own tag
  (`Frauen_NOUN` becomes `frau`), and a token with no row, or with no tag,
  stays as written: nothing is guessed, and `lemmatize_by_tag` has no say;
- only nouns, verbs, adjectives and adverbs have rows, so pronouns and
  determiners stay as written (spaCy folds some: French *mes* to *mon*);
- `lowercase` must be on and the n-grams tagged, and every capital is
  lowercased, accented ones too, in any language (*Ärzte* is looked up as
  *ärzte*);
- the run records the table by its file name and the first twelve characters
  of its SHA-256, and longer n-grams are refused a vocabulary made with
  another table, or with spaCy. Prepare the 1-grams with the table first.

In the UI, **Lemma tables** (beside New corpus) opens the same thing as a
form. **Use for this corpus** puts a table's path in the open settings'
Prepare stage (the table the Name field gives, or the language's own), so
it need not be typed; save the settings to keep it. It starts from the corpus that is open: its language, a
`lemma_tables` folder in the corpus directory, and the corpus's raw 1-grams
for the word counts if they have been acquired. It lists the tables the
directory already holds, and makes the table in the UI's own process (a
few minutes with word counts, about 5 GB of memory for German), showing
each step with a bar and how far it is: megabytes downloaded and read,
records counted (of the number Acquire recorded), words given their
lemma. **Cancel** (or Escape, or quitting the UI) stops it within a
moment: no table is written, an unfinished download is removed, and a
finished one is kept for the next run.

```bash
lexichron lemmas de tables/                      # German, with the defaults
lexichron lemmas es tables/ --name es-verbs --participles verb
lexichron lemmas de tables/ --frequencies .../ger/1gram_files/1grams.db --additions german_extra.txt
```

The languages are `de`, `en`, `es`, `fr` and `it`. The extract is downloaded
once into `DIRECTORY/sources/` (60 to 530 MB) with a record of its address,
the date its publisher last changed it and its SHA-256, and later runs use
that copy; `--refresh` downloads it again, and `--source FILE` uses a copy
you already have. The table is `DIRECTORY/<name>.tsv` (the name is the
language code unless `--name` gives one): a word, its tag and its lemma on
each line, separated by tabs, all lowercase. `<name>.json` beside it records
the extract, the choices, the additions and counts of what was done.

| Option | Values (default first) | What it decides |
|---|---|---|
| `--comparatives` | `fold`, `keep` | Whether *better* goes under *good* or is its own lemma |
| `--gendered-nouns` | `apart`, `merge` | Whether a feminine noun is its own lemma (*muchacha*) or goes under the masculine where the dictionary files it there |
| `--participles` | `adjective`, `verb` | What a participle tagged as an adjective becomes: itself (*motivées* → *motivé*) or its verb (*motiver*) |
| `--frequencies DATABASE` | none | A raw 1-gram database acquired with tags. A word with several possible headwords (*fue*: *ir*, *ser*) takes the one most used in it as that part of speech |
| `--additions FILE` | none | Lines of `word TAG lemma`, added last; they replace what the dictionary says |

Give `--frequencies` whenever you have the corpus: without it the shortest
of several headwords is taken, which is often wrong (*fue* becomes *ir*),
and the command says how many words were settled that way. Reading a large 1-gram database takes a few minutes. The tags are
`NOUN`, `VERB`, `ADJ` and `ADV`; proper names have no rows, and a word the
dictionary does not have is not in the table. The rules that are not
options are in [methods.md](methods.md#lemma-tables-from-wiktionary). From
Python: `lexichron.lemma_table.make_lemma_table`.

Wiktionary's text is licensed CC BY-SA, and a table made from it is a
derived work: say so if you share one.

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

### The prepare stage

`lexichron prepare` turns the acquired database into the one the later
stages read. It does two different things to a token, and the form is laid
out that way.

**Transform** is what happens to every token, in this order. Listed word
sequences are joined into one token (`combine`; longer n-grams only). The
token is lowercased and lemmatized (*women* → *woman*, with spaCy's tables
for the corpus's language, and for English, French and Spanish with the token's tag
where there is one; French œ is first written oe: see [methods.md](methods.md#lemmas-and-part-of-speech)). Years can
be binned (`bin_size`).

**Exclude** is what is dropped. Stopwords, tokens that are not purely
alphabetic (ASCII letters only for English) and tokens shorter than
`min_len` are excluded; for 1-grams, so is every token outside the
`vocabulary_size` most frequent. For longer n-grams the vocabulary is the
one rule: a token is kept if, once transformed, it is in it. An excluded
token of a longer n-gram becomes `<UNK>`, and an n-gram with fewer than
`min_context_tokens` real tokens left is dropped. Raw n-grams that become
the same prepared key have their counts summed.

**Keep as written** (`keep`) is the one list of exemptions from both. An
entry is a token as it should appear in the database: `boys` keeps the
plural apart from *boy* (any capitalization, written `boys`), `Boys` keeps
that capitalized spelling alone, and `boy` leaves *boys* to become *boy*
and guarantees `boy` its place. On a corpus with part-of-speech tags,
`kind_ADJ` gives the adjective a token of its own, written with the tag,
and leaves every other *kind* as `kind`. The exact rule, and why the list is set on
the 1-grams and used by the longer n-grams without being repeated there:
[methods.md](methods.md#tokens-kept-as-written).

The stage runs twice per corpus:

1. **Unigrams** are prepared into `1grams_processed.db`, which is the
   vocabulary: after the frequency rule it holds the `vocabulary_size`
   most frequent tokens (optionally only those present in every year of
   `vocabulary_year_range`, of which only years the corpus has text for
   are required, and optionally spell-checked, which with lowercasing also
   drops proper nouns), plus the tokens of `keep`. A list of them is
   written as `1grams_processed.db/vocabulary.txt`. Unigrams are never
   pivoted, and take no `combine`, `vocabulary` or `no_vocabulary`.
2. **Longer n-grams** are held to that vocabulary and written as
   `<n>grams_pivoted.db`, keyed by year then n-gram, which is what training
   reads. (*Pivot by year* off writes an n-gram-keyed database instead.)
   `vocabulary` names another prepared 1-gram database, or a text file with
   one token per line; `no_vocabulary` prepares them by the rules alone.

The form shows what applies to the corpus in view: the vocabulary size for
1-grams; *Combine sequences* and the vocabulary settings for longer
n-grams. *Keep as written* is shown for 1-grams, and for longer n-grams
only when they have a vocabulary of their own, since otherwise the list is
the vocabulary's.

**Combine sequences** (`combine`): `working class` becomes `working-class`,
and `a . i . => A.I.` names the token itself. A lowercase sequence matches
any capitalization (with lowercasing on); one with a capital matches that
spelling alone. The longest entry at a position wins. The token is never
lemmatized or excluded: to fold a plural, say so in the entry (`human
beings => human-being`). Details: [methods.md](methods.md#combined-sequences).

#### Long lists

(Measure's lists, the words to measure, the two poles and the target, are
edited and imported the same way; what differs is said at the end.)

The two lists are kept in the settings file, which is the record of how a
treatment was made. A list that exists as a text file (one entry per line,
written as it would be in the settings file; blank lines and lines that
start with `#` skipped) gets there in one of two ways:

- **In the UI, import it.** The list's editor (*Edit…*) has a box for a
  file's path with **Import** and **Export** beside it. Import adds the
  file's entries to the list, less those on it already; from then on they
  are ordinary rows, saved in `lexichron.yaml`. A file with a line that is
  not an entry is refused whole. Export writes the list in the same form,
  to edit elsewhere or import into another treatment. With a long list the
  editor shows the first 40 rows and a search box finds the rest.
- **From the command line or a script, name it**: `keep_file` and
  `combine_file` (under *Advanced* on the form). The file is read each time
  the stage runs and its entries are added to the list in the settings.
  The run's record keeps the entries themselves. A file named this way is
  not part of the settings file: change it after a run and the next Prepare
  run has to start over, as it would if the list had changed, and two
  treatments that name the same file change together.

Measure's word lists work the same way. *Words to measure*, *Positive
pole*, *Negative pole* and *Target words* each have the editor, with Import
and Export of a file of one word per line; a group (`surgeon|physician`)
is one line, and only the words measured may be groups. From the command
line, `words_file` and `poles_file` (under *Advanced*) are read at run
time; a poles file holds both poles, on two lines or as one
`positive,negative` pair per line. The measure's own record
(`measure.json`) holds the words used, wherever they came from.

- **Resuming.** The work is split into key ranges balanced by data volume;
  each range's output and its marker go in together, so an interrupted run
  resumes from the ranges it finished (`mode: resume`). A resume must be
  given what the first run was given (the vocabulary's tokens, the two
  lists, the transforms, the rules, the vocabulary size) and is refused,
  naming the difference, if anything changed; a rebuilt vocabulary needs
  `mode: restart`, for the 1-grams and then for the longer n-grams. A source whose acquisition never finished compacting is refused.
- **Checked counts** (`verify_counts`, on by default). The run checks that
  it read exactly what the source holds, that the destination holds exactly
  what it wrote, and that what it read equals what it kept plus what it
  dropped. For 1-grams the frequency rule comes after those checks, and the
  vocabulary must then hold exactly what was written less what the rule
  removed. A difference fails the run. The
  outcome goes into the provenance and the Progress tab.
- **Memory.** About 0.5 to 0.9 GB per worker on 5-grams (the Submit tab
  allows 0.9 GB plus 4 GB; 0.4 GB per worker for unigrams). Slurm's
  `MaxRSS` reads higher, because it counts shared pages once per worker.

When spellings merge under one lemma their volume counts are added, so a
prepared record's volume count is an upper bound on the books it appears in.
Occurrence counts are exact.

On the Progress tab, a prepare run keeps four counts apart: *scanned* (source
records read), *kept* (source records that passed), *year records* (pivoted
runs: one per n-gram and year), and *in database* (after compaction, fewer,
since records with the same key merge). Kept and in database depend only on
the corpus and the rules.

### Several versions of one corpus

Two projects can need the same corpus prepared two ways: another keep list,
other sequences combined, other rules, a different vocabulary size. Acquisition does not depend on
any of that, so the raw database is made once and shared. What differs
starts at Prepare, and each version of it is a *treatment*: a name, set as
`corpus.treatment`, under which Prepare, Tune, Train and Measure keep
everything they write.

```
eng-us/1gram_files/
    1grams.db                          acquired once, shared
    lexichron.yaml                     the corpus's own settings: Acquire's
    treatments/occfem/
        1grams_processed.db            this treatment's vocabulary
        lexichron.yaml                 its settings
eng-us/5gram_files/
    5grams.db                          acquired once, shared
    lexichron.yaml                     Acquire's settings for the 5-grams
    treatments/occfem/
        5grams_pivoted.db              held to the vocabulary above
        tuning/  models/               its searches and ensembles
        lexichron.yaml
```

- **One settings file per treatment**, in the treatment's directory: the
  record of how that version was prepared, tuned, trained and measured.
- **Acquire belongs to the corpus, not to a treatment.** Its settings are in
  the corpus's own `lexichron.yaml`, beside the raw database, because two
  treatments cannot differ in how that database was acquired. A treatment's
  file has no `acquire` section, and `lexichron acquire` refuses a file
  with `corpus.treatment`. To reproduce a treatment from nothing, a
  colleague needs both files: the corpus's and the treatment's.
- **A treatment's n-grams are held to its own vocabulary**: the
  prepared 1-grams (for a Davies corpus, the prepared tokens) of
  the same name. Prepare those first. If that vocabulary is not there the
  run stops and says so; it never falls back to the corpus's untreated
  vocabulary or another treatment's. To use one of those on purpose, give
  its prepared 1-gram database in `vocabulary`.
- **Starting one.** In the UI, choose the corpus and pick **New
  treatment…** in the treatment dropdown of the corpus bar (it is there
  once the corpus has been acquired). It asks for a name, writes the
  treatment's settings file and opens Prepare. Chosen while a treatment is
  in view, the new one starts as a copy of that treatment's settings;
  otherwise from the corpus's own. From the command line, copy a settings
  file, add `treatment: <name>` under `corpus`, remove its `acquire`
  section, and run.
- **In the UI every stage after Acquire works on a treatment.** The
  treatment dropdown lists the *raw corpus* first, which is where Acquire's
  settings are, then each treatment with how far it has got. With the raw
  corpus in view, pressing Prepare (or Tune, Train, Measure) asks which
  treatment to work on, or for the name of a new one. Pressing Acquire
  while a treatment is in view shows the raw corpus's settings; choosing
  another stage goes back to the treatment. Changing the n-gram size keeps
  the treatment where the other size has it too, so a treatment's 1-grams
  and 5-grams are one choice apart; where it does not, the name is offered
  when you press Prepare there.
- **Names** are letters, digits, `-` and `_`.
- **Without a name** nothing changes: the files are in the corpus directory
  itself, as in the layout under [Output files](#output-files). A corpus
  can have that untreated version and named ones side by side. The command
  line still makes and runs untreated corpora; the UI shows one as
  *(unnamed)* in the treatment dropdown and works on it as before, but
  does not start new ones.
- **What a treatment cannot vary** is anything fixed at Acquire: which
  token type was ingested, a Davies
  corpus's genres. Those need a database of their own.
- **Deleting.** `mode: restart` under a treatment deletes that treatment's
  output only. `acquire.overwrite_db` deletes the database every treatment
  was prepared from, and the prompt lists them.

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
corpus's single tokens, the counterpart of Google's 1-grams: preparing it
makes the vocabulary, with the same settings (size, year range, spell
check) as for unigrams. `unit: sentences` makes a database of running
text, which is held to that vocabulary, pivoted by year, and is
what `tune` and `train` read. Each has its own directory and settings file:

```
{db_path_stub}/coha/
    token_files/       tokens.db, tokens_processed.db (with vocabulary.txt), lexichron.yaml
    sentence_files/    sentences.db, sentences_pivoted.db, tuning/, models/, lexichron.yaml
```

The order is the n-gram order: acquire and prepare the tokens, then acquire
and prepare the sentences, then tune, train and measure on the sentences. The
sentences can also be prepared before the tokens are, with `no_vocabulary:
true` (the rules alone) or a `vocabulary` file of your own.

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
  how far it has got (prepared, searches, ensembles). The box's bottom
  border speaks only when something is in the way: nothing acquired yet,
  or no vocabulary to hold the n-grams to. *New corpus* sets
  up one that does not exist yet and takes you to Acquire. See [Several
  versions of one corpus](#several-versions-of-one-corpus) for the
  treatment dropdown.
- **Stage**: Acquire, Prepare, Tune, Train or Measure. A stage whose input is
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
  submits it. *Jobs* above 1 makes a job array: tune shares out its models, down to one model
  a task; train shares out its corpus resamples (years times corpus
  replicates), down to one a task; measure gives each task every N-th
  year. It needs a named search or ensemble. The tab estimates the
  job's memory and asks before submitting one that looks too small, and it
  asks before anything that would delete earlier output. A script is never
  written without an account.
- **Progress**: recent runs, newest first, whether run here or by Slurm,
  with a progress bar, what is being worked on, problems and what they will
  lead to, meters, and the log's tail. An acquisition's bar measures
  progress by file size, not file count, and its meters keep records *read*,
  *kept* and *held* by the database apart; a prepare run shows what each rule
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
    1grams_processed.db         the vocabulary: prepared unigrams, keyed by token (prepare)
    1grams_processed.db/vocabulary.txt   a list of its tokens with their counts
    {N}grams_pivoted.db         prepared 2-5-grams keyed year-first, one record
                                per n-gram and year: what training reads (prepare)
    {N}grams_processed.db       2-5-grams keyed by n-gram, only when
                                "Pivot by year" is turned off
    logs/                       one log per prepare run
    tuning/<name>/              a hyperparameter search (tune): models, scores, tables
    models/<name>/              an ensemble of final models (train): train.json,
                                y<year>/c<corpus>_s<seed>.npz, y<year>/c<corpus>.json,
                                y<year>/year.json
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
explicit; what it was made from (for a prepare run, the source database with
a fingerprint of *its* record, the vocabulary with its length and
checksum, the two lists); the run's figures (lines read, bytes
parsed, records scanned, kept, year records, inserted, dropped per rule);
and the compacted database's record count and size. The record travels
with the database when it is copied or archived, so the numbers for a
methods section come from the artifact itself: `lexichron inspect
<database> --info` prints it, and the Inspect tab shows it under *How it
was made*. A pivoted database's record thus describes the whole chain back
to Google's files. (Runs made by notebooks calling the stage functions
directly get a record only when they pass `progress_path`; the command
line and the UI always do.)
