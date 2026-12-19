"""Describe a stage's settings as form fields, derived from its Python signature.

The form in ``lexichron ui`` is generated from this, so a new keyword argument
on a stage function appears in the UI without any UI code. Settings keep their
Python argument names in the settings file (so the file documents the call and
``--set`` works), but the form shows plain-language labels and help from
``LABELS`` and ``HELP`` below, falling back to the function's docstring.
"""
from __future__ import annotations

import inspect
import re
import typing
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from lexichron.config import CORPUS_KEY_MAP

__all__ = ["Field", "Section", "stage_sections", "SLURM_FIELDS", "parse_args_doc",
           "LABELS", "HELP", "ADVANCED", "GRID_AXES", "GROUPS_BY_STAGE"]

# A stage's form in parts: (key, title, a line saying what the part does, its settings in
# order). A setting of the stage that no part names goes into the last one. Prepare
# changes tokens and excludes them, and one list exempts tokens from both; shown as one
# run of switches, which rule a list entry escapes was not visible.
GROUPS_BY_STAGE = {
    "prepare": [
        ("transform", "Transform",
         "What is done to every token, in this order, and to the years.",
         ["combine", "lowercase", "lemmatize", "lemmatize_by_tag", "lemma_table", "bin_size"]),
        ("keep", "Keep as written",
         "Tokens that are written to the database as listed: no transform changes them and no rule "
         "excludes them.",
         ["keep"]),
        ("exclude", "Exclude",
         "What is dropped. For 1-grams the frequency rule comes last and what is left is the vocabulary; "
         "longer n-grams are held to that vocabulary. The last rule is about what is left of an n-gram.",
         ["drop_stopwords", "alpha_only", "ascii_only", "min_len", "vocabulary_size", "vocabulary_year_range",
          "vocabulary", "no_vocabulary", "min_context_tokens"]),
        ("run", "Output and run", "", ["pivot", "mode", "workers"]),
    ],
}

# Settings that are not meaningful in a form (set by the CLI / runtime).
HIDDEN = {"progress_path", "write_batch_size", "open_type",   # open_type: write:packed24 is the only sensible value
          "train_fn",                                            # tune, train: a test hook
          "array_task", "array_count",                           # set by the batch script (Submit: Jobs)
          "spool_format"}                                        # acquire: "chunk" is the reference path, for tests

# Settings most users never touch; shown under a collapsed "Advanced" heading.
ADVANCED = {"archive_path_stub", "spool_dir", "chunk_entries", "random_seed", "max_unit_tokens",
            # lists read from a file at run time: for the command line and notebooks. In the UI a
            # file is imported into the list (the editors' Import), and the settings file holds it.
            "combine_file", "keep_file", "words_file", "poles_file",
            "verify_counts", "allow_unparsed_lines",
            # prepare
            "text_language", "vocabulary_spell_check", "progress_path",
            # tune
            "neighbours", "probes_per_decile", "similarity_dataset", "analogy_dataset", "axis_lexicon",
            "axis_poles", "temp_dir",
            "keep_models",
            # train
            "noise_seed", "corpus_writers",
            # measure
            "out_dir"}

# Known choice lists for arguments whose type is a plain str/int. A list with a
# single entry is shown as fixed text rather than a menu.
CHOICES: Dict[str, List[str]] = {
    "release": ["20200217"],
    "ngram_size": ["1", "2", "3", "4", "5"],
    "ngram_type": ["tagged", "untagged", "all"],
    "open_type": ["write:packed24", "write", "read:packed24", "read"],
    "corpus.name": ["eng", "eng-us", "eng-gb", "eng-fiction", "chi-sim", "fre", "ger", "heb", "ita", "rus", "spa",
                    "coha"],
    # the kind of corpus, and for a Davies corpus which of its two databases
    "source": ["ngrams", "davies"],
    "unit": ["sentences", "tokens"],
    "acquire_davies.ngram_type": ["tagged", "untagged"],
    "mode": ["resume", "restart"],
    "text_language": ["en", "fr", "de", "it", "es", "ru", "he", "zh"],
    "unk_mode": ["strip", "reject", "retain"],
    # train: the hyperparameters take one value each (tune's grid rows take several)
    "approach": ["skip-gram", "cbow"],
    "weight_by": ["freq", "doc_freq", "none"],
    "resampling": ["poisson", "none"],
    # measure
    "kind": ["projection", "similarity", "frequency"],
}

# Hyperparameter axes of the tune stage: shown as rows of toggles.
GRID_AXES = ("vector_size", "window", "min_count", "epochs", "approach", "weight_by")

# Preferred order within a section (what to get, then how); anything not listed
# follows in signature order.
ORDER = ["release", "corpus.name", "ngram_size", "treatment", "db_path_stub",
         "ngram_type", "overwrite_db", "file_range",
         # prepare
         "combine", "combine_file", "lowercase", "lemmatize", "lemmatize_by_tag", "lemma_table", "bin_size", "keep", "keep_file",
         "drop_stopwords", "alpha_only", "ascii_only", "min_len", "vocabulary_size", "vocabulary_year_range",
         "vocabulary", "no_vocabulary", "min_context_tokens", "pivot", "mode", "workers"]
# Google Books corpora and Davies corpora, for the New corpus dialog
NGRAM_CORPORA = ["eng", "eng-us", "eng-gb", "eng-fiction", "chi-sim", "fre", "ger", "heb", "ita", "rus", "spa"]
DAVIES_CORPORA = ["coha"]

ORDER_BY_STAGE = {
    "acquire_davies": ["source", "corpus.name", "unit", "treatment", "db_path_stub",
                       "source_dir", "ngram_type", "genres", "file_range", "overwrite_db", "workers"],
    "tune": ["release", "corpus.name", "ngram_size", "treatment", "db_path_stub",
             "years", "sample_years", "year_pairs", "vector_size", "window", "min_count", "epochs", "approach",
             "weight_by", "seeds", "split_half", "unk_mode", "name", "mode", "workers", "workers_per_model"],
    "train": ["release", "corpus.name", "ngram_size", "treatment", "db_path_stub",
              "years", "vector_size", "window", "min_count", "epochs", "approach", "weight_by",
              "corpus_replicates", "seeds_per_corpus", "resampling", "unk_mode", "name", "mode", "workers",
              "workers_per_model"],
    "measure": ["release", "corpus.name", "ngram_size", "treatment", "db_path_stub",
                "ensemble", "name", "kind", "words", "words_file", "positive", "negative", "poles_file", "target",
                "years", "mode", "workers"],
}

# Plain-language labels for the form (settings-file keys stay as they are).
# A stage-qualified key (``train.name``) wins over the plain one, as in HELP,
# for a parameter two stages share under one name but mean differently.
LABELS: Dict[str, str] = {
    "release": "Release",
    "corpus.name": "Corpus",
    "source": "Kind of corpus",
    "unit": "Records",
    "treatment": "Treatment",
    "source_dir": "Corpus files",
    "genres": "Genres",
    "max_unit_tokens": "Longest unit",
    "acquire_davies.ngram_type": "Edition",
    "db_path_stub": "Corpus directory",
    "archive_path_stub": "Archive directory",
    "ngram_size": "N-gram size",
    "ngram_type": "Token type",
    "file_range": "File range",
    "workers": "Workers",
    "overwrite_db": "Start fresh",
    "combine": "Combine sequences",
    "combine_file": "Sequences file",
    "keep": "Keep as written",
    "keep_file": "Keep-as-written file",
    "random_seed": "Shuffle seed",
    "open_type": "Database profile",
    "chunk_entries": "Chunk size",
    "spool_dir": "Spool directory",
    "verify_counts": "Verify counts",
    "allow_unparsed_lines": "Accept unreadable lines",
    # prepare
    "text_language": "Text language",
    "lowercase": "Lowercase",
    "lemmatize": "Lemmatize",
    "lemmatize_by_tag": "Lemmatize by tag",
    "lemma_table": "Lemma table",
    "drop_stopwords": "Drop stopwords",
    "alpha_only": "Letters only",
    "ascii_only": "ASCII letters only",
    "min_len": "Min token length",
    "min_context_tokens": "Min real tokens",
    "bin_size": "Year bin size",
    "vocabulary": "Vocabulary",
    "no_vocabulary": "No vocabulary",
    "pivot": "Pivot by year",
    "vocabulary_size": "Vocabulary size",
    "vocabulary_year_range": "Vocabulary years",
    "vocabulary_spell_check": "Spell-check vocabulary",
    "mode": "Mode",
    # tune
    "years": "Study period",
    "sample_years": "Years to sample",
    "year_pairs": "Year pairs",
    "vector_size": "Vector size",
    "window": "Window",
    "min_count": "Min count",
    "epochs": "Epochs",
    "approach": "Approach",
    "weight_by": "Weighting",
    "seeds": "Seeds per cell",
    "split_half": "Split halves",
    "unk_mode": "<UNK> tokens",
    "name": "Search name",
    "train.name": "Ensemble name",
    "workers_per_model": "Threads per model",
    "neighbours": "Neighbours compared",
    "probes_per_decile": "Probe words per decile",
    "similarity_dataset": "Similarity dataset",
    "analogy_dataset": "Analogy dataset",
    "axis_lexicon": "Valence lexicon",
    "axis_poles": "Axis pole words",
    "temp_dir": "Corpus file directory",
    "keep_models": "Keep models",
    # train
    "corpus_replicates": "Corpus replicates",
    "seeds_per_corpus": "Seeds per corpus",
    "resampling": "Resampling",
    "noise_seed": "Ensemble seed",
    "corpus_writers": "Corpus writers",
    # measure
    "ensemble": "Ensemble",
    "measure.name": "Measure name",
    "kind": "What to measure",
    "words": "Words to measure",
    "words_file": "Words file",
    "positive": "Positive pole",
    "negative": "Negative pole",
    "poles_file": "Poles file",
    "target": "Target words",
    "measure.years": "Years",
    "out_dir": "Output directory",
}

# User-facing help, where the docstring is too terse or too technical.
HELP: Dict[str, str] = {
    "release": "Google Books n-gram release. Only the February 2020 release is supported.",
    "source": "ngrams: Google Books n-grams, downloaded. davies: one of Mark Davies' corpora (COHA), read from the "
              "files you hold under licence.",
    "unit": ("A Davies corpus is read twice. tokens: its single tokens, the counterpart of Google's 1-grams; "
             "preparing them makes the vocabulary. sentences: its running text, held to that vocabulary "
             "and trained on. Do the tokens first."),
    "treatment": ("A name for this version of the prepared corpus, when one corpus is prepared more than one way "
                  "(two projects, two sets of rules). With a name, Prepare, Tune, Train and Measure work under "
                  "<corpus>/treatments/<name>/, which has its own settings file; the raw database is shared and "
                  "acquired once. Prepare the 1-grams (a Davies corpus's tokens) under the same name first: a "
                  "treatment's n-grams are held to its own vocabulary. In the UI: New treatment, on the "
                  "corpus bar."),
    "source_dir": ("The corpus's own directory as distributed: the one that holds its wlp/ and text/ folders "
                   "(for COHA, the folder with text_1810s_*.zip under text/). It is only read."),
    "genres": ("Keep only documents of these genres (COHA: fic, mag, news, nf). Empty = all. The choice is fixed "
               "in the database, so use the same for the tokens and the sentences."),
    "max_unit_tokens": ("Text is cut into units at sentence ends, paragraph marks and the corpus's copyright "
                        "gaps. A stretch with none of these for this many tokens is cut here."),
    "acquire_davies.ngram_type": ("tagged reads the word/lemma/part-of-speech edition (wlp/) and keeps each token's "
                                  "tag, which the Prepare stage uses for lemmas; untagged reads the plain text edition "
                                  "(text/). Use the same for the tokens and the sentences."),
    "acquire_davies.file_range": "First and last of the edition's archives, in name order, to read a part. Blank = all.",
    "acquire_davies.overwrite_db": "Delete this corpus's raw database first. Off = resume: archives already in it are skipped.",
    "corpus.name": "Which Google Books corpus (eng = all English, eng-us, eng-gb, eng-fiction, ...).",
    "db_path_stub": ("Where Google Books corpora are kept, e.g. /scratch/<you>/NLP_corpora/Google_Books. "
                     "Each corpus goes in <dir>/<release>/<corpus>/<n>gram_files/, with its database, "
                     "this settings file and its run logs. Created if missing."),
    "ngram_size": "1 = single words, 2 = word pairs, up to 5. Larger n means far more data.",
    "ngram_type": ("tagged = only tokens with a part-of-speech tag (run_VERB); untagged = only plain "
                   "tokens; all = both."),
    "file_range": ("First and last file to download (0-based, inclusive). Blank = every file. "
                   "'0' to '0' downloads a single file for a quick test."),
    "workers": ("Parallel download/parse workers. Blank = one per CPU, minus one. Slurm jobs use "
                "the job's CPU count automatically."),
    "overwrite_db": "Delete an existing database first. Off = resume it, skipping files already done.",
    "combine": ("Word sequences that become one token (longer n-grams; a Davies corpus's sentences): Edit opens "
                "a window (with Import and Export for a text file of one sequence per line) with a row per "
                "sequence, up to five words, and the token they become, which shows as the words joined by "
                "hyphens until you type something else: working class -> working-class; a . i . -> A.I. With "
                "Lowercase on, a sequence written in lowercase matches the words however the data capitalizes "
                "them; one with a capital matches that spelling alone. Where sequences overlap the longest "
                "wins. The token is written as made: never lemmatized, never excluded. In the settings file: "
                "'working class', or 'a . i . => A.I.'."),
    "combine_file": ("A text file of sequences read each time the stage runs and added to the list above: one "
                     "per line ('working class', or 'a . i . => A.I.'), # for comments. For the command line "
                     "and scripts. Here, Import in the list's editor is the usual way: it copies a file's "
                     "sequences into the list, which the settings file then holds."),
    "keep": ("Tokens kept as written: Edit opens a window with a row per token, a search box for a long list, "
             "and Import and Export for a text file of one token per line. Write each token as it should appear "
             "in the database. boys keeps the plural apart from boy (boys, Boys and BOYS all become boys, with "
             "Lowercase on). Boys keeps that capitalized spelling alone. boy changes nothing about boys, which "
             "still becomes boy, and guarantees boy its place. On a corpus with part-of-speech tags, kind_ADJ "
             "gives the adjective a token of its own, written kind_ADJ, and every other kind is still kind. "
             "A listed token passes every rule under Exclude, "
             "the vocabulary size included. Set the list where the vocabulary is made (the 1-grams, a Davies "
             "corpus's tokens): longer n-grams held to that vocabulary use its list."),
    "keep_file": ("A text file of tokens read each time the stage runs and added to the list above: one per "
                  "line, # for comments. For the command line and scripts; change the file after a run and "
                  "Resume is refused. Here, Import in the list's editor is the usual way: it copies a file's "
                  "tokens into the list, which the settings file then holds."),
    "random_seed": "Seed for shuffling the download order (blank = no shuffle).",
    "open_type": "RocksDB profile. Leave at write:packed24 unless you know why.",
    "chunk_entries": "Entries per spooled chunk. Lower on small allocations, raise on large nodes.",
    "spool_dir": ("Where workers write each file's records before the database takes them (blank = $TMPDIR; "
                  "node-local disk is ideal)."),
    "verify_counts": ("After compaction, read the whole database once and check that its counts equal the "
                      "totals every file recorded as it was read. A file taken in twice, a lost record or a "
                      "wrong sum fails the run. Leave on."),
    "prepare.verify_counts": ("After compaction, read the whole database once and check that its counts equal what "
                             "the work units recorded emitting, that what they read adds up to what the source "
                             "database holds, and that what they kept plus what they dropped is what they read. A "
                             "unit taken in twice, a lost record, a key range skipped by the partition, or a count "
                              "lost inside the stage fails the run. After the frequency rule the vocabulary must "
                              "hold what was emitted less what the rule removed. Leave on."),
    "allow_unparsed_lines": ("A line whose counts cannot be read in full is logged and counted, and its n-gram "
                             "is undercounted. Off = a run that met any such line finishes, then fails and says "
                             "how many. On = accept them (the number is still recorded)."),
    "archive_path_stub": "If set, compress the finished database into this directory (.tar.zst).",
    # prepare
    "text_language": "Language for stopwords and lemmatization (spaCy code). Default: from the corpus.",
    "lowercase": "Lowercase every token.",
    "lemmatize": "Reduce tokens to their lemma (women -> woman).",
    "lemmatize_by_tag": ("Use each token's part-of-speech tag for its lemma (English, French and Spanish, tagged n-grams): building the "
                         "noun stays 'building' while the verb becomes 'build'; leaves the noun is 'leaf'. Only where "
                         "spaCy's tables vouch for the result; otherwise the lookup table decides, as with this off. "
                         "Untagged n-grams have no tags: they get the lookup table whatever this says."),
    "lemma_table": ("Take lemmas from a lemma table in place of spaCy: the path of a table made under Lemma tables "
                    "(or by `lexichron lemmas`). A token's lemma is the table's row for its lowercased word and its "
                    "tag (frauen NOUN frau); a token with no row stays as written. Needs lowercase and tagged "
                    "n-grams; 'Lemmatize by tag' has no say. Blank: spaCy. Longer n-grams must use the table their "
                    "vocabulary was made with."),
    "drop_stopwords": "Exclude stopwords.",
    "alpha_only": "Exclude tokens that are not purely alphabetic (numbers, punctuation).",
    "ascii_only": "With 'Letters only', also exclude letters outside A-Z. Default: on for English only.",
    "min_len": "Exclude tokens shorter than this.",
    "min_context_tokens": "Drop n-grams with fewer than this many tokens left after exclusion. Blank: 1 for unigrams and a Davies corpus's tokens, 2 for longer n-grams and sentences.",
    "bin_size": "Aggregate years into bins: 1 = annual, 5 = five-year bins.",
    "vocabulary_size": ("The frequency rule (1-grams, a Davies corpus's tokens): of the tokens that pass the other "
                        "rules, this many of the most frequent stay, with every token of Keep as written; the rest "
                        "are deleted from the database, which is then the vocabulary. Blank = no limit. Changing it "
                        "means preparing the 1-grams again."),
    "vocabulary_year_range": ("Count toward the vocabulary size only tokens present in every year of this range, "
                              "e.g. 1968 to 2019. Years the corpus has no text for (after COHA's 2009, say) are "
                              "not required."),
    "vocabulary_spell_check": "Count toward the vocabulary size only correctly spelled tokens (enchant dictionary).",
    "vocabulary": ("What longer n-grams are held to when it is not this treatment's own prepared 1-grams: the path "
                   "of another prepared 1-gram database, or of a text file with one token per line. Tokens not in "
                   "it are excluded, and the stopword, letters and length rules are not applied. Blank: this "
                   "corpus and treatment's prepared 1-grams."),
    "no_vocabulary": "Prepare longer n-grams with the rules alone, without a vocabulary. Rarely wanted: the result is far larger.",
    "pivot": "Write the database keyed by year then n-gram (what training reads) instead of by n-gram. Blank: on for longer n-grams and sentences. 1-grams and a Davies corpus's tokens are never pivoted: their database is the vocabulary.",
    "mode": "resume = continue from what the destination already has; restart = delete it first.",
    "prepare.workers": "Parallel workers. Blank = one per CPU, minus one. Slurm jobs use the job's CPU count automatically.",
    "tune.years": "First and last year of the study; the sampled years are spread over it. A corpus prepared with year bins is sampled by bin (each held under its first year: 1965, 1970, ... for 5-year bins).",
    "tune.sample_years": "The years to train on, if you want to choose them (comma-separated). Blank: adjacent pairs spread over the study period. Adjacent years let year-to-year stability be measured. With year bins, give the bins' first years (1965, 1970); two bins in a row count as adjacent.",
    "tune.year_pairs": "Without chosen years: how many adjacent pairs to spread over the period (4 pairs = 8 years).",
    "tune.vector_size": "Dimensions of each word vector. Light several values to search over them.",
    "tune.window": "Context words on each side of the target.",
    "tune.min_count": "Words seen fewer times than this in a year's corpus are left out of that year's model.",
    "tune.epochs": "Passes over the corpus.",
    "tune.approach": "skip-gram predicts context from the word (slower, better for rarer words); cbow the reverse.",
    "tune.weight_by": "How often an n-gram is repeated in the corpus: log5 of its match count (freq), of its volume count (doc_freq), or once (none).",
    "tune.seeds": "Models per cell and year with different random seeds; 2 or more measures seed stability.",
    "tune.split_half": "Also train on each random half of a year's corpus and score their agreement (split-half reliability).",
    "tune.unk_mode": "strip: drop <UNK> tokens, keep the n-gram if two real tokens remain. reject: drop any n-gram with one. retain: keep <UNK> as a token.",
    "tune.name": "Name of this search; results go to <corpus>/tuning/<name>/. Blank: a timestamp. Required when Jobs on the Submit tab is above 1: the tasks of an array share one search by its name.",
    "tune.mode": "resume keeps models already trained (a grown grid trains only its new cells); restart deletes the search first.",
    "tune.workers": "CPUs to use in total. Blank = all of the job's.",
    "tune.workers_per_model": "Threads per model, at least; CPUs / threads models train at once, across years. When fewer models remain than that, each gets more threads.",
    "tune.neighbours": "Nearest neighbours per probe word compared between two models.",
    "tune.probes_per_decile": "Probe words sampled from each frequency decile of the vocabulary.",
    "tune.similarity_dataset": "A word-pair similarity file (word, word, score per line). Blank: WordSim-353 and SimLex-999 for an English corpus, none for another.",
    "tune.analogy_dataset": "An analogy questions file (a b c d per line). Blank: Google's questions-words for an English corpus, none for another.",
    "tune.axis_lexicon": "Human valence ratings (word, rating per line) for the axis scores. Blank: the VADER lexicon the image carries, for an English corpus; none: skip them.",
    "tune.axis_poles": "Two lines of pole words, pleasant then unpleasant, for the axis. Blank: the implicit-association lists.",
    "tune.temp_dir": "Where the years' corpus files are written. Blank: inside the search directory. A job's node-local $TMPDIR is faster: write it as $TMPDIR (expanded in the job).",
    "tune.keep_models": "Keep the trained models after scoring (they are small).",
    "train.years": "First and last year of the study; every year between them with data gets an ensemble. With year bins, every bin the period touches does (1968-2009 in 5-year bins: 1965, 1970, ... 2005).",
    "train.vector_size": "Dimensions of each word vector. The Inspect tab's search table shows what tuning suggested.",
    "train.window": "Context words on each side of the target.",
    "train.min_count": "Words seen fewer times than this in a year's corpus are left out of that year's model.",
    "train.epochs": "Passes over the corpus.",
    "train.approach": "skip-gram predicts context from the word (slower, better for rarer words); cbow the reverse.",
    "train.weight_by": "How often an n-gram is repeated in the corpus: log5 of its match count (freq), of its volume count (doc_freq), or once (none).",
    "train.corpus_replicates": "Resamples of each year's corpus, each trained separately: the spread across them is the text's share of a measurement's error. 20 is a working default; 40 for a tight error estimate; 1 with resampling off.",
    "train.seeds_per_corpus": "Models trained on each resample with different seeds: their spread is the fit's share. 2 separates it from the text's.",
    "train.resampling": "poisson: every n-gram's repeat count is redrawn from a Poisson with that mean, another same-sized sample of books. none: the corpus as it is; only the seeds vary.",
    "train.noise_seed": "The number every replicate's seeds derive from; the same number reproduces the ensemble.",
    "train.unk_mode": "strip: drop <UNK> tokens, keep the n-gram if two real tokens remain. reject: drop any n-gram with one. retain: keep <UNK> as a token.",
    "train.axis_lexicon": "Human valence ratings (word, rating per line) for the noise profile measured across each year's replicates. Blank: the VADER lexicon the image carries, for an English corpus; none: skip it.",
    "train.axis_poles": "Two lines of pole words, pleasant then unpleasant, for that axis. Blank: the implicit-association lists.",
    "train.neighbours": "Nearest neighbours per probe word compared between replicates, for the neighbourhood noise profile. 0 skips it.",
    "train.probes_per_decile": "Probe words sampled from each frequency decile of the year's common vocabulary.",
    "train.similarity_dataset": "A word-pair similarity file scored on every replicate, for the benchmark noise profile. Blank: WordSim-353 and SimLex-999 for an English corpus, none for another.",
    "train.name": "Name of this ensemble; the models go to <corpus>/models/<name>/. Blank: a timestamp. Required when Jobs on the Submit tab is above 1: the tasks of an array share one ensemble by its name.",
    "train.mode": "resume keeps models already trained; restart deletes the ensemble first.",
    "train.workers": "CPUs to use in total. Blank = all of the job's.",
    "train.workers_per_model": "Threads per model, at least; CPUs / threads models train at once, across years. When fewer models remain than that, each gets more threads.",
    "train.corpus_writers": "Processes writing corpus resamples ahead of training (each streams the pivoted database).",
    "train.temp_dir": "Where the corpus resamples are written. Blank: inside the ensemble directory. A job's node-local $TMPDIR is faster: write it as $TMPDIR (expanded in the job).",
    # measure
    "measure.ensemble": "The trained ensemble to measure, from those under <corpus>/models/ (newest first). A directory elsewhere can be named in the settings file; the list then shows it as written.",
    "measure.name": "Name of this measure; its files go to <ensemble>/measures/<name>/. One name holds one specification: another axis or word list is another name.",
    "measure.kind": "projection: each word's cosine with the axis from the negative pole's centroid to the positive pole's, both built inside the model. similarity: cosine with the centroid of the target words. frequency: the word's share of the model's tokens.",
    "measure.words": ("The words to measure; each gets a series. Edit opens a window with a row per word, a search "
                      "box for a long list, and Import and Export for a text file of one word per line. A word is "
                      "written as it is in the models (kind, or kind_ADJ for a token Prepare kept under its tag). "
                      "A group written surgeon|physician|doctor is one series, the mean of its members inside each "
                      "model. Words a year's models lack are reported with how many replicates had them."),
    "measure.words_file": ("A text file of words to measure read each time the stage runs and added to the list "
                           "above: one per line. For the command line and notebooks; in this form, import the "
                           "file into the list instead (Edit, then Import), so that the settings file holds the "
                           "words."),
    "measure.positive": ("Pole words of the positive end of the axis (at least 3), edited and imported as the words "
                         "to measure are. Pairs (he/she, man/woman) go as two lists: the axis is the same."),
    "measure.negative": "Pole words of the negative end (at least 3).",
    "measure.poles_file": ("A text file of pole words read each time the stage runs and added to the two lists: two "
                           "lines (positive, then negative), or one positive,negative pair per line. For the "
                           "command line and notebooks; in this form, import a file into each pole instead."),
    "measure.target": "For a similarity: the word, or words, whose centroid each word is compared with.",
    "measure.years": "First and last year to measure. Blank: every year of the ensemble.",
    "measure.mode": "resume keeps years already measured and fills in the rest (years whose models are still training are left pending); restart deletes this measure first.",
    "measure.workers": "Models read at once; each holds a whole model in memory. Blank: 8, or the job's CPUs if fewer.",
    "measure.out_dir": "Write the files here instead of under the ensemble (for a project directory of your own).",
}


@dataclass
class Field:
    name: str                 # key in the settings file
    kind: str                 # "text" | "int" | "float" | "bool" | "optbool" | "choice" | "list" | "path" | "range" | "grid" | "multigrams" | "keeplist" | "wordlist"
    default: Any = None
    required: bool = False
    choices: Optional[List[str]] = None
    help: str = ""
    api_name: Optional[str] = None  # python argument name if different from `name`
    label: Optional[str] = None     # plain-language label (defaults to name)
    advanced: bool = False

    @property
    def title(self) -> str:
        return self.label or self.name


@dataclass
class Section:
    name: str
    fields: List[Field] = field(default_factory=list)


def parse_args_doc(doc: Optional[str]) -> Dict[str, str]:
    """Return {arg_name: help} from a Google-style ``Args:`` docstring section."""
    if not doc:
        return {}
    lines = inspect.cleandoc(doc).splitlines()
    out: Dict[str, str] = {}
    in_args = False
    current = None
    for line in lines:
        if re.match(r"^\s*Args:\s*$", line):
            in_args = True
            continue
        if in_args and re.match(r"^\S", line):      # next section header
            break
        if not in_args:
            continue
        m = re.match(r"^\s{1,8}(\w+)(?:\s*\([^)]*\))?:\s*(.*)$", line)
        if m:
            current = m.group(1)
            out[current] = m.group(2).strip()
        elif current and line.strip():
            out[current] += " " + line.strip()
    return out


def _kind_for(annotation: Any, default: Any, name: str, stage: str = "") -> str:
    if name in GRID_AXES and stage == "tune":
        return "grid"
    if name in CHOICES:
        return "choice"
    if name.endswith("_range") or name == "years":
        return "range"
    if name == "combine":
        return "multigrams"
    if name == "keep":
        return "keeplist"
    if stage == "measure" and name in ("words", "positive", "negative", "target"):
        return "wordlist"                                  # a list edited in a window, with import and export
    if name == "ensemble" and stage == "measure":
        return "ensemble"                                  # a list of the corpus's ensembles
    if name.endswith("_dataset"):
        return "path"
    if name in ("vocabulary", "lemma_table"):
        return "path"
    if name.endswith(("_stub", "_dir", "_path", "_file")):
        return "path"
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    optional = False
    if origin is typing.Union and type(None) in args:   # Optional[X]
        optional = True
        inner = [a for a in args if a is not type(None)]
        annotation = inner[0] if len(inner) == 1 else annotation
        origin = typing.get_origin(annotation); args = typing.get_args(annotation)
    text = str(annotation)
    if annotation is bool and optional and default is None:
        return "optbool"                                  # yes / no / leave to the default
    if annotation is bool or isinstance(default, bool):
        return "bool"
    if annotation is int or isinstance(default, int) and not isinstance(default, bool):
        return "int"
    if annotation is float or isinstance(default, float):
        return "float"
    if origin in (tuple, list, set) or any(w in text for w in ("Tuple", "List", "Set", "tuple[", "list[", "set[")) or annotation is set:
        return "list"
    return "text"


def stage_sections(func: Callable[..., Any], stage: str) -> List[Section]:
    """Build the ``corpus`` and ``<stage>`` sections for a stage function."""
    sig = inspect.signature(func)
    try:
        hints = typing.get_type_hints(func)
    except Exception:
        hints = {}
    docs = parse_args_doc(func.__doc__)
    api_to_corpus = {v: k for k, v in CORPUS_KEY_MAP.items()}

    corpus = Section("corpus")
    stage_sec = Section(stage)
    for pname, p in sig.parameters.items():
        if pname in HIDDEN or f"{stage}.{pname}" in HIDDEN:
            continue
        ann = hints.get(pname, p.annotation)
        default = None if p.default is inspect.Parameter.empty else p.default
        required = p.default is inspect.Parameter.empty
        key = api_to_corpus.get(pname, pname)
        # A corpus key can share its name with a stage's own setting (the corpus's
        # name, a search's name): its choices, label, help and place are looked up
        # as corpus.<key> first.
        ckey = f"corpus.{key}" if pname in api_to_corpus else key
        skey = f"{stage}.{key}"
        kind = _kind_for(ann, default, key, stage)
        if kind != "grid" and (ckey in CHOICES or skey in CHOICES):
            kind = "choice"                 # tune's grid axes stay rows of toggles, though train lists their values
        choices = CHOICES.get(skey) or CHOICES.get(ckey) or CHOICES.get(key)
        if kind == "grid":
            from lexichron.training.grid import AXIS_BY_NAME
            axis = AXIS_BY_NAME[key]
            choices = [str(v) for v in axis.presets]
            default = list(axis.default)
        f = Field(key, kind, default, required,
                  choices, (HELP.get(ckey) if ckey != key else None) or HELP.get(f"{stage}.{key}") or HELP.get(key)
                  or docs.get(pname, ""),
                  api_name=pname if key != pname else None,
                  label=(LABELS.get(ckey) if ckey != key else None) or LABELS.get(f"{stage}.{key}") or LABELS.get(key),
                  advanced=key in ADVANCED)
        (corpus if pname in api_to_corpus else stage_sec).fields.append(f)
    order = ORDER_BY_STAGE.get(stage, ORDER)
    def place(section: str, f: Field) -> int:
        for k in ((f"corpus.{f.name}",) if section == "corpus" else ()) + (f.name,):
            if k in order:
                return order.index(k)
        return len(order)
    for sec in (corpus, stage_sec):
        sec.fields.sort(key=lambda f, name=sec.name: place(name, f))
    return [corpus, stage_sec]


# Slurm settings come from three layers (lexichron.slurm_settings): per-stage
# defaults, the user's account and partition, and the settings file's
# `slurm:` section with a block per stage. The defaults here are the fallback.
SLURM_FIELDS = Section("slurm", [
    Field("account", "text", "", True, help="Slurm account, e.g. torch_pr_600_general. The first one you save "
          "becomes your default for every corpus; a different one here applies to this corpus only.", label="Account"),
    Field("partition", "text", "", False, help="Partition (leave empty for the cluster's default). Kept with the "
          "account as your default.", label="Partition"),
    Field("cpus", "int", 40, True, help="CPUs for the job (also the worker count unless set). Each stage has its "
          "own default: 40 for acquire and prepare (more finish sooner, with memory to match), 64 for tune and train "
          "(a 64-core slice starts within minutes). A Davies corpus is far smaller and has its own: 20 for acquire "
          "(one worker an archive; COHA has 20), 10 or 20 for prepare, 32 for tune and train. Saved for the stage shown.", label="CPUs"),
    Field("mem", "text", "28G", True, help="Memory, e.g. 28G. Acquisition needs about 0.6G per worker plus 3G; preparing "
          "about 0.9G per worker plus 4G when it pivots (0.4G for unigrams); tune and train default to 64G, mostly "
          "reclaimable page cache. A Davies corpus needs far less (COHA: under 7G at every stage before training). The Submit tab shows the estimate. Slurm's own MaxRSS reads much higher than a "
          "job needs: it counts the pages forked workers share once per worker.",
          label="Memory"),
    Field("time", "text", "12:00:00", True, help="Time limit, HH:MM:SS or D-HH:MM:SS. Defaults: 12 hours for "
          "acquire and prepare, two days for tune, one day for train; for a Davies corpus an hour or less for acquire "
          "and prepare (COHA took minutes) and 12 hours for tune and train.", label="Time limit"),
    Field("job_name", "text", "lexichron", False, help="Job name shown in squeue", label="Job name"),
    Field("jobs", "int", 1, False, help=("Split the run over this many jobs (a Slurm job array), all writing into the "
          "same output. Tune shares out its models, so a search can use as many jobs as it has models. "
          "Train shares out its corpus resamples (years x corpus replicates), each with the models fitted "
          "to it, so an ensemble can use that many jobs. A job with one or two models needs only their "
          "CPUs. Measure gives each job every N-th year. Each job gets the CPUs, memory and time above. Shown for tune, train and measure; "
          "the others run as one job."), label="Jobs"),
])
