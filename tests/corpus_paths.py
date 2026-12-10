"""Where a test corpus keeps its databases, by the names the tests use."""
from lexichron.corpora import corpus_layout


def derive_paths(stub, ngram_size, release, corpus, treatment=None):
    layout = corpus_layout(str(stub), ngram_size, release, corpus, treatment=treatment)
    return {"src_db": layout.raw_db, "dst_db": layout.processed_db, "pivoted_db": layout.training_db,
            "vocabulary": layout.vocabulary}
