"""Settings of earlier versions are not carried over: a file that still has
one is refused by name, as any unknown key is, instead of being read as
something else or dropped without a word."""
import pytest

from lexichron.cli import _resolve, stage_entry
from lexichron.config import ConfigError, apply_overrides, build_call, load_project


def _file(tmp_path, **sections):
    import yaml
    cfg = {"corpus": {"release": "20200217", "name": "eng", "ngram_size": 5, "db_path_stub": str(tmp_path)}}
    cfg.update(sections)
    p = tmp_path / "lexichron.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def _call(cfg, stage):
    return build_call(_resolve(stage_entry(stage)), cfg, stage)


def test_a_current_file_loads_as_written(tmp_path):
    cfg = load_project(_file(tmp_path, acquire={"workers": 20}, prepare={"keep": ["boys"], "vocabulary_size": 20000}))
    assert cfg["prepare"] == {"keep": ["boys"], "vocabulary_size": 20000}          # nothing renamed, nothing dropped
    assert _call(cfg, "acquire")["workers"] == 20 and _call(cfg, "acquire")["repo_corpus_id"] == "eng"
    call = _call(cfg, "prepare")
    assert call["keep"] == ["boys"] and call["vocabulary_size"] == 20000 and call["ngram_size"] == 5


def test_the_corpus_is_named_by_name_alone(tmp_path):
    """``corpus.language`` was the identifier's first key. It is not read
    any more, in a file or as an override."""
    cfg = load_project(_file(tmp_path))
    cfg["corpus"]["language"] = cfg["corpus"].pop("name")
    with pytest.raises(ConfigError, match="unknown key in 'corpus' section: language"):
        _call(cfg, "acquire")
    cfg = load_project(_file(tmp_path))
    apply_overrides(cfg, ["corpus.language=eng-us"])
    assert cfg["corpus"]["name"] == "eng"                                           # not taken for the name
    with pytest.raises(ConfigError, match="unknown key in 'corpus' section: language"):
        _call(cfg, "acquire")


@pytest.mark.parametrize("stage, key, value", [
    ("acquire", "combined_multigrams", ["working class"]),
    ("acquire", "combined_multigrams_case", ["working class"]),
    ("acquire", "combined_multigrams_file", "sequences.txt"),
    ("acquire", "combined_bigrams", ["working class"]),
    ("acquire", "compact_after_ingest", True),
    ("prepare", "always_include", ["boys"]),
    ("prepare", "always_include_case", ["Boys"]),
    ("prepare", "always_include_file", "keep.txt"),
    ("prepare", "output_vocabulary", True),
    ("prepare", "output_vocabulary_top_n", 30000),
    ("prepare", "output_vocabulary_year_range", [1968, 2019]),
    ("prepare", "output_vocabulary_spell_check", True),
    ("prepare", "vocabulary_top_n", 30000),
    ("prepare", "compact_after_ingest", True),
    ("prepare", "smart_partitioning", True),
])
def test_a_setting_that_no_longer_exists_is_refused(tmp_path, stage, key, value):
    cfg = load_project(_file(tmp_path, **{stage: {key: value}}))
    assert cfg[stage] == {key: value}
    with pytest.raises(ConfigError, match=f"unknown key in '{stage}' section: {key}\\b"):
        _call(cfg, stage)


def test_the_stage_is_prepare(tmp_path):
    """The stage that was Filter has no entry under its old name."""
    with pytest.raises(ConfigError):
        stage_entry("filter")
    assert stage_entry("prepare") == "lexichron.stages.prepare:prepare_ngrams"


def test_a_section_no_stage_reads_is_refused(tmp_path):
    """A section under a name nothing reads (the stage's old name, a
    misspelling) would be ignored and the stage run on its defaults."""
    import pytest
    from lexichron.config import ConfigError, load_project
    project = tmp_path / "lexichron.yaml"
    project.write_text("corpus:\n  name: eng-us\nfilter:\n  min_len: 4\n")
    with pytest.raises(ConfigError, match="unknown section 'filter'.*prepare"):
        load_project(project)
    project.write_text("corpus:\n  name: eng-us\nprepare:\n  min_len: 4\nslurm:\n  cpus: 4\n")
    assert load_project(project)["prepare"] == {"min_len": 4}


def test_the_ui_s_reading_leaves_such_a_section_out_and_names_it(tmp_path):
    """The command line refuses the file; the UI opens what is still read and says what is not."""
    from lexichron.config import load_project
    project = tmp_path / "lexichron.yaml"
    project.write_text("corpus:\n  name: eng-us\nfilter:\n  min_len: 4\ntune:\n  years: [1990, 2000]\n")
    unread = []
    cfg = load_project(project, unread=unread)
    assert unread == ["filter"] and cfg == {"corpus": {"name": "eng-us"}, "tune": {"years": [1990, 2000]}}
    unread = []
    project.write_text("corpus:\n  name: eng-us\nprepare:\n  min_len: 4\n")
    assert load_project(project, unread=unread)["prepare"] == {"min_len": 4} and unread == []
