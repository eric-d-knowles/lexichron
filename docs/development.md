# Development installation

The [README](../README.md) installs lexichron as a prebuilt image, which is
what a user needs. This page is for changing the code.

For working on lexichron itself: an editable install from source. Linux x86_64
only (`rocks-shim` ships a wheel for that platform alone).

**1. Clone the repository.**

```bash
git clone https://github.com/eric-d-knowles/lexichron.git
cd lexichron
```

**2. Make an environment, or use one you have.** The Cython extensions need
a C++ compiler. A new environment, from `environment.yml` (Python 3.11, the
compiler, Cython, Enchant, and lexichron itself with the test tools):

```bash
conda env create -f environment.yml
conda activate lexichron
```

Or an existing one:

```bash
conda activate your-environment
conda install -c conda-forge cxx-compiler
pip install -e '.[dev]'
```

With the environment active, `which lexichron` should name its command, not
`~/.local/bin/lexichron` (which runs the image).

**3. Install the Enchant dictionaries and NLTK data**, once per environment:

```bash
bash scripts/setup_nlp_resources.sh
```

It installs Enchant if missing, the Hunspell dictionaries for every supported
language, and the NLTK Swadesh list, with activation hooks so pyenchant finds
them. spaCy's models download on first import.

**4. Rebuild gensim's corpus reader without the GIL**, once per environment.
The stock reader re-takes the GIL for every line, which on five-token n-gram
lines caps a model at three or four cores. The image does this at build time:

```bash
pip install --target /tmp/cython-for-gensim "Cython==3.1.3"
PYTHONPATH=/tmp/cython-for-gensim python scripts/patch_gensim.py
rm -rf /tmp/cython-for-gensim
```

`pip install --force-reinstall gensim` undoes it. When you run a stage from
the environment yourself, set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`
first (the batch scripts and the image do), or OpenBLAS's threads halve
training speed.

**5. Register a Jupyter kernel** if you want one:

```bash
python -m ipykernel install --user --name=lexichron --display-name="Python (lexichron)"
```

## Tests

```bash
python -m pytest -q tests
```

The suite needs no corpus and no gensim training: the tests make their own
small databases. The container workflow runs the same suite inside every
image it builds.

## Further reading

- [architecture.md](architecture.md): how acquire and filter work inside,
  and how training is scheduled.
- [methods.md](methods.md): what the stages compute and why.
- `container/README.md`: how the image is built.
