# localfold

AlphaFold 3 and its lineage, AlphaFold 2 and ESMFold2, as native GPU programs: an AlphaFold 3 job file (or a
sequence) in, a structure and its confidences out. Prebuilt for every current NVIDIA GPU (CUDA, on Linux) and for
Apple silicon (Metal, on macOS) - one `pip install`, which picks the build for the machine; no compiler, no Python
deep-learning stack, no Node.

```
pip install localfold

cf-af3 --job=kras.json --out=kras.pdb                  # AlphaFold 3 (or --model=boltz2, chai1, ...)
cf-af2 --sequence=MKV...:GSH... --search --out=dimer.pdb
cf-ef2 --sequence=MKV... --out=fold.pdb                # ESMFold2: no alignment needed
cf-bioemu2 --sequence=MKV... --out=fold.pdb            # BioEmu2 (--samples=N for an ensemble)
```

Or the whole website, on this machine, folding with its GPU:

```
localfold serve                      # opens http://127.0.0.1:8710 - the LocalFold page, every fold native
```

`localfold serve` serves the [LocalFold website](https://localfold.org)'s own page on 127.0.0.1 and sends every fold
it asks for to these native ports instead of the browser's WebGPU: about twice as fast on an Apple M2, every model
(chai-1 and OpenDDE included), folds past the browser's buffer limits, and no weights loaded into a browser tab. The
page's Stop ends a fold, and Ctrl-C stops the server. `--port`, `--no-open` and `--weights-dir` are its options.

Each command fetches its model's weights the first time (into `~/.cache/localfold`, or `--weights-dir=<dir>`),
featurises the input exactly as the [LocalFold website](https://localfold.org) does, and folds. `--help` lists every
option.

`cf-fetch <model>` downloads a model's weights ahead of time, and `cf-fetch ccd` wwPDB's whole chemical
component dictionary (519 MB): ligands and modified residues are then read from it instead of being fetched from the
RCSB one at a time - so once the weights and the dictionary are here, a fold needs no network. `--ccd=<components.cif>`
names a dictionary you already have.

| command | models (`--model=`) | takes |
|---|---|---|
| `cf-af3` | `af3` (AlphaFold 3, default), `boltz2`, `chai1`, `protenix2`, `intellifold2`, `rosettafold3`, `opendde`, `openbind0` | proteins, DNA, RNA, ligands (CCD or SMILES), ions, glycans, modified residues, covalent bonds, alignments, templates |
| `cf-af2` | `model_1_ptm` ... `model_5_ptm`, `model_1_multimer_v3` ... `model_5_multimer_v3` | protein chains, alignments, templates |
| `cf-ef2` | `ef2-fast-600m` (default), `ef2-fast-300m` | proteins, DNA, RNA, ligands, modified residues - from the sequence alone |
| `cf-bioemu2` | `bioemu2` (Microsoft's bioemu2-preview, MIT) | proteins, DNA, RNA, ligands (CCD or SMILES), ions, modified residues, covalent bonds - an ensemble of samples, with no confidence head |

`--search` fetches alignments from the ColabFold MMseqs2 server, which **sends your sequences to
api.colabfold.com**; without it a fold runs from the sequence (or the alignments you pass) and nothing leaves the
machine but the first weight download.

## Requirements

On Linux (the CUDA build):

- Linux, x86_64 or aarch64 (NVIDIA's ARM machines: GH200, GB200, DGX Spark), with glibc 2.28 or newer
  (RHEL/Alma/Rocky 8, Ubuntu 20.04, Debian 11 and later); on Windows, inside WSL2
- an NVIDIA GPU from the T4 on (Turing, Ampere, Ada, Hopper, Blackwell) and a driver of the CUDA 13 era (580 or
  newer) - the binaries are built with CUDA 13, as Colab builds them
- `curl` and `gzip` (the weight download and the MMseqs2 search)

cuBLAS comes from NVIDIA's `nvidia-cublas` wheel (CUDA 13), installed as a dependency.

On a Mac (the Metal build):

- Apple silicon (M1 or later) and macOS 13 or newer
- nothing else: the binaries use only the system's frameworks. Their GPU kernels are compiled for your Mac the first
  time each is used (cached in `~/.cache/localfold/metal`), so a first fold takes a few seconds longer than the next.

The Metal build is the CUDA programs translated (the repository's `metal/`) and folds the same structures: run on the
NVIDIA build's regression cases, AlphaFold 2 and ESMFold2 agree with an A100's figures to within a few hundredths of
an angstrom, and the AlphaFold 3 lineage to within a seed's spread. `chai1` has not been run on it.

## Weights and licences

AlphaFold 3's parameters are Google DeepMind's, for academic non-commercial use only: the first download asks you to
accept the [terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) (or pass
`--accept-model-terms=alphafold3`). Every other model's weights carry their authors' licences; check them
before use beyond research.

## More

The guides for each family - inputs, options, outputs, intermediate results with `--frames=<dir>` - are in the
repository: [cuda/af3](https://github.com/sokrypton/localfold/tree/main/cuda/af3),
[cuda/af2](https://github.com/sokrypton/localfold/tree/main/cuda/af2),
[cuda/ef2](https://github.com/sokrypton/localfold/tree/main/cuda/ef2).

## Annotated CIF inputs (development API)

`localfold fold` and `localfold.annotated_cif.ModelRunner` reuse the binaries in
this wheel. There is no second native package and no CUDA 12 dependency: Linux
continues to use LocalFold's CUDA 13 build and cuBLAS 13. The existing commands
retain their Python 3.8 requirement; this optional adapter needs Python 3.12+.

The shared annotated-CIF API is currently in
[colabfold-jax #26](https://github.com/sokrypton/colabfold-jax/pull/26), not a
released dependency. Until that API is released, install its reviewed source
revision explicitly in the same environment (and record that revision):

```sh
pip install 'alphafold3-colabfold[annotated-cif] @ git+https://github.com/kierandidi/colabfold-jax.git@feat/annotated-cif'
pip install ./python
localfold fold input.cif output --model alphafold3 --model-dir /weights/af3 --ccd /data/components.cif
```

This checkout pins the accepted native CIF-output changes. An older installed
wheel's binaries must not be substituted for them. Build with the existing
`python/build_wheel.sh` CUDA 13 workflow; no package release is part of this PR.
A released minimum version for the JAX dependency must be set before release.

For repeated inputs, keep the native process and weights resident:

```python
from localfold.annotated_cif import ModelRunner

with ModelRunner('alphafold3', '/weights/af3', ccd='/data/components.cif') as runner:
    runner.fold('input.cif', 'output', seed=1)
```

`fold()` also accepts ordinary `.json` requests and sequence-only JSON-mode
CIFs. Omitting `seed` preserves the request's seed; `--seed` overrides it.
Structural CIFs can supply paired/unpaired MSAs, direct template CIFs with
query/template mappings, contact/pocket constraints and named crosslinkers
through the shared `folding_input` controls category. Coordinate targets can
coexist with external templates: only coordinate targets receive the native
`coordinateTarget` marker. Native AF2 supports at most one template per chain,
including coordinate targets and external hits together. Requests exceeding
that limit are refused before native export for both JSON and CIF; select one
template or use the JAX runner. AF3-family ports support mixed templates.

For explicit search requests (`null` MSA/template fields), pass
`data_pipeline_config` to `runner.fold()` or run the shared JAX data pipeline
before `runner.predict()`. The CLI expects searches to be resolved already.
Pending searches are refused before native featurization. Named crosslinks
are expanded before prediction while preserving authored numbering.

The adapter uses the native model's existing JSON featurization and bond
policies. It does not introduce `_bondsAreTopology`, new leaving-atom rules, or
new polymer-link features. Annotated bonds are passed as explicit native JSON
bonds; the JAX adapter's topology-to-restraint projection is not applied here.
Consequently, this is not a claim of identical conditioning across engines.
Emitted output bonds can retain authored metadata; absent bonds are not added.

Coordinate templates on models without a template encoder are refused. The
accepted native refusals for MSE-as-modification and ESMFold2 job MSAs remain.
Coordination bonds and more than one seed per native job are also refused.
Native GPU accuracy for this integration still needs qualification. The initial
entrypoint is Linux CUDA only; the Metal port has not been qualified for it.

`bin_dir` / `LOCALFOLD_BIN_DIR` and `featurise_dir` /
`LOCALFOLD_FEATURISE_DIR` support a built source checkout. By default, each
runner creates private featurizer symlinks to the wheel's existing `cf-fetch`,
so concurrent runners do not mutate a shared aliases directory. CCD data is
supplied explicitly with `ccd` / `--ccd`, `LOCALFOLD_CCD`, or
`LIBCIFPP_DATA_DIR/components.cif`.

CPU bridge tests (with the optional dependency installed):

```sh
PYTHONPATH=python python -m pytest python/tests
python3 tools/check-python-portability.py
```

To include the ten-family real native conditioning export comparison, set
`LOCALFOLD_TEST_FEATURISERS` to a directory containing `af3-featurise` and
`LOCALFOLD_TEST_CCD` to `components.cif` when running pytest. This compares
MSA, template and supported restraint tensors from equivalent JSON/CIF inputs;
it does not substitute for GPU inference qualification.
