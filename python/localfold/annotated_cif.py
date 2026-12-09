"""Annotated CIFs through LocalFold's resident CUDA binaries (optional Python 3.12 API)."""
from __future__ import annotations

import sys
if sys.version_info < (3, 12):
    raise ImportError("LocalFold's annotated API requires Python 3.12 or newer; the native CLI still supports Python 3.8")


import json
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from alphafold3.common.annotated_cif import annotated_cif_to_input
from alphafold3.common.folding_input import Input
from alphafold3.common.output_cif import finalize_prediction_cif
from alphafold3.model import model_registry
from alphafold3.model.confidence_types import aggregate_confidences
from biotite.structure.io.pdbx import CIFFile
from localfold import annotated_runtime as runtime


def _authored_token_residue_ids(fold_input: Input, chain_ids: list[str], residue_ids: list[int]) -> list[int]:
    """Restore output labels for each token, including atomized polymer residues."""
    numbering = fold_input.residue_numbering or {}
    model_numbering = fold_input.model_residue_numbering or {}
    by_chain = {}
    for chain in fold_input.chains:
        if not hasattr(chain, "sequence"):
            continue
        dense = range(1, len(chain.sequence) + 1)
        by_chain[chain.id] = dict(zip(model_numbering.get(chain.id, dense),
                                      numbering.get(chain.id, dense), strict=True))
    return [by_chain[chain][residue] if chain in by_chain else residue
            for chain, residue in zip(chain_ids, residue_ids, strict=True)]


_NATIVE_AF3 = {"alphafold3", "openbind0", "boltz2", "intellifold2", "rosettafold3",
               "chai1", "protenix2", "mol1", "opendde", "opendde_v2"}
_NATIVE_ESM = {"esmfold2", "esmfold2_fast", "esmfold2_1", "esmfold2_1_fast",
               "esmfold2_lm600m", "esmfold2_lm300m"}


def supported_models() -> tuple[str, ...]:
    """Canonical folding models available in the four native CUDA ports."""
    return tuple(sorted(_NATIVE_AF3 | _NATIVE_ESM | {"bioemu2", "af2_ptm", "af2_multimer"}))


def _companion_path(weights: Path, name: str, explicit: str | Path | None) -> Path:
    candidates = [Path(explicit).resolve()] if explicit else [weights.parent / name, weights / name]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"{name} language-model weights are required; pass esm_dir/esmc_dir or place them beside {weights}")


class ModelRunner:
    """Keep weights resident while folding successive inputs, including batches."""

    def __init__(self, model: str, model_dir: str | Path, *, bin_dir: str | Path | None = None,
                 featurise_dir: str | Path | None = None,
                 ccd: str | Path | None = None, esmc_dir: str | Path | None = None,
                 esm_dir: str | Path | None = None, model_name: str | None = None,
                 num_recycles: int | None = None, num_sampling_steps: int | None = None,
                 num_diffusion_samples: int = 1, timeout: float = 1200):
        spec = model_registry.get(model)
        self.model = spec.name
        if self.model not in supported_models():
            raise ValueError(f"{self.model} has no native CUDA port; use the JAX runner for this model")
        self.bin_dir = runtime.runtime_directory(bin_dir)
        self.ccd = runtime.ccd_path(ccd)
        self.environment = None  # The wheel's CUDA 13 RPATH resolves its existing cuBLAS dependency.
        self.weights = Path(model_dir).resolve()
        self.timeout = timeout
        self.esm = self.model in _NATIVE_ESM
        self.port = "ef2" if self.esm else "af2" if spec.engine == "af2" else "bioemu2" if self.model == "bioemu2" else "af3"
        self.family = "af3" if self.model == "alphafold3" else self.model
        num_recycles = getattr(spec, "default_num_recycles", 3) if num_recycles is None else num_recycles
        num_sampling_steps = getattr(spec, "sampler", {}).get("steps", 200) if num_sampling_steps is None else num_sampling_steps
        self.num_recycles = num_recycles
        self._lock = threading.Lock()
        if self.port in {"ef2", "af2", "bioemu2"} and num_diffusion_samples != 1:
            raise ValueError(f"The CUDA {self.model} bridge accepts one sample per job")
        if self.port == "af2":
            selected = model_name or ("model_1_multimer_v3" if self.model == "af2_multimer" else "model_1_ptm")
            permitted = {f"model_{i}_{'multimer_v3' if self.model == 'af2_multimer' else 'ptm'}" for i in range(1, 6)}
            if selected not in permitted:
                raise ValueError(f"{selected} is not a checkpoint of {self.model}")
            self.model_name = selected
            if not (self.weights / "model.idx").is_file():
                self.weights = next((self.weights / name for name in (selected, f"af2_{selected}")
                                     if (self.weights / name / "model.idx").is_file()), self.weights)
            bundles = [f"--weights={self.weights}"]
            flags = ["--exact", f"--recycles={num_recycles}"]
        elif self.port == "bioemu2":
            bundles = [f"--weights={self.weights}"]
            flags = ["--exact", f"--steps={num_sampling_steps}", f"--passes={num_recycles + 1}", "--samples=1"]
        else:
            if self.esm:
                tower = getattr(spec, "language_model", None) or ("esmc_600m" if self.model.endswith("lm600m") else "esmc_300m" if self.model.endswith("lm300m") else "esmc")
                companion = _companion_path(self.weights, tower, esmc_dir)
                bundles = [f"--fold-bundle={self.weights}", f"--esmc-bundle={companion}"]
            else:
                bundles = [f"--bundle={self.weights}", f"--family={self.family}"]
                if self.model == "chai1":
                    bundles.append(f"--esm-bundle={_companion_path(self.weights, 'esm2', esm_dir)}")
            flags = ["--exact", "--no-fp8", "--update=euler", "--schedule=karras",
                     f"--steps={num_sampling_steps}",
                     f"--passes={num_recycles + 1}" if self.esm else f"--recycles={num_recycles + int(self.model == 'chai1')}",
                     "--msa-draw=native" if self.esm else "--msa-draw=pass"]
            if self.model == "chai1":
                flags.append("--chai-second-order")
            if not self.esm:
                flags.append(f"--samples={num_diffusion_samples}")
        self._temporary = tempfile.TemporaryDirectory(prefix="localfold-annotated-")
        self.directory = Path(self._temporary.name)
        self.featurise_dir = runtime.featurisers(self.directory, self.bin_dir, featurise_dir)
        self.log_path = self.directory / "server.log"
        self.log = self.log_path.open("w")
        self.serial = 0
        self.process = None
        try:
            self.process = subprocess.Popen(
                [str(self.bin_dir / f"cf-{self.port}"), "-", *bundles, *flags, f"--serve={self.directory}"],
                stdout=self.log, stderr=subprocess.STDOUT, env=self.environment,
            )
            self._wait(lambda: "serving" in self.log_path.read_text())
        except BaseException:
            self.close()
            raise

    def _wait(self, completed: Callable[[], bool]) -> None:
        """Wait for the current request, surfacing crashes and bounded timeouts."""
        deadline = time.monotonic() + self.timeout
        while not completed():
            if self.process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError(f"CUDA worker stopped or timed out:\n{self.log_path.read_text()[-4000:]}")
            time.sleep(0.01)

    def predict(self, fold_input: Input, output_dir: str | Path, *, save_full_outputs: bool = True) -> None:
        """Fold one shared input; compact output retains the CIF and summary JSON."""
        with self._lock:
            self._predict(fold_input, output_dir, save_full_outputs=save_full_outputs)

    def _predict(self, fold_input: Input, output_dir: str | Path, *, save_full_outputs: bool = True) -> None:
        from alphafold3.data.featurisation import validate_fold_input
        from alphafold3.model.pipeline.model_features import check_constraints_supported
        fold_input, dropped = fold_input.expand_crosslinks()
        if dropped:
            import logging
            logging.warning("Dropped overlapping crosslinks: %s", dropped)
        validate_fold_input(fold_input)
        check_constraints_supported(fold_input, model_registry.get(self.model))
        if any(code == "MSE" for chain in fold_input.protein_chains for code, _ in chain.ptms):
            raise ValueError("Native MSE-as-modification support is not qualified; use the JAX runner")
        if self.esm and any(chain.unpaired_msa or chain.paired_msa for chain in fold_input.protein_chains):
            raise ValueError("Native ESMFold2 does not support a job's supplied MSA")
        if self.model in {"af2_ptm", "af2_multimer"}:
            for chain in fold_input.protein_chains:
                if len(chain.templates) > 1:
                    raise ValueError(
                        f"Native AlphaFold 2 supports at most one template per chain; "
                        f"chain {chain.id} has {len(chain.templates)}. Coordinate targets "
                        "and external templates count toward the same limit; select one "
                        "or use the JAX runner."
                    )
        if any(kind != "covale" for kind in fold_input.bonded_atom_types or ()):
            raise ValueError("CUDA does not yet distinguish coordination from covalent bonds")
        if len(fold_input.rng_seeds) != 1:
            raise ValueError("Give one seed per CUDA job")
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        data = output / "native_input"
        data.mkdir()
        source = data / "job.json"
        payload = json.loads(fold_input.to_json())
        # Structural CIF bonds describe topology, including links to atomized residues.
        if fold_input.bonds_are_topology:
            payload["_bondsAreTopology"] = True
        payload["sequences"] = [chain.to_dict() for chain in fold_input.chains]
        for entry, chain in zip(payload["sequences"], fold_input.chains, strict=True):
            protein = entry.get("protein")
            if protein:
                for template, original in zip(protein["templates"], chain.templates, strict=True):
                    if original.coordinate_target:
                        template["coordinateTarget"] = True
        if fold_input.residue_numbering:
            payload["residueNumbering"] = fold_input.residue_numbering
        if fold_input.model_residue_numbering:
            payload["modelResidueNumbering"] = fold_input.model_residue_numbering
        msa_flags = []
        if self.port == "af2":
            unpaired, paired = [], []
            for index, entry in enumerate(payload["sequences"]):
                if "protein" not in entry:
                    raise ValueError("AlphaFold 2 folds unmodified protein chains only")
                protein = entry["protein"]
                for field, paths in [("unpairedMsa", unpaired), ("pairedMsa", paired)]:
                    value = protein.pop(field, "")
                    path = data / f"{index}_{field}.a3m"
                    path.write_text(value or f">query\n{protein['sequence']}\n")
                    paths.append(str(path))
            msa_flags = [f"--a3m={','.join(unpaired)}"]
            if any(c.paired_msa for c in fold_input.protein_chains):
                msa_flags.append(f"--paired-a3m={','.join(paired)}")
        source.write_text(json.dumps(payload))
        command = [str(self.featurise_dir / f"{self.port}-featurise"), str(data),
                   f"--job={source}", f"--ccd={self.ccd}", f"--seed={fold_input.rng_seeds[0]}"]
        if self.esm:
            command += [f"--fold-bundle={self.weights}"]
        elif self.port == "af3":
            command += ["--no-weights", f"--family={self.family}"]
        elif self.port == "af2":
            command += [f"--weights={self.weights}", f"--recycles={self.num_recycles}", *msa_flags]
        with (data / "featurise.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=self.timeout, check=False,
                                    env=self.environment)
        if result.returncode:
            raise RuntimeError((data / "featurise.log").read_text()[-4000:])
        destination = output / f"{fold_input.name}_model.cif"
        self.serial += 1
        job = self.directory / f"{self.serial:08}"
        request = f"{data}\n--out={destination}\n"
        if self.port != "af2":
            request += f"--seed={fold_input.rng_seeds[0]}\n"
        job.with_suffix(".tmp").write_text(request)
        job.with_suffix(".tmp").rename(job.with_suffix(".job"))
        self._wait(lambda: job.with_suffix(".done").exists())
        if int(job.with_suffix(".done").read_text()) != 0:
            raise RuntimeError(job.with_suffix(".log").read_text()[-4000:])
        cif = CIFFile.read(destination)
        sites = cif.block["atom_site"]
        full_path = destination.with_name(f"{destination.stem}_confidences.json")
        confidence = json.loads(full_path.read_text())
        native_ids = list(dict.fromkeys(confidence["token_chain_ids"]))
        # C++ numbers polymers first and ligands afterward; restore the caller's chain IDs.
        chains = [c for c in fold_input.chains if hasattr(c, "sequence")] + list(fold_input.ligands)
        chain_ids = ({c.id: c.id for c in fold_input.chains} if self.port == "bioemu2"
                     else dict(zip(native_ids, [c.id for c in chains], strict=True)))
        for category_name, category in cif.block.items():
            for field, column in list(category.items()):
                if field.endswith("asym_id") or (category_name == "struct_asym" and field == "id"):
                    category[field] = [chain_ids[value] for value in column.as_array(str)]
        destination.write_text(finalize_prediction_cif(cif.serialize(), fold_input))
        coordinates = np.column_stack([sites[f"Cartn_{axis}"].as_array(float) for axis in "xyz"])
        if not len(coordinates) or not np.isfinite(coordinates).all():
            raise ValueError("CUDA returned missing or nonfinite coordinates")
        if self.port == "bioemu2":
            from alphafold3.model.pipeline import bioemu2_physicality
            structure = SimpleNamespace(
                chain_id=sites["label_asym_id"].as_array(str),
                res_id=sites["auth_seq_id"].as_array(int),
                atom_name=sites["label_atom_id"].as_array(str),
                atom_x=coordinates[:, 0], atom_y=coordinates[:, 1], atom_z=coordinates[:, 2])
            result = SimpleNamespace(predicted_structure=structure, metadata={})
            bioemu2_physicality.annotate([result], fold_input)
            report = result.metadata["physicality"]
            (output / f"{fold_input.name}_physicality.json").write_text(json.dumps(report, indent=2))
        for suffix in ("confidences", "summary_confidences"):
            src = destination.with_name(f"{destination.stem}_{suffix}.json")
            dst = output / f"{fold_input.name}_{suffix}.json"
            if suffix == "confidences":
                confidence["token_chain_ids"] = [chain_ids[c] for c in confidence["token_chain_ids"]]
                if self.port not in {"af2", "bioemu2"}:
                    confidence["token_res_ids"] = _authored_token_residue_ids(
                        fold_input, confidence["token_chain_ids"], confidence["token_res_ids"])
                if self.port != "bioemu2":
                    confidence["atom_plddts"] = sites["B_iso_or_equiv"].as_array(float).tolist()
                confidence["atom_chain_ids"] = sites["label_asym_id"].as_array(str).tolist()
                src.write_text(json.dumps(confidence))
            else:
                summary = json.loads(src.read_text())
                if "chain_ids" in summary:
                    summary["chain_ids"] = [chain_ids[c] for c in summary["chain_ids"]]
                has_confidence = model_registry.get(self.model).has_confidence
                summary.update(aggregate_confidences(confidence, has_confidence=has_confidence))
                if not has_confidence:
                    for key in ("chain_pair_pae_min", "chain_pair_iptm", "chain_ptm", "chain_iptm"):
                        summary[key] = None
                src.write_text(json.dumps(summary))
            src.rename(dst)
        if not save_full_outputs:
            (output / f"{fold_input.name}_confidences.json").unlink()

    def fold(self, cif: str | Path, output_dir: str | Path, *, seed: int | None = None,
             save_full_outputs: bool = True, max_template_date: date = date(2021, 9, 30),
             data_pipeline_config=None) -> None:
        """Fold a JSON or CIF request, optionally resolving requested searches first."""
        output = Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        source = Path(cif)
        if source.suffix.lower() == '.json':
            fold_input = Input.from_json(source.read_text(), json_path=source)
            if seed is not None:
                import dataclasses
                fold_input = dataclasses.replace(fold_input, rng_seeds=(seed,))
        else:
            fold_input = annotated_cif_to_input(source, model=self.model,
                rng_seeds=(seed,) if seed is not None else None,
                prepared_path=output / "prepared_input.cif", max_template_date=max_template_date)
        if data_pipeline_config is not None:
            from alphafold3.data.pipeline import DataPipeline
            fold_input = DataPipeline(data_pipeline_config).process(fold_input)
        self.predict(fold_input, output, save_full_outputs=save_full_outputs)

    def close(self) -> None:
        """Release the resident GPU process and its private request directory."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.log.close()
        self._temporary.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
