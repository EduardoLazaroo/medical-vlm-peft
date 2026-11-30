"""Paired patient-cluster bootstrap for private ALTA retrieval ranks."""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.metrics import paired_patient_bootstrap


def _read_rank_files(paths: List[Path]):
    records = {}
    strategy = None
    split = None
    provenance = None
    protocol = None
    rank = None
    lora_scope = None
    evaluation_code = None
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        seed = data.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed in records:
            raise ValueError("Each private rank file must have a unique integer seed")
        current_scope = data.get("lora_scope", "attn")
        if strategy is None:
            strategy, split = data.get("strategy"), data.get("split")
            provenance, protocol = data.get("provenance"), data.get("training_protocol")
            rank = data.get("rank")
            lora_scope = current_scope
            evaluation_code = data.get("evaluation_code_sha256")
        if data.get("strategy") != strategy or data.get("split") != split:
            raise ValueError("Each group must use one strategy and one split")
        if data.get("rank") != rank or current_scope != lora_scope:
            raise ValueError("LoRA rank and scope must be consistent across seeds")
        if data.get("provenance") != provenance or data.get("training_protocol") != protocol:
            raise ValueError("Runs in each group must share input provenance and training protocol")
        if data.get("evaluation_code_sha256") != evaluation_code:
            raise ValueError("Runs in each group must use the same evaluation code")
        queries = {}
        for item in data.get("queries", []):
            patient, study = item.get("patient_id"), item.get("study_id")
            if not isinstance(patient, str) or not patient or not isinstance(study, str) or not study:
                raise ValueError("Every query must have patient and study identifiers")
            key = (patient, study)
            if key in queries:
                raise ValueError("Each patient-study query must be unique")
            for name in ("i2t_rank", "t2i_rank"):
                value = item.get(name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                    raise ValueError("Every query needs positive integer ranks")
            queries[key] = (item["i2t_rank"], item["t2i_rank"])
        if not queries:
            raise ValueError("Private rank files must not be empty")
        records[seed] = queries
    if (
        not isinstance(strategy, str) or split not in {"valid", "test"}
        or isinstance(rank, bool) or not isinstance(rank, int) or rank < 0
        or lora_scope not in {"attn", "attn_mlp"}
        or not isinstance(provenance, dict) or not isinstance(protocol, dict)
        or not isinstance(evaluation_code, str) or not evaluation_code
        or not all(key in provenance for key in (
            "mrm_sha256", "cxrbert_sha256", "image_index_sha256",
            "split_sha256", "training_code_sha256",
        ))
    ):
        raise ValueError("Private rank files must declare strategy, split, provenance and protocol")
    return records, strategy, split, rank, lora_scope, provenance, protocol, evaluation_code


def _protocols_match(reference_protocol: Dict, candidate_protocol: Dict, allow_strategy_lr: bool) -> bool:
    if not allow_strategy_lr:
        return reference_protocol == candidate_protocol
    lr_keys = {"lr", "blr", "min_lr"}
    ref_filtered = {k: v for k, v in reference_protocol.items() if k not in lr_keys}
    cand_filtered = {k: v for k, v in candidate_protocol.items() if k not in lr_keys}
    return ref_filtered == cand_filtered


def compare_rank_files(
    reference_paths: List[Path],
    candidate_paths: List[Path],
    margin_pp: float,
    k: int = 5,
    direction: str = "i2t",
    repetitions: int = 10000,
    seed: int = 42,
    allow_strategy_lr: bool = False,
) -> Dict[str, object]:
    """Compare matched seeds and patient-study queries; IDs are not returned."""
    if not math.isfinite(margin_pp) or margin_pp <= 0:
        raise ValueError("margin_pp must be finite and positive")
    if direction not in {"i2t", "t2i"}:
        raise ValueError("direction must be i2t or t2i")
    (
        reference, reference_strategy, reference_split, reference_rank,
        reference_scope, reference_provenance, reference_protocol, reference_evaluation,
    ) = _read_rank_files(reference_paths)
    (
        candidate, candidate_strategy, candidate_split, candidate_rank,
        candidate_scope, candidate_provenance, candidate_protocol, candidate_evaluation,
    ) = _read_rank_files(candidate_paths)
    if len(reference) < 3 or set(reference) != set(candidate):
        raise ValueError("At least three matched seeds are required")
    if reference_split != candidate_split:
        raise ValueError("Reference and candidate must use the same split")
    if reference_provenance != candidate_provenance or not _protocols_match(
        reference_protocol, candidate_protocol, allow_strategy_lr
    ):
        raise ValueError("Reference and candidate must share input provenance and training protocol")
    if reference_evaluation != candidate_evaluation:
        raise ValueError("Reference and candidate must use the same evaluation code")
    seeds = sorted(reference)
    queries = sorted(reference[seeds[0]])
    query_set = set(queries)
    for group in (reference, candidate):
        if any(set(group[run]) != query_set for run in seeds):
            raise ValueError("All runs must evaluate the same patient-study queries")
    index = 0 if direction == "i2t" else 1
    reference_ranks = np.array([[reference[s][q][index] for q in queries] for s in seeds])
    candidate_ranks = np.array([[candidate[s][q][index] for q in queries] for s in seeds])
    patients = [patient for patient, _study in queries]
    bootstrap = paired_patient_bootstrap(
        reference_ranks, candidate_ranks, patients, k=k,
        repetitions=repetitions, seed=seed,
    )
    per_seed = {
        str(s): {
            "reference_recall_pct": float(np.mean(reference_ranks[idx] <= k) * 100.0),
            "candidate_recall_pct": float(np.mean(candidate_ranks[idx] <= k) * 100.0),
            "difference_pp": float(
                (np.mean(candidate_ranks[idx] <= k) - np.mean(reference_ranks[idx] <= k)) * 100.0
            ),
        }
        for idx, s in enumerate(seeds)
    }
    return {
        "reference_strategy": reference_strategy,
        "candidate_strategy": candidate_strategy,
        "reference_rank": reference_rank,
        "candidate_rank": candidate_rank,
        "reference_lora_scope": reference_scope if reference_strategy == "visual_lora" else None,
        "candidate_lora_scope": candidate_scope if candidate_strategy == "visual_lora" else None,
        "split": reference_split,
        "direction": direction,
        "k": k,
        "margin_pp": margin_pp,
        "seeds": seeds,
        "patients": len(set(patients)),
        "queries": len(queries),
        "per_seed": per_seed,
        "bootstrap": bootstrap,
        "noninferior": (
            bootstrap["one_sided_lower_pp"] > -margin_pp if reference_split == "test" else None
        ),
        "interpretation": (
            "Patient-sampling uncertainty conditional on the supplied trained seeds; "
            "validation results are exploratory."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare matched private ALTA retrieval ranks.")
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--margin-pp", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--direction", choices=("i2t", "t2i"), default="i2t")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--allow-strategy-lr", action="store_true",
        help="Allow strategy-specific learning rates tuned on validation while enforcing all other protocol fields",
    )
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    output = args.output.expanduser().resolve()
    if output == project or project in output.parents:
        parser.error("Choose an output file outside the repository")
    result = compare_rank_files(
        args.reference, args.candidate, args.margin_pp, args.k,
        args.direction, args.repetitions, args.bootstrap_seed,
        allow_strategy_lr=args.allow_strategy_lr,
    )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
