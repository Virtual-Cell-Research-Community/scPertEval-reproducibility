"""Pinned GenePT v2 asset shared by the Track 1 population adapters."""

from pathlib import Path

from workflows.preparation_utils import file_checksum


GENEPT_PICKLE = Path(__file__).parent / "cache/GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle."
GENEPT_SHA256 = "cd64611edab310b517cbb461295605a37821f6cd4f8ddae90ba18a2f861a6618"


def verify_population_inputs(dataset: str, seed: int, embedding_path: Path) -> None:
    if seed != 42:
        raise ValueError("The frozen training and sampling seed is 42")
    if dataset == "replogle-weissman-2022-k562-essential" and file_checksum(embedding_path) != GENEPT_SHA256:
        raise ValueError(f"Expected the pinned GenePT v2 table: {embedding_path}")
