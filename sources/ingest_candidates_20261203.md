# Corpus expansion candidates (2026-12-03)

Status: proposed, not ingested. Every arXiv id below was checked against the arXiv API on
2026-12-03 (title and first author match). None is in `sources/registry.jsonl` yet.

## Selection criteria

A paper is listed if it meets at least one of these:

- **Q (QA set):** a question in `eval/qa_set.jsonl` names it as an expected source and the corpus lacks it.
- **F (foundational):** a seminal result that textbooks and reviews build on (codes, thresholds, fault tolerance, no-go theorems).
- **T (tool provenance):** the paper behind a decoder or simulator that ChatQEC's tools wrap and the paper cites, so the model can cite the method it just ran.
- **E (experiment):** a landmark hardware demonstration, 2021 to 2025.
- **A (architecture):** a widely cited resource estimate or architecture that users ask about.

Current corpus: 41 arXiv papers (see `sources/INGESTED.md`). These 45 would bring it to 86.

## Tier 1: QA-set gaps (2)

| arXiv | Title | First author | Year | Why |
|---|---|---|---|---|
| 2009.07851 | The XZZX Surface Code | Bonilla Ataides | 2020 | Q (cmp-009), F |
| 1904.09474 | Repetition Cat Qubits for Fault-Tolerant Quantum Computation | Guillaud | 2019 | Q (rcn-005) |

rcn-003 ("Quantinuum [[k+4,k,4]] color codes, 2024") expects an `arxiv:2404*` id, but no matching
paper was found. Please check this QA item: 2404.02280 (Microsoft/Quantinuum logical qubits) and
2409.04628 (tesseract code on H2) are the closest.

## Tier 2: foundational (14)

| arXiv | Title | First author | Year | Why |
|---|---|---|---|---|
| quant-ph/9807006 | The Heisenberg Representation of Quantum Computers | Gottesman | 1998 | F (Gottesman-Knill) |
| quant-ph/0410199 | Quantum Computing with Very Noisy Devices | Knill | 2004 | F |
| quant-ph/0610082 | Fault-tolerant quantum computation with high threshold in two dimensions | Raussendorf | 2006 | F |
| quant-ph/0703143 | Topological fault-tolerance in cluster state quantum computation | Raussendorf | 2007 | F |
| 0810.1983 | A no-go theorem for a 2D self-correcting quantum memory based on stabilizer codes | Bravyi | 2008 | F |
| 0811.4262 | Restrictions on Transversal Encoded Quantum Gate Sets | Eastin | 2008 | F (Eastin-Knill) |
| 0903.0566 | Quantum LDPC codes with positive rate and minimum distance proportional to n^{1/2} | Tillich | 2009 | F (hypergraph product) |
| 0909.5200 | Tradeoffs for reliable quantum information storage in 2D systems | Bravyi | 2009 | F (BPT bound) |
| 1009.3686 | Quantum computing with nearest neighbor interactions and error rates over 1% | Wang | 2010 | F (surface code threshold) |
| 1111.4022 | Surface code quantum computing by lattice surgery | Horsman | 2011 | F |
| 1404.5504 | Single-shot fault-tolerant quantum error correction | Bombin | 2014 | F |
| 1705.02329 | Quantum error correction with only two extra qubits | Chao | 2017 | F (flag qubits) |
| 1708.02246 | Flag fault-tolerant error correction with arbitrary distance codes | Chamberland | 2017 | F |
| 1708.08474 | Ultrahigh Error Threshold for Surface Codes with Biased Noise | Tuckett | 2017 | F |

## Tier 3: decoders and simulators behind ChatQEC's tools (10)

| arXiv | Title | First author | Year | Why |
|---|---|---|---|---|
| 1307.1740 | Minimum weight perfect matching of fault-tolerant topological QEC in average O(1) parallel time | Fowler | 2013 | T (MWPM) |
| 1709.06218 | Almost-linear time decoding algorithm for topological codes | Delfosse | 2017 | T (union-find) |
| 1904.02703 | Degenerate Quantum LDPC Codes With Good Finite Length Performance | Panteleev | 2019 | T (BP+OSD) |
| 2005.07016 | Decoding Across the Quantum LDPC Code Landscape | Roffe | 2020 | T (BP+OSD, ldpc) |
| 2103.02202 | Stim: a fast stabilizer circuit simulator | Gidney | 2021 | T |
| 2105.13082 | PyMatching: A Python package for decoding quantum codes with MWPM | Higgott | 2021 | T |
| 2303.15933 | Sparse Blossom: correcting a million errors per core second with MWPM | Higgott | 2023 | T (PyMatching 2) |
| 2310.05900 | Learning to Decode the Surface Code with a Recurrent, Transformer-Based Neural Network | Bausch | 2023 | T-adjacent (AlphaQubit) |
| 2503.10988 | Tesseract: A Search-Based Decoder for Quantum Error Correction | Aghababaie Beni | 2025 | T |
| 2506.01779 | Improved belief propagation is sufficient for real-time decoding of quantum memory | Müller | 2025 | T (Relay-BP) |

## Tier 4: codes and architectures (12)

| arXiv | Title | First author | Year | Why |
|---|---|---|---|---|
| 1312.2017 | Dynamically protected cat-qubits: a new paradigm for universal quantum computation | Mirrahimi | 2013 | F (cat qubits) |
| 1612.07330 | Roads towards fault-tolerant universal quantum computation | Campbell | 2016 | F (review) |
| 1709.02318 | Lattice Surgery with a Twist: Simplifying Clifford Gates of Surface Codes | Litinski | 2017 | A |
| 1905.09749 | How to factor 2048 bit RSA integers in 8 hours using 20 million noisy qubits | Gidney | 2019 | A |
| 2012.04108 | Building a fault-tolerant quantum computer using concatenated cat codes | Chamberland | 2020 | A |
| 2103.06309 | Quantum Low-Density Parity-Check Codes | Breuckmann | 2021 | F (review) |
| 2108.10457 | A Fault-Tolerant Honeycomb Memory | Gidney | 2021 | F (Floquet) |
| 2202.13641 | Quantum Tanner codes | Leverrier | 2022 | F |
| 2211.07629 | Assessing requirements to scale to practical quantum advantage | Beverland | 2022 | A |
| 2308.08648 | Constant-Overhead Fault-Tolerant Quantum Computation with Reconfigurable Atom Arrays | Xu | 2023 | A |
| 2312.04522 | Yoked surface codes | Gidney | 2023 | A |
| 2505.15917 | How to factor 2048 bit RSA integers with less than a million noisy qubits | Gidney | 2025 | A |

## Tier 5: landmark experiments (7)

| arXiv | Title | First author | Year | Why |
|---|---|---|---|---|
| 2102.06132 | Exponential suppression of bit or phase flip errors with repetitive error correction | Chen (Google) | 2021 | E |
| 2404.02280 | Demonstration of logical qubits and repeated error correction with better-than-physical error rates | Paetznick | 2024 | E |
| 2409.13025 | Hardware-efficient quantum error correction via concatenated bosonic qubits | Putterman (AWS) | 2024 | E |
| 2412.14256 | Scaling and logic in the color code on a superconducting quantum processor | Lacroix (Google) | 2024 | E |
| 2412.14360 | Demonstrating dynamic surface codes | Eickbusch (Google) | 2024 | E |
| 2506.20661 | Architectural mechanisms of a universal fault-tolerant quantum computer | Bluvstein | 2025 | E |
| 2409.04628 | Demonstration of quantum computation and error correction with a tesseract code | (Quantinuum) | 2024 | E, maybe Q (rcn-003) |

## Still needs a hand-written canonical page (not papers)

- `canonical:noise-model` (math-007)
- `canonical:gate-synthesis` (math-009)

## Ingest plan (after approval)

1. `chatqec ingest --arxiv <id> --full-text` per paper (figures are described by the local
   vision model on GPU 0, so Muse is stopped while this runs), then `chatqec embed --all-pending`.
2. Gemini embedding cost for about 45 papers: under $1.
3. `uv run python scripts/make_sources_list.py` to refresh `sources/INGESTED.md`.
4. The paper's corpus numbers (135 sources, 3,266 chunks, 41 arXiv) and the evaluation were run on
   the current snapshot: either keep them with a snapshot note or rerun.
