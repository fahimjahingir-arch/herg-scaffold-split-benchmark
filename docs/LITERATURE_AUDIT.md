# Literature audit, and what it does to the novelty claim

Conducted 2026-12-16 before any new outcome evaluation, as the research protocol requires.

**Verification status is recorded per source and is not uniform.** Most entries below were read
at abstract or search-snippet level in this session; a few were not reachable. Nothing here is
cited as having been read in full unless it says so. Where a number appears, it is the number
the source reports, not a number reproduced here.

| status | meaning |
|---|---|
| `metadata` | title, venue, DOI and headline claim seen; full methods **not** inspected |
| `snippet` | a specific quoted claim seen in a search result; surrounding methods not inspected |
| `unverified` | identified by reference only; not retrieved in this session |

## 1. The dataset and endpoint

| source | DOI / URL | claim relied on | status |
|---|---|---|---|
| Karim A. et al., *CardioTox net*, J Cheminform 13, 60 (2021) | [10.1186/s13321-021-00541-z](https://doi.org/10.1186/s13321-021-00541-z) | Origin of the `hERG_Karim` set; deep-learning meta-feature ensemble; reports MCC 0.599 / 0.452 / 0.220 and accuracy 0.810 / 0.755 / 0.746 on three external test sets; training data pooled from BindingDB, ChEMBL and literature | `snippet` |
| Therapeutics Data Commons | [tdcommons.ai](https://tdcommons.ai/) | Distribution channel for `hERG_Karim`; the file this repository checksums | `metadata` |
| RDKit | [rdkit.org/docs](https://www.rdkit.org/docs/) | `MolToSmiles` defaults to `isomericSmiles=True`; Murcko scaffold API | verified **empirically in this repository** (see `docs/AUDIT_M5.md` §3) |

**Consequence for this work.** Karim's own evaluation is on external test sets of its own
construction; this repository's splits are internal re-partitions of the training corpus. The
two are not comparable, and no claim here may be phrased as beating CardioTox net.

## 2. Quantum-chemical and electronic descriptors for hERG

| source | URL | claim | status |
|---|---|---|---|
| 3D-QSAR with quantum-mechanical ESP descriptors + ANN for hERG blockers (2023) | [PMC10675541](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10675541/) | QM electrostatic-potential descriptors feeding a neural network; reports R² ≥ 0.98 across seven molecular subsets; depends critically on 3D structural alignment | `snippet` |
| Review table of published hERG QSARs | [PMC10076575](https://pmc.ncbi.nlm.nih.gov/articles/PMC10076575) | One entry combines molecular, topological and quantum-mechanical descriptors with a decision tree, accuracy 0.76-0.80 on 339 compounds, no applicability-domain or Y-randomisation check | `snippet` |
| ToxTree: descriptor-based ML for hERG and Nav1.5 | [arXiv 2112.13467](https://arxiv.org/pdf/2112.13467) | Descriptor-based models for cardiotoxicity liability | `metadata` |
| Fingerprint-selection study for hERG | [PMC7321128](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7321128/) | Rational fingerprint selection matters for hERG blocker prediction | `metadata` |

**Finding: QM descriptors for hERG are not new.** They exist in small-set 3D-QSAR work with
high *training* fit and alignment dependence, and in at least one mixed-descriptor decision-tree
study of 339 compounds without applicability-domain checks. I found **no** large-N hERG study
that ablates QM descriptors against strong classical baselines under a group-disjoint split with
uncertainty. That gap, not "QM for hERG", is the only defensible framing.

## 3. Semiempirical QM (GFN2-xTB) as a feature source

| source | URL | claim | status |
|---|---|---|---|
| Bannwarth, Ehlert, Grimme, GFN2-xTB | [10.1021/acs.jctc.8b01176](https://doi.org/10.1021/acs.jctc.8b01176) | The method itself | `unverified` (cited from the brief; not retrieved this session) |
| xTB documentation | [xtb-docs.readthedocs.io](https://xtb-docs.readthedocs.io/) | Invocation, convergence and output format | `unverified` - must be read before the parser is trusted |
| Quantum-enhanced multi-task ADMET (2025 preprint) | [arXiv 2509.04601](https://arxiv.org/pdf/2509.04601) | Adds GFN2-xTB descriptors to 2D and physicochemical features for multitask ADMET | `snippet`; **no ablation numbers seen** |
| QM properties for toxicity/lipophilicity, RSC (2025) | [d5dd00411j](https://pubs.rsc.org/en/content/articlepdf/2025/dd/d5dd00411j) | QM properties provide "some predictive value" on TDC LD50 and MoleculeNet | `snippet` |
| Deep-learning-predicted QM descriptors augmenting GCNNs | [PubMed 35758421](https://pubmed.ncbi.nlm.nih.gov/35758421/) | Reports improvement over non-augmented GCNN, pronounced for P-gp efflux; QM source method not identified in the snippet | `snippet` |

**Finding: no controlled ablation showing a clear gain from xTB features was located.** The
preprints that use them do not isolate their contribution. This is the strongest argument that a
*careful negative or null result* here would be worth reporting - and equally, that a positive
result would need the size- and dimension-matched controls the protocol specifies.

## 4. Splits, distribution shift and whether scaffold splits are hard enough

| source | URL | claim | status |
|---|---|---|---|
| *Scaffold Splits Overestimate Virtual Screening Performance* | [arXiv 2406.00873](https://arxiv.org/pdf/2406.00873) | Different scaffolds are often similar, giving unrealistically high train-test similarity; UMAP splits are substantially harder | `snippet` |
| *Reliable evaluation for small molecule machine learning* | [arXiv 2612.01328](https://arxiv.org/pdf/2612.01328) | For many datasets, scaffold and UMAP splits are **not** more challenging than uniform splits | `snippet` |
| Sheridan, time-split / dissimilarity-based evaluation | cited within the above survey | Splits maximising train-test dissimilarity can give **overly pessimistic** estimates | `unverified` |
| Survey of DL for molecular property prediction (2026) | [arXiv 2604.16586](https://arxiv.org/pdf/2604.16586) | Collects the above positions; the field is contested | `snippet` |
| *Beyond Scaffold Splits: Structural-Frontier Evaluation* | [arXiv 2607.10729](https://arxiv.org/pdf/2607.10729) | Proposes frontier-style evaluation revealing hidden ADMET failures | `metadata` |

**Finding: "scaffold splits overestimate" is contested, not settled**, and this repository's own
M3/M3b result (similarity and density matching do not explain the gap) sits inside that live
disagreement rather than resolving it. The honest framing is that this work contributes a
*measured decomposition on one endpoint*, not a verdict on splitting methodology.

## 5. 2D versus 3D / conformer-ensemble features

| source | URL | claim | status |
|---|---|---|---|
| *When Three-Dimensional Conformer Ensembles Improve Molecular Property Prediction Beyond Two-Dimensional Fingerprints* | [arXiv 2606.08825](https://arxiv.org/pdf/2606.08825) | Conformer features **alone** consistently underperform fingerprints; fingerprints + conformer-ensemble features were strongest on ESOL and FreeSolv under random splits; scaffold splits were substantially harder across all configurations (3 seeds) | `snippet` |
| Yang et al., *Analyzing Learned Molecular Representations* (D-MPNN) | [arXiv 1904.01561](https://arxiv.org/pdf/1904.01561) | Reference architecture for the optional M10 comparison | `metadata` |

**Finding: the 2D-vs-3D ablation question is actively being answered elsewhere**, on small
physicochemical datasets rather than a toxicity endpoint, and the published direction is that 3D
features help only in combination, not alone. Our design must therefore treat "3D/QM adds
nothing" as the live hypothesis, with the burden of proof on any improvement.

## 6. Activity cliffs and when simple models win

| source | URL | claim | status |
|---|---|---|---|
| van Tilborg, Alenicheva, Grisoni, *Exposing the Limitations of Molecular Machine Learning with Activity Cliffs*, JCIM 62(23):5938-5951 (2022) | [PMC9749029](https://pmc.ncbi.nlm.nih.gov/articles/PMC9749029) | 24 ML/DL approaches on 30 targets; **all** degrade on activity cliffs; descriptor-based ML outperforms more complex deep learning, especially on cliffs | `snippet` |
| Dablander et al., *Exploring QSAR models for activity-cliff prediction*, J Cheminform (2023) | [10.1186/s13321-023-00708-w](https://dx.doi.org/10.1186/s13321-023-00708-w) | Reports the same pattern: descriptor QSAR beats deep models on cliffy compounds | `snippet` |

**Finding: this repository's novel-tail inversion is consistent with published behaviour.** The
observation that an 11-descriptor logistic regression beats an ECFP4 random forest on the most
novel molecules is *not* a novel phenomenon - it is a known pattern in a new place, on a small
and underpowered subset (~72 molecules per seed). It must be presented that way.

## 7. Uncertainty under shift

| source | URL | claim | status |
|---|---|---|---|
| CoDrug, conformal under covariate shift | [arXiv 2310.12033](https://pdf.arxiv.org/pdf/2310.12033) | Density-ratio weighted conformal reduces coverage gap by >35% vs unadjusted, on scaffold and fingerprint splits | `snippet` |
| KMM-CP (2026) | [arXiv 2603.26415](https://arxiv.org/abs/2603.26415) | Kernel mean matching reduces coverage gap >50%; density-ratio estimation unstable with limited support overlap | `snippet` |
| Conformal prediction under label shift | [arXiv 2608.17678](https://arxiv.org/pdf/2608.17678) | Label-shift weighting; tested on solubility | `metadata` |

**Finding: conformal coverage under chemical shift is known to break**, and the corrections are
themselves fragile exactly where support overlap is poor - which is the novel tail we care
about. Any conformal result here must be reported as an empirical coverage measurement under
shift, never as a guarantee.

## 8. Novelty matrix

| element | prior art | is it new here? | defensible framing |
|---|---|---|---|
| hERG binary blockade QSAR | extensive (§1, §2) | no | replication substrate |
| QM/electronic descriptors for hERG | §2 (3D-QSAR ESP; mixed-descriptor DT) | no | not claimed |
| GFN2-xTB features for ADMET | §3, used but not ablated | partly | **the ablation is the contribution, not the features** |
| Scaffold/similarity split critique | §4, contested | no | contributes one endpoint's decomposition |
| Descriptor models beating complex models on hard/novel compounds | §6, established | no | corroboration on a new axis (novelty tail rather than cliffs) |
| Conformer-ensemble vs 2D ablation | §5, in progress elsewhere | no | aligned with, not ahead of, the field |
| **Prespecified, size- and dimension-matched QM ablation on a group-disjoint hERG split with novelty-stratified uncertainty and calibration** | not located | **plausibly yes, narrowly** | the only claim this project should make |

## 9. What this audit changes about the plan

1. **No novelty claim beyond §8's last row.** "First-ever" appears nowhere.
2. **The primary question is narrowed** to: does adding GFN2-xTB-derived descriptors to strong
   classical features change group-disjoint AUROC by at least the prespecified margin? A null
   result is the expected outcome given §3 and §5, and is publishable as such within this
   repository's own framing.
3. **The novel-tail inversion is corroboration, not discovery** (§6), and is underpowered.
4. **Any conformal or abstention work is empirical-coverage reporting only** (§7).
5. **Sources marked `unverified` must be read before the corresponding step runs** - in
   particular the xTB documentation, before any parser output is treated as physically
   meaningful.
