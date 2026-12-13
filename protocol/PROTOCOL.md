# ARPM — pre-registered experimental protocol

Version 1.0 — frozen 24 Nov 2026, before any full training or test-set evaluation run.
Any later change is listed in the **Amendments** section with its date and reason. Results from runs made under an
earlier version are reported under that version.

## 1. Hypotheses

- **H1 (headroom).** Frozen open VLMs (≤ 8B) answer image-frame relative-position questions on transformed slices near
  chance. Their visual tokens nonetheless contain enough localization information for a linear probe to answer the
  same questions far above chance.
- **H2 (primary).** On the held-out generalization splits, ARPM (frozen backbone + ~20 M-parameter module)
  outperforms a parameter-matched LoRA (r = 8, ~20 M parameters) trained on identical data. The splits are: held-out
  structure pairs, held-out paraphrases + held-out orientation statements, held-out synonyms, mirrored anatomy, and
  MRI transfer.
- **H3 (mechanism).** The exact D4 frame operator matters. ARPM beats (a) ARPM with a learned MLP frame map,
  (b) a GeoReader-style implicit evidence variant without explicit geometry, and (c) random-coordinate evidence.
  Oracle-coordinate evidence bounds ARPM from above.
- **H4 (preservation).** ARPM leaves the backbone's answers unchanged on inputs that are not spatial queries. It
  achieves this by construction: the gate goes to zero when the frame slot predicts "none", and the backbone weights
  are untouched. LoRA does change them; this is measured as the change in accuracy on SLAKE/VQA-RAD closed questions.

## 2. Data

- **TotalSeg-RP (built by us).**
  - Source: TotalSegmentator v2 CT (Zenodo 10047292, CC BY 4.0). We use the 698 subjects whose study type contains
    abdomen, thorax or polytrauma.
  - Slices: axial slices every 6 mm plus 4 coronal slices per subject, shown in radiological display, 512 px, soft
    tissue window. Label maps use MIRP structure ids (vertebrae and ribs grouped).
  - Split: the official TotalSegmentator subject split (train → train, val → dev, test → test). No subject appears in
    more than one split.
  - Orientation check: on every built slice, the liver lies on screen-left of the spleen and the stomach anterior to
    the vertebrae.
- **Items** (`arpm/qa.py`, `arpm/data.py`, deterministic seeds).
  - A pair (A, B) is eligible only if both structures have a single connected component of at least 150 px.
  - Displacement margin: at least 12 px on the queried axis.
  - Labels: balanced yes/no. Answer format: 50 % "0/1", 50 % "Yes/No".
  - Every displayed slice carries a random D4 transform g. Image-frame questions are posed in display coordinates.
    Patient-frame questions include a natural-language statement of g, and the truth is computed as R(g)⁻¹ Δ.
  - Mirrored anatomy (a situs-inversus-like simulation): the slice is mirrored *before* the declared display
    transform, and only structures whose names carry no side are used.

| set | n | definition |
|---|---|---|
| train | 16 000 | train subjects; pairs not held out; training templates and orientation statements; 10 % presence questions |
| dev | 1 200 | dev subjects; used only for checkpoint sanity checks and hyper-parameters fixed below |
| test_id | 3 000 | test subjects; training templates |
| test_pair | 1 500 | test subjects; only the 15 % of structure pairs held out by name hash (never seen in training) |
| test_para | 1 500 | test subjects; held-out paraphrase templates (incl. argument-swapped phrasings) + held-out orientation statements |
| test_syn | 1 000 | test subjects; held-out lexical synonyms of structure names |
| test_mirror | 1 000 | test subjects; mirrored anatomy, patient frame |
| test_presence | 600 | test subjects; presence questions (frame "none") |
| test_d4_img / test_d4_pat | 1 200 each | 150 groups × 8 display transforms of the same slice, pair, relation and template (image frame: label is equivariant; patient frame: label is invariant) |
| test_mri | 1 500 | TotalSegmentator-MRI (Zenodo 11367005), all subjects (never used in training) |
| MIRP RQ1, RQ2-dots | official | MIRP benchmark (AMOS/BTCV slices), official one-shot prompt, unchanged |

Set fingerprints (md5 of key/pair/relation/transform/label/prompt) are logged by every run and must match across runs.

## 3. Methods compared (one frozen backbone at a time)

1. **Zero-shot, orientation-in-prompt.** The frozen backbone gets the same prompt, which already states the requested
   frame and declared orientation in text. This is the "orientation-in-prompt text baseline" demanded in the novelty
   audit.
2. **Text-coordinate prompting (oracle).** Ground-truth centroids of A and B are given as text percentages; this is an
   upper bound on what coordinates as text can do.
3. **LoRA r = 8.** Parameter-matched (~20.2 M on 7B; all LLM attention and MLP projections). Same training items,
   steps and batch size as ARPM.
4. **LoRA r = 32.** 4× the parameter budget; one seed.
5. **LoRA + localization text (r = 8).** For each training item we add an extra item asking for the centroid of A as
   text. This gives LoRA the same mask-derived supervision that ARPM gets.
6. **Detector + rules agent.** A 2D U-Net trained on the same training slices; rule parser over the training
   templates; the frozen VLM as fallback JSON parser; deterministic geometry. Parse failures count as wrong.
7. **ARPM** (`variant=arpm`), plus controls: `mlp_frame`, `implicit`, `random`, `oracle`.

Fixed hyper-parameters (no test-set tuning):
- ARPM: d = 512, 4 evidence tokens, read-out layers lv = 0 / lq = 16, lr 2e-4, batch 8, one epoch over 16 k items,
  cosine schedule with warm-up, gate initialised at 0.1.
- LoRA: lr 1e-4, batch 8, one epoch, α = 2r, dropout 0.05.

Seeds: three seeds (0, 1, 2) for ARPM and LoRA r = 8 on the primary backbone (Qwen2.5-VL-7B); one seed otherwise.

## 4. Backbones

- Primary: Qwen2.5-VL-7B-Instruct.
- Secondary: Lingshu-7B (medical) and InternVL3.5-8B (non-Qwen). Qwen3-VL-8B is evaluated zero-shot only.
- All run in fp16 on 2×T4 with a fixed 16×16 visual-token grid.

## 5. Metrics and statistics

- Accuracy, scored as P(yes) > 0.5 from the first answer-token logits restricted to the format's two tokens. MIRP is
  additionally scored with its own official answer parsing applied to generated text in the zero-shot runs.
- Secondary metrics:
  - conflict-subset accuracy: items where the truth differs from the canonical-anatomy answer;
  - D4 consistency: the fraction of slice/pair groups answered consistently across transforms;
  - parse/grounding diagnostics.
- 95 % Wilson intervals. Paired comparisons on identical items use an exact McNemar test. Effect sizes come with a
  10 000-sample paired bootstrap 95 % CI (items resampled by subject cluster).
- Three-seed results report the mean ± s.d. Significance is tested on the per-item majority vote and with each seed
  separately.
- Holm correction across the five primary generalization splits for H2.

## 6. Decision rules

- **Gate (H1).** PROCEED if zero-shot accuracy on the image-frame items of test_id is ≤ 65 % for the primary backbone
  *and* the probe's centroid relation accuracy (best layer) is ≥ 85 %. Otherwise pivot to a diagnosis paper.
- **H2 supported** if ARPM > LoRA r = 8 (Holm-adjusted p < 0.05, mean over seeds) on at least 3 of the 5 generalization
  splits, *and* ARPM is not worse by more than 2 pp on test_id.
- **Kill.** If parameter-matched LoRA reaches ARPM ± 2 pp on every generalization split, or the zero-shot
  orientation-in-prompt baseline is within 5 pp of ARPM, the method claim is dropped. The paper is then reframed as a
  benchmark/diagnosis study and the outcome is reported as is.
- The comparison against the agent is reported as is. The agent is a reference pipeline with an external segmenter,
  not a frozen-VLM method; no win over it is claimed unless observed.

## Gate outcome (recorded 25 Nov 2026, 08:15 +06, before any ARPM/LoRA test-set result was inspected)
- Criterion 1 (zero-shot image-frame accuracy on test_id ≤ 65%, Qwen2.5-VL-7B): **MET**. 50.6% (n = 1,582; AUC 0.503).
- Criterion 2 (linear-probe centroid relation accuracy ≥ 85%, best layer): **NOT MET**. 67.2% image frame / 65.7%
  patient frame at LLM layer 0. Layers 8/16/24: 64.5/64.0/60.3%. mIoU 0.107; median centroid error 0.164
  (n = 600 + 600 items from 1,200 train / 600 test slices; the first attempt with 3,000 slices exhausted host RAM).
- Deviation: the ARPM seed-0/1 runs and the LoRA r8 seed-0 training run were launched before the probe finished, to use
  free GPU slots. No result from them had been inspected when this outcome was recorded.

## Amendments

### v1.1 (25 Nov 2026, ~08:40 +06; approved by the author; written before any ARPM/LoRA result was inspected)
**Reason.** The v1.0 gate probe was underpowered as a test of information presence:
- a single linear layer trained for ~300 optimizer steps on 1,200 slices;
- centroids computed as a probability-weighted mean over all 256 tokens, which biases diffuse predictions toward
  the image centre.

A failure of that probe is not evidence that the frozen visual tokens lack localization information.

**Changes.**
1. The v1.0 gate result stands as recorded and is reported in the paper as a failed pre-registered criterion.
2. One additional, fully specified diagnostic probe (probe v2) is added. It does not change any other experiment:
   - same backbone (Qwen2.5-VL-7B), frozen;
   - LLM layers 0 and 8 (layer 0 was the best v1.0 layer; layer 8 is the nearest deeper layer tested);
   - 2,400 train / 600 test slices, from the same subject splits and generator as v1.0;
   - two probe heads per layer:
     - (a) the v1.0 linear head, trained 4,000 steps;
     - (b) a per-token MLP (3584→512→GELU→K) followed by one 3×3 convolution over the 16×16 grid, trained 4,000
       steps (AdamW lr 1e-3, batch 32, BCE with pos_weight 3 on area fraction > 0.3);
   - three readouts for every head:
     - (i) soft whole-grid centroid (the v1.0 readout);
     - (ii) centroid over tokens with p > 0.5, falling back to the argmax token when none exceeds 0.5;
     - (iii) argmax token.
   - The probe v2 criterion is the same threshold, ≥ 85% image-frame relation accuracy, and is reported for every
     head × readout cell. The best cell is reported, alongside the full table, as an upper estimate of
     linearly/locally decodable information.
3. The gate is no longer a stop rule. Whether the module claim stands is decided only by the unchanged v1.0 H2 rule
   and kill rules (section 6). If H2 is not supported, the paper is reframed as a benchmark/diagnosis study as
   pre-registered.
4. The paper's limitations section discloses this amendment, its timing, and that the ARPM s0/s1 and LoRA r8 s0
   runs were launched before the v1.0 probe result.

### Probe v2 outcome (recorded 25 Nov 2026, 09:25 +06; still before any ARPM/LoRA result was inspected)
- Best cell: layer 0, MLP+conv head, soft readout. Image frame **78.3%**, patient frame 75.3% (n = 600 + 600);
  mIoU 0.178; median centroid error 0.097.
- Best linear cell: layer 8, soft readout, 73.2% image frame.
- Thresholded and argmax readouts did not beat the soft readout for the trained heads.
- The ≥ 85% criterion is **NOT MET** by probe v2 either. Final training loss ≈ 0.007 against test mIoU 0.18 →
  the heads overfit 2,400 slices.
- Interpretation, fixed now: a substantial part of the relational information (+28 pp above zero-shot) is decodable
  from frozen visual tokens with a small head. Recovery is not near-complete at this data scale. Per v1.1, this does
  not stop the study; H2 and its kill rules decide the method claim, and both probe results are reported.

### Decision-rule outcome (recorded 25 Nov 2026, 15:20 +06)
- ARPM (3 seeds) vs the zero-shot orientation-in-prompt baseline on identical items (mean ARPM accuracy − zero-shot):
  - test_id +1.4 pp;
  - generalization splits: pair +1.8, para +0.4, syn +1.9, mirror +0.5, MRI −0.8.
- **Kill rule triggered**: the zero-shot baseline is within 5 pp of ARPM on test_id and on all five generalization
  splits. Per section 6 the method claim is dropped. The paper is reframed as a benchmark/diagnosis study, and ARPM
  is reported as a pre-registered negative result.
- Diagnostics recorded with the outcome:
  - LM loss ≈ ln 2 throughout; gate 0.100 → 0.104–0.109.
  - Frame/orientation slots ≈ perfect.
  - Grounding dice loss ≈ 0.52–0.55.
  - Rule answers from ARPM's own predicted centroids: 55.9 / 64.8% (s0/s1, test_id).
  - Oracle coordinates as text: 55.2%.
- H2 (ARPM vs LoRA) will still be computed and reported once the LoRA evaluations finish.

## Part II: ARPM v2 (declared post-hoc method iteration; recorded 1 Dec 2026, 13:40 +06, before any v2 code or result)

**Motivation.** These come from v1 diagnostics only, not from any test-set tuning of v2:
- v1 fails: 52.4% on test_id; the kill rule was met.
- Its frame/orientation reader is perfect, and rule answers from TRUE centroids are 100%.
- Two bottlenecks: (i) weak grounding from LLM-layer visual tokens (56–65% relation accuracy from predicted centroids);
  (ii) the frozen LLM cannot turn injected geometry into answers (ARPM-oracle 68.9%; oracle coordinates as text 55.2%).

**v2 architecture.** The backbone stays frozen.
- (a) A dense, query-conditioned grounding branch on frozen *vision-encoder* patch features (32×32 grid, multi-layer),
  trained with TotalSegmentator masks.
- (b) The v1 LLM-state parser (entities, relation, frame, declared orientation).
- (c) The exact D4 frame operator and a differentiable sign reasoner → module verdict p_m.
- (d) Learned late fusion of p_m with the frozen LLM's answer probability, with a fixed vocabulary of answer tokens.
- ARPM v1 (token injection) becomes an ablation.

**Development hygiene.**
- All v2 design choices are made on `dev` (32 TotalSegmentator subjects) only. The test splits already used for v1 are
  not consulted during v2 development.
- Final v2 evaluation happens ONCE, after the design is frozen and committed, on:
  - (1) MIRP RQ1/RQ2 (external: AMOS/BTCV sources);
  - (2) TotalSeg-RP-New, a new test set from TotalSegmentator subjects never used before (not in the 698 selected
    subjects);
  - (3) the v1 test splits, reported separately and flagged as previously used for v1.

**Stage A go/no-go (grounding feasibility).** On dev, the relation accuracy from v2-predicted centroids with the TRUE
parse must be ≥ 85% (image and patient frames pooled). Otherwise v2 is abandoned and reported to the author as not
viable.

**Stage B go/no-go (full v2).** On dev, the full v2 must exceed the LoRA r8 mean (seeds 0–2) on ≥ 3 of the 5
generalization-style dev analyses:
- held-out pairs, held-out paraphrases, synonyms, mirrored, D4 patient-frame consistency;
- each computed on dev-subject items generated with the same generators.

Otherwise v2 is not taken to the test sets.

### Stage A outcome (recorded 1 Dec 2026, 19:20 +06)
- GroundHead: 4.16 M parameters, ViT layers 7/15/23/31, 6,000 steps (bs 16, D4 augmentation); dev mIoU 0.353.
  The layout checks passed on the 7B model (r = 0.99999 vs 0.89 transposed; merger reproduction diff 0).
- Relation accuracy on dev_id from predicted centroids with the true parse (pooled; n = 1,200):
  soft 86.3%, thresholded 85.5%, argmax 83.8%. Median centroid error 0.022–0.029.
- Note: the readout was not fixed in the go/no-go rule. The v2 module uses a smooth threshold (closest to "thresholded",
  85.5%), which is reported as the primary readout. The criterion is met by soft and thresholded and missed by argmax,
  so it is a marginal pass.
- Other dev analyses (thresholded): held-out pairs 87.5, mirrored 96.0, D4-image 85.3, D4-patient 85.3.
- For reference, v1 grounding (LLM-layer tokens) gave median centroid error 0.15–0.17 and 56–65% relation accuracy
  (test_id).
- **Decision: proceed to Stage B** (already launched automatically, dev-only).

### Part II amendment v2.1 (recorded 1 Dec 2026, 20:30 +06, BEFORE any Stage B result exists)
- **Applicability gate.** A plug-in module must leave non-spatial questions unchanged.
  - The relation head gains a "none" class. final = p_none · zs + (1 − p_none) · fused.
  - The "none" class is trained with closed yes/no questions from the TRAIN splits of SLAKE (English) and VQA-RAD.
    Questions with spatial wording (left/right/above/below/superior/inferior/anterior/posterior/upper/lower/top/bottom)
    are excluded. Two such items are added per step; their loss is parser cross-entropy only (weight 0.5).
  - The SLAKE/VQA-RAD TEST splits remain the preservation evaluation.
- **Stage B criterion unchanged.** It is evaluated on the Stage B s0 run (no gate), on dev only.
- **If Stage B passes**, the final model is Stage B design + gate, trained with 3 seeds (0–2) on identical training
  items. The frozen-design git hash is passed as freeze=…, and each seed is evaluated once (final=1) on:
  - v1 test splits (flagged as previously used): test_id, pair, para, syn, mirror, presence, d4_img, d4_pat, MRI;
  - TotalSeg-RP-New: 530 TotalSegmentator subjects never used, from unseen study types (neck, head/neck angiography,
    pelvis, cardiac, spine, whole-body angiography). Sets: new_id 3,000, new_para 1,500, new_syn 1,500,
    new_mirror 1,000, new_d4_img and new_d4_pat 150×8, seeds 5001–5009;
  - MIRP RQ1 and RQ2-dots;
  - SLAKE / VQA-RAD closed test questions, and the laterality flip test.
- **Primary final comparison:** v2 vs LoRA r8 (3 seeds) on TotalSeg-RP-New and MIRP. This requires final evaluations
  of the existing LoRA adapters on the same new sets.
- **Statistics:** paired McNemar per seed plus cluster bootstrap over subjects, Holm-corrected across the primary sets.
- TotalSeg-RP-New built 1 Dec 2026, 20:40 +06 (private Kaggle kernel): 530 subjects, 0 failures,
  21,336 slices; new_id covers 474 subjects (axial 2,751 / coronal 249; image 1,565 / patient 1,435; 50% positive).
  Item fingerprints: new_id 9558778c1d, new_para 4f38c3157e, new_syn 5d04478a1f, new_mirror 7b08fed242,
  new_d4_img 9e165d701b, new_d4_pat 9030c86976. No model has been evaluated on these sets.

### Stage B outcome (recorded 1 Dec 2026, 23:05 +06)
- ARPM v2 s0 (no gate), 14.46 M trainable parameters, 2,000 steps. Dev accuracy, final output (LoRA r8 3-seed mean in
  brackets):
  - Criteria: held-out pairs 87.2 (73.4) WIN; paraphrases 64.3 (71.9) loss; synonyms 86.2 (72.8) WIN;
    mirrored 94.8 (72.9) WIN; D4-patient 88.0 (91.1) loss.
  - Other analyses: dev_id 84.8 (72.1); D4-image 83.5 (59.5).
- **Criterion met (3 of 5): proceed to the final evaluation.**
- Diagnostics:
  - Paraphrase failures come from the parser. Relation parse accuracy is 58.3% on held-out templates vs 100% on
    training templates. With the ground-truth parse the same model scores 87.7% on dev_para.
  - Fusion weights stayed near the init (zs 0.17, module 0.93).
- **No further design change.** The design is frozen as Stage B + the v2.1 applicability gate. Paraphrase robustness is
  reported as a limitation. Any paraphrase-augmentation experiment would be exploratory, run after the final
  evaluation, and applied to v2 AND LoRA alike.

### Final-run plan (fixed now)
- Seeds 0, 1, 2. Each seed runs its own Stage A (seed s) and then joint training with gate (seed s). Stage A s0 is the
  existing run.
- Each final job evaluates once, in this order: new_id, new_para, new_syn, new_mirror, new_d4_img, new_d4_pat,
  mirp_RQ1, mirp_RQ2dots, slake_yn, vqarad_yn, lat_orig, lat_flip, test_id, test_pair, test_para, test_syn,
  test_mirror, test_presence, test_d4_img, test_d4_pat, test_mri.

### Correction (2 Dec 2026, 05:35 +06): fresh-set fingerprints
The fingerprints recorded on 1 Dec were computed from ct_meta.jsonl in raw file order. SliceStore, which every job
uses, sorts slices by key before items are generated, so the jobs' items are the key-sorted ones:
new_id db97ce17fb, new_para 25023856fa, new_syn cc1fd088f7, new_mirror 78233cc13d, new_d4_img bbf327731f, new_d4_pat 1f6f70d267.
All four baseline jobs (LoRA s0–s2, zero-shot) logged new_id = db97ce17fb, so every method sees
identical items. No item or set definition changed; only the recorded hash was wrong.

### Backbone generality (declared 2 Dec 2026, 05:55 +06, before any run)
- The frozen ARPM v2 design (0503653, no change) is applied to Lingshu-7B, a medical VLM with the Qwen2.5-VL
  architecture: Stage A (seed 0), then the final job (seed 0, gate). It is compared on new_* and MIRP with zero-shot
  Lingshu and LoRA r8 Lingshu (seed 0, the same training items).
- Compute allows one seed, so this is reported as a single-seed generality result, not a primary hypothesis test.
- The segmenter+rules agent is evaluated on new_* by reusing its trained U-Net from arpm-agent-qwen25 (no retraining).

### Final analysis specification (recorded 2 Dec 2026, 08:50 +06, before any final v2 result; code: analysis/final_v2.py)
- **Primary family** (Holm, m = 7): new_id, new_para, new_syn, new_mirror, new_d4_img, new_d4_pat, mirp_RQ1.
  - Test: exact McNemar, ARPM v2 vs LoRA r8, on the per-item majority vote over seeds 0–2.
  - Also reported: per-seed-pair McNemar (unadjusted); mean ± s.d. over seeds; majority-vote difference with a
    10,000-sample cluster-bootstrap 95% CI. Clusters are subjects for TotalSeg-RP-New and the earlier test splits,
    and source scans (parsed from item ids) for MIRP.
- **Method claim (decided now):** v2 is significantly better than LoRA (Holm p < 0.05, positive difference) on at
  least 4 of the 7 primary sets, AND on new_id. Otherwise the paper reports v2 as comparable, not superior, and says so.
- **Secondary:**
  - D4 consistency;
  - preservation on SLAKE / VQA-RAD: v2 vs zero-shot, with the CI of the difference reported (no formal
    non-inferiority margin was pre-specified);
  - laterality flip test, MIRP RQ2-dots, earlier test splits (flagged as previously used), Lingshu (single seed).

### FINAL OUTCOME (recorded 2 Dec 2026, 15:05 +06; analysis/final_v2.py as committed in 36d1ddc, unchanged)
- Integrity:
  - three seeds, 21 sets each, 0 failures;
  - frozen design 0503653 logged by every run;
  - fresh-set fingerprints identical to the corrected record in all v2 and baseline runs.
- Primary family, ARPM v2 (mean ± s.d.) vs LoRA r8 (mean ± s.d.). Majority-vote difference [95% cluster-bootstrap CI],
  Holm p:
  - new_id 79.7 ± 0.5 vs 70.8 ± 3.3: +6.8 [4.7, 9.0], p = 3.6e-10 (WIN)
  - new_para 65.9 ± 3.4 vs 67.8 ± 4.9: −0.9 [−4.3, 2.6], p = 0.64 (n.s.)
  - new_syn 77.4 ± 0.5 vs 70.1 ± 3.1: +6.1 [3.0, 9.1], p = 1.1e-4 (WIN)
  - new_mirror 91.3 ± 0.3 vs 76.7 ± 1.8: +16.6 [13.8, 19.4], p = 5.1e-29 (WIN)
  - new_d4_img 81.8 ± 1.0 vs 55.5 ± 5.4: +25.4 [21.1, 29.7], p = 5.7e-46 (WIN)
  - new_d4_pat 77.0 ± 0.7 vs 88.4 ± 0.9: −12.2 [−18.7, −5.4], p = 1.8e-16 (LOSS)
  - mirp_RQ1 60.2 ± 0.9 vs 63.1 ± 11.0: −6.6 [−8.4, −4.7], p = 5.2e-12 (LOSS)
- **Method-claim rule MET**: 4 significant wins, including new_id. Two significant losses are reported with the result
  (patient-frame D4 on unseen anatomy; MIRP RQ1).
- Secondary:
  - MIRP RQ2-dots: v2 58.2 vs zero-shot 70.0 and LoRA 81.9 (harm: the parser misreads MIRP's exemplar prompt).
  - Preservation: SLAKE 77.9 vs zs 78.0; VQA-RAD 73.2 vs 73.3; laterality flip = zs.
  - D4 all-8-correct consistency, v2 vs LoRA: image frame 45–49% vs 0–3%; patient frame 52–53% vs 85–89%.
  - Earlier test splits: wins on id/pair/syn/mirror/presence/d4_img; loss on para; n.s. on d4_pat and MRI.

## Part III: declared exploratory follow-ups (recorded 2 Dec 2026, 17:40 +06, before any Part III code was run)
Everything in Part III is exploratory and post-hoc relative to the Part II final evaluation. It is reported as such,
next to (never replacing) the Part II results.

### III.1 Parser robustness: ARPM v2.2
- **Text sets** (arpm/text_v22.py, committed with this entry). AUG (training only) and PROS (prospective test only):
  - 30 phrasings each, a third of them argument-swapped;
  - 8 orientation statements each, plus image/patient notes and prompt wrappers, some with an exemplar Q/A about an
    unrelated pair;
  - no sentence overlaps the v1/v2 TRAIN/HELD sets or the other new set (checked).
- **v2.2 = the v2 design (0503653, gate on) + text augmentation.** Each training item is re-worded with AUG wording
  with p = 0.5; a re-worded item gets a wrapper with p = 0.3. Everything else is unchanged: items, steps, Stage A
  heads per seed, seeds 0–2.
- **LoRA-aug:** LoRA r8, seeds 0–2, on the identical augmented items (same re-wording RNG seed).
- **Prospective test sets** (TotalSeg-RP-New scans, PROS wording; never used for training or development):
  new_pros (1,500, plain; fingerprint 089cb5e65a) and new_pros_wrap (1,500, all wrapped; fingerprint 80a97713b2).
- **Retrospective** (already seen): new_para, MIRP RQ1/RQ2-dots, and the other new_* sets. These are reported as
  retrospective.
- **Comparisons** (exact McNemar on majority votes, Holm over the 4 tests):
  - v2.2 vs v2 on new_pros and new_pros_wrap;
  - v2.2 vs LoRA-aug on new_pros and new_pros_wrap.
  - The Part II primary family is also re-reported for v2.2 vs LoRA-aug, without new claims.

### III.2 Second architecture: MedGemma-4B-IT (google/medgemma-4b-it; SigLIP-type encoder + Gemma 3 decoder)
- **Unchanged v2 design** (0503653, gate on, no text augmentation), so that only the backbone changes.
- **Mapping:**
  - Grounding features: pre-pooling patch grid (64×64, width 1,152, 896 px), deterministic 2×2 average pooling to
    32×32, at encoder layers 6, 13, 20, 26 (≈ the same relative depths as Qwen's 7/15/23/31 of 32).
  - Parser input: decoder layer 19 of 34 (≈ Qwen's 16 of 28).
- **Precision:** unquantized fp32 on Kaggle T4×2 (no 4-bit). The 1-hour smoke test must pass: finite hidden states and
  patch features on 10 slices, valid 0/1 answers, and a zero-shot accuracy of about 50%.
- **Comparators** on identical items: MedGemma zero-shot and MedGemma LoRA r8.
- **Seeds:** v2 and LoRA seed 0. Seeds 1–2 only if compute allows; otherwise this is reported as a single-seed result.
- **Evaluation priority:** new_id, new_para, new_syn, new_mirror, new_d4_img, new_d4_pat, mirp_RQ1, slake_yn,
  vqarad_yn, then new_pros, new_pros_wrap. Lower-priority sets may be dropped to fit the 12-hour limit.

### III.3 Analyses on existing outputs (no new training)
- Raw-parse vs oracle-parse table for v2 and the segmenter+rules agent.
- MIRP RQ1 error breakdown by structure class.
- Comparison with the 938-pair split of arXiv 2608.21140, only if its indices are public; otherwise all 4,878 items,
  labelled zero-shot.

### Backbone generality outcome, Lingshu-7B (recorded 2 Dec 2026, 21:35 +06; single seed, as declared)
- Integrity: 0 FAIL; frozen design 0503653; new_id fingerprint db97ce17fb.
- Accuracy, zero-shot / LoRA r8 s0 / ARPM v2 s0, on the same items:
  new_id 54.3 / 75.9 / 80.2; new_para 53.1 / 73.3 / 60.7; new_syn 52.1 / 77.5 / 79.9; new_mirror 63.3 / 77.9 / 92.1;
  new_d4_img 50.2 / 66.6 / 82.2; new_d4_pat 59.5 / 89.2 / 77.4.
- MIRP RQ1 58.0 and RQ2-dots 55.6 (in-run zero-shot 50.7 / 71.4).
- General VQA preserved exactly: SLAKE 84.5 = zero-shot; VQA-RAD 78.1 = zero-shot.
- The pattern replicates Qwen2.5-VL: wins on id/syn/mirror/d4_img, losses on para/d4_pat. Same architecture family;
  single seed.

### Analysis correction: MIRP "oracle parse" (recorded 3 Dec 2026, 06:20 +06)
- In run_v2.py, final_gtparse falls back to the predicted-parse output when the true parse cannot be built (okgt = 0).
  For MIRP, the true parse exists only when both structure names map to our 71-class lexicon: 1,129 of 4,878 items.
  The earlier "MIRP RQ1 with true parse 60.8%" therefore mixed true-parse and fallback items and is WITHDRAWN.
  MIRP parse_* accuracies over all items are likewise invalid (unmapped items count as wrong).
- Correct values on the 1,129 mapped items: true-parse accuracy RQ1 92.7–93.3% and RQ2-dots 89.2–90.3% (v2 and v2.2).
  So localization on MIRP is not the bottleneck; v2's MIRP failure is a parse failure under the exemplar prompt.
- First III.1 results (v2.2 seeds 1–2; integrity OK: freeze e59998e, identical augmented-train fingerprint
  5608df4dc2, PROS fingerprints as recorded):
  - MIRP RQ1 79.0 / 82.7 (v2: 59.5–61.2);
  - RQ2-dots 74.9 / 78.4 (v2: 57.3–58.9; zero-shot 70.0);
  - new_pros 67.5 / 67.3; new_pros_wrap 66.4 / 66.5; new_para 74.3 / 70.6 (retrospective);
  - other sets unchanged.
  MIRP remains RETROSPECTIVE for v2.2: the AUG wrappers include an exemplar format.
- Pending: v2.2 seed 0, LoRA-aug evaluations, final III.1 statistics.

### III.2 amendment a (recorded 3 Dec 2026, 07:05 +06, before any MedGemma training or comparison result)
- Smoke test PASSED on Colab L4, fp32 (e24bf85):
  - SigLIP order diff 0.0; 32×32×1152 grids at layers 6/13/20/26, all finite; Q/V finite;
  - answer-token mass 0.997; zero-shot test_id 50.0% (n = 400; the model answers "yes" almost always);
  - peak memory 20.1 GB; 1.17 s per item; 12.3 s per 16 images for the grids.
- **Change:** the available Kaggle GPU quota was exhausted, and fp32 is too slow for the
  plan (Stage A alone ≈ 20 h). MedGemma runs therefore use **Colab L4/A100 in bfloat16**, the model's native dtype,
  which these GPUs support in hardware. Module, grounding head and losses stay fp32; features are cast to fp32.
- Unchanged: v2 design, layers, parser layer, Stage A recipe (6,000 steps; time budget 8 h), LoRA r8 recipe, sets,
  statistics. Zero-shot is reported from the in-run zero-shot column of the v2 job (same items, same precision).

### III.2 Stage A outcome, MedGemma (recorded 3 Dec 2026, 10:40 +06)
- Colab A100, bf16, 6,000 steps (2.5 h). SigLIP order check 0.0. dev mIoU 0.358.
- dev_id relation accuracy with the true parse: thresholded (primary) 85.75%, soft 86.0%, argmax 84.4%.
  Bar 85%: PASS. (Qwen2.5-VL: 85.5%.)
- Other dev sets, thresholded: dev_pair 86.8, dev_mirror 94.8, dev_d4_img 87.3, dev_d4_pat 84.0.
- Next: v2 final s0 (gate, parser layer 19) and LoRA r8 s0, both on Colab in bf16.

### III.2 amendment b (recorded 3 Dec 2026, 18:30 +06, before any MedGemma v2/LoRA result)
- The first MedGemma v2 attempt was lost at step 100 (11:31) when the Colab client disconnected; no output exists.
- The rerun uses identical settings plus a wall-clock evaluation deadline of 22:10 +06, because the Colab client can
  stay connected only until 23:00. Sets are evaluated in the declared III.2 priority order; any set not started by the
  deadline is skipped and reported as "not evaluated". Training (2,000 steps) is not shortened.

### III.2 MedGemma v2 s0: partial outcome (recorded 3 Dec 2026, 22:25 +06)
- Colab L4, bf16; training completed (2,000 steps); frozen design 0503653; module saved (arpm2_module.pt) and uploaded
  to a private dataset.
- Evaluated before the 22:10 deadline, accuracy % (final / module / in-run zero-shot / with the true parse):
  - new_id 79.1 / 79.2 / 50.7 / 79.3;
  - new_para 66.6 / 67.4 / 50.1 / 82.3;
  - new_syn 74.1 / 73.9 / 49.9 / 79.5.
- Not evaluated (deadline): new_mirror, new_d4_img, new_d4_pat, mirp_RQ1, slake_yn, vqarad_yn, new_pros, new_pros_wrap,
  mirp_RQ2dots, lat_orig, lat_flip. These will be evaluated from the SAVED module (no retraining) in a later eval-only
  job. MedGemma LoRA r8 s0 is still pending.

### III.2 amendment c (recorded 4 Dec 2026, 07:45 +06)
- The remaining MedGemma v2 s0 sets are evaluated from the SAVED module (arpm2_module.pt from the 3 Dec run; no
  retraining; same code and settings, train=0). Order:
  new_mirror, new_d4_img, new_d4_pat, mirp_RQ1, slake_yn, vqarad_yn, new_pros, new_pros_wrap, mirp_RQ2dots,
  lat_orig, lat_flip, then new_syn.
- new_syn is re-evaluated last as a reload check: it must reproduce 74.1% (inference is deterministic).

### III.2 MedGemma v2 s0: full outcome (recorded 4 Dec 2026, 10:50 +06)
- Eval-only run from the saved module. Reload check: new_syn 74.07% in both runs; the 1,139 items saved in both
  copies match exactly (max |Δ| = 0). Fingerprints = corrected record (new_id db97ce17fb …). Combined results in
  results/arpm-mg-v2-s0-combined/.
- Accuracy %, final (in-run zero-shot):
  - new_id 79.1 (50.7); new_para 66.6 (50.1); new_syn 74.1 (49.9); new_mirror 91.5 (50.3);
    new_d4_img 82.0 (49.4); new_d4_pat 76.5 (49.2); new_pros 63.5 (50.2); new_pros_wrap 59.3 (50.1).
  - MIRP RQ1 56.7 (50.2); RQ2-dots 55.7 (49.9). On the 1,129 lexicon-mapped items, with the true parse:
    RQ1 94.0, RQ2-dots 90.9 (parse-limited, as on Qwen).
  - SLAKE 87.0 = zero-shot; VQA-RAD 80.9 = zero-shot; lat_orig/lat_flip 84.2 = zero-shot (gate passes non-spatial
    questions through unchanged).
- Pending: MedGemma LoRA r8 s0 (comparator).

### III.2 amendment d (recorded 5 Dec 2026, 09:20 +06, before any MedGemma LoRA result)
- The 4 Dec MedGemma LoRA r8 s0 attempt was lost: the Colab client disconnected (app restart) during training, at
  step > 150 of 2,000. Its log showed only training loss; no evaluation output exists.
- Rerun with the identical recipe plus fault tolerance:
  - the trainer saves its full state (trainable weights, optimizer, LR schedule, grad scaler, step, RNG) every 200 steps;
  - the Colab job uploads its outputs to the private Kaggle dataset every 15 min and at the end;
  - after a disconnect, the job resumes from the last checkpoint with the identical remaining data order.
  A local test showed the resumed adapter identical to an uninterrupted run (max |Δ| = 0.0; identical loss per step).

### III.4 Additional baselines on the fresh sets (declared 5 Dec 2026, 10:15 +06, before any of their fresh-set results)
- Already-trained single-seed adapters, evaluated (no retraining) on the same items as ARPM v2:
  - LoRA r32 (4× budget) s0;
  - LoRA r8 + localization supervision s0.
- Sets: new_id, new_para, new_syn, new_mirror, new_d4_img, new_d4_pat, mirp_RQ1, mirp_RQ2dots.
- Reported as secondary comparisons (single seed; per-seed McNemar vs each ARPM v2 seed, unadjusted). The primary
  Part II claim (vs LoRA r8, 3 seeds) is unchanged.
- Their earlier results on the ORIGINAL test splits (single seed): LoRA r32 test_id 77.2; LoRA+loc test_id 79.0.
  These were collected only now and are reported as retrospective.

### III.2 MedGemma outcome: v2 s0 vs LoRA r8 s0 (recorded 5 Dec 2026, 14:50 +06; single seed each)
- LoRA run: training finished (2,000 steps; no resume needed); all 14 sets evaluated; fingerprints = corrected record.
- Primary family (exact McNemar on paired items, Holm m = 7):
  - new_id: LoRA 66.2 vs v2 79.1 (+12.9), Holm p = 1.5e-27
  - new_para: LoRA 60.1 vs v2 66.6 (+6.5), Holm p = 0.00029
  - new_syn: LoRA 65.9 vs v2 74.1 (+8.1), Holm p = 4e-06
  - new_mirror: LoRA 76.5 vs v2 91.5 (+15.0), Holm p = 3.6e-21
  - new_d4_img: LoRA 50.2 vs v2 82.0 (+31.8), Holm p = 2.1e-54
  - new_d4_pat: LoRA 89.2 vs v2 76.5 (-12.8), Holm p = 3.4e-16
  - mirp_RQ1: LoRA 49.3 vs v2 56.7 (+7.4), Holm p = 1.5e-12
- Secondary: RQ2-dots 51.8 vs 55.7; new_pros 58.9 vs 63.5; new_pros_wrap 58.1 vs 59.3 (n.s.); SLAKE 84.2 vs 87.0 (= zero-shot);
  VQA-RAD 80.1 vs 80.9 (= zero-shot).
- Same pattern as Qwen2.5-VL: v2 wins on id/syn/mirror/d4_img and loses on d4_pat. On MedGemma, v2 also wins on
  paraphrases and MIRP RQ1. Results: results/medgemma_v2_vs_lora.json.

### III.1 amendment a (recorded 5 Dec 2026, 20:55 +06, before any III.1 test statistic was computed)
- The Part II v2 runs (0503653) predate the prospective sets, so no v2 predictions exist on new_pros / new_pros_wrap,
  and the declared v2.2-vs-v2 test cannot be run yet.
- Fix: evaluate the SAVED v2 modules (arpm2_module.pt of arpm-v2-final-qwen25-s0/s1/s2; no retraining, identical
  settings, train=0) on new_pros and new_pros_wrap only. The analysis then follows III.1 unchanged (majority vote
  over 3 seeds, exact McNemar, Holm over the 4 tests).
- Raw v2.2 and LoRA-aug accuracies were already seen when this was recorded; no test statistic had been computed.

### III.1 OUTCOME (recorded 6 Dec 2026, 09:35 +06; analysis/part3.py as committed in a835b16, unchanged)
- Integrity: v2 prospective runs s0–s2 loaded the saved modules (no training), freeze 0503653, PROS fingerprints
  089cb5e65a / 80a97713b2; all v2.2 and LoRA-aug runs use the identical augmented train set 5608df4dc2.
- Declared family (3-seed majority vote, exact McNemar, Holm m = 4):
  - new_pros, v2.2 vs v2: 69.1 vs 66.5 (+2.5), p = 0.029, Holm 0.086 → not significant;
  - new_pros_wrap, v2.2 vs v2: 68.4 vs 62.0 (+6.4), Holm 1.6e-05 → significant;
  - new_pros, v2.2 vs LoRA-aug: 69.1 vs 68.9 (+0.1), Holm 1 → no difference;
  - new_pros_wrap, v2.2 vs LoRA-aug: 68.4 vs 68.9 (−0.5), Holm 1 → no difference.
- Re-report (no new claim), v2.2 vs LoRA-aug on the Part II family (Holm m = 7): wins on id +8.5, syn +8.4,
  mirror +10.8, d4_img +24.2 and MIRP RQ1 +15.0 (retrospective); loss on d4_pat −10.9; para −0.4 n.s.
  Secondary: RQ2-dots −14.4 (LoRA-aug better); SLAKE / VQA-RAD / flip test: no significant differences.
- Interpretation: the parser augmentation makes ARPM robust to wrapped prompts and matches the same-data LoRA on new
  wordings, but it does not exceed it there. The spatial-generalization advantages of Part II persist.

### III.5 Controlled grounding-feature ablation (declared 6 Dec 2026, 09:45 +06, before the run)
- Question: does dense grounding need the vision-encoder patch grid, or do the LLM's own image-token states suffice?
- Run: Stage A exactly as arpm-v2-stageA-qwen25 (same GroundHead, losses, 6,000 steps, batch 16, D4 sampling, seed 0,
  dev sets and readouts). Only the input changes: LLM hidden states of the 16×16 image tokens at layers 0, 9, 18, 27
  (of 28), each token nearest-upsampled to 2×2 cells of the same 32×32 grid.
  The time budget is raised (11.5 h) so that all 6,000 steps fit; if training still stops early, the step count is
  reported.
- Layout check: layer-0 image-token states must equal the encoder's official output in raster order (local test: 0.0).
- Reported: dev mIoU and dev relation accuracy with the true parse (all three readouts; thresholded primary), against
  Stage A (encoder features; 85.5% dev_id thresholded, mIoU 0.353). Dev only; no test set is touched.

### Secondary analysis: conflict items (recorded 6 Dec 2026, 10:30 +06; post hoc on existing Part II outputs)
- "Conflict" (defined in Part I): the correct answer differs from the answer under canonical display. Item fields
  conflict / prior_label are written by the generator and identical across runs (same fingerprints).
- Share of conflict items: new_id 30.0%, new_mirror 37.8%, new_d4_img 50.0%, new_d4_pat 0.0% (patient-frame answers
  do not change with display, so the canonical answer is always correct there).
- Qwen2.5-VL, 3-seed majority vote, exact McNemar (unadjusted; descriptive):
  - new_id: conflict v2 79.3 vs LoRA 59.0 (p = 1.1e-21); non-conflict 80.2 vs 79.2 (p = 0.42);
  - new_mirror: conflict 86.5 vs 46.3 (p = 1.1e-32); non-conflict 96.0 vs 93.7 (p = 0.059);
  - new_d4_img: conflict 84.2 vs 57.2; non-conflict 83.0 vs 59.2.
- Reading: LoRA's accuracy depends on whether the canonical answer is correct; ARPM's does not. new_d4_pat contains
  no conflict items, so a model that answers with the canonical relation is always right there.
  Files: results/conflict_analysis.json, results/conflict_tests.json.

### III.5 OUTCOME (recorded 6 Dec 2026, 18:10 +06)
- Integrity: layout checks passed (LLM image-token order vs encoder output max|diff| 0.0). Head 6.54 M parameters
  (c_in 3584) vs 4.16 M for encoder features.
- Deviation: training stopped at step 4,604 of 6,000 (time budget; the LLM-state forward is slower). At the matched
  step 4,600 the training loss was 0.550 (LLM states) vs 0.421 (encoder features), so the shortfall does not explain
  the gap.
- Dev results, thresholded readout (primary), LLM states vs encoder features:
  - mIoU 0.204 vs 0.353;
  - dev_id 77.2 vs 85.5; dev_pair 79.8 vs 87.5; dev_mirror 85.3 vs 96.0; dev_d4_img 78.5 vs 85.3; dev_d4_pat 74.8 vs 85.3;
  - median centroid error on dev_id 0.068 vs ~0.02.
- Other readouts for LLM states, dev_id: soft 79.1, argmax 76.2. The ≥85% Stage A bar is missed by all three.
- Reading: with the same head and losses, the LLM's 16×16 image tokens support markedly weaker localization than the
  encoder's 32×32 patch features; dense encoder grounding is a necessary part of the design.
