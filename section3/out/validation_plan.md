# Validation Plan – HippoVolume.AI

## 1. Intended Use

HippoVolume.AI is a computer-assisted quantitative measurement tool for
3D MRI brain studies. Its purpose is to:

- Automatically segment the hippocampus (anterior and posterior parts) on T1/T2-weighted MRI.
- Compute hippocampal volume in mm³ and cm³.
- Present results to clinicians as a visual + numerical report integrated into a PACS/OHIF viewer.

**Intended users:** Radiologists and neurologists experienced in reading brain MRI.  
**Clinical context:** Support assessment of neurodegenerative disease (e.g., Alzheimer’s disease)
by providing quantitative hippocampal volume as an adjunct to visual assessment.  
**Intended use of output:** Decision support only — clinicians remain fully responsible for diagnosis
and patient management.

The algorithm is **not** intended to independently diagnose Alzheimer’s disease or to replace
radiologist judgment.

---

## 2. Ground Truth Definition and Labeling Process

### 2.1 Ground Truth Definition

Ground truth for hippocampal volume is defined as:

> The manual 3D segmentation of the hippocampus (anterior and posterior horns) on MRI,
> performed slice-by-slice by expert readers, reviewed and adjudicated according to a
> standardized segmentation protocol.

Labeling protocol:

- Use standardized anatomical boundaries (e.g., based on established hippocampal segmentation atlases).
- Include head, body, and tail of hippocampus; exclude amygdala and adjacent cortex.
- Segment both hemispheres separately.

### 2.2 Labeling Workflow

1. **Primary Annotation**
   - At least 2 board-certified neuroradiologists or trained neuro-imaging experts independently
     segment each case with dedicated tools (e.g., 3D Slicer).

2. **Adjudication**
   - Discrepancies > predefined Dice threshold (e.g., 0.85) are reviewed in consensus meetings.
   - A third senior reader arbitrates if needed.
   - Final consensus mask is stored as ground truth.

3. **Inter- and Intra-rater Reliability**
   - Subset of cases re-segmented:
     - Inter-rater: compare raters using Dice, Jaccard, and volume differences.
     - Intra-rater: each rater repeats segmentation after a washout period.
   - Report intraclass correlation coefficients (ICC) for volumes to show that human ground truth
     itself is reproducible.

### 2.3 Population Representation

To ensure ground truth is representative of the target population:

- Include a wide **age range** (e.g., 40–90 years).
- Both sexes, balanced as possible.
- Multiple diagnostic categories:
  - Cognitively normal
  - Mild cognitive impairment (MCI)
  - Alzheimer’s disease
  - Other dementias / controls
- Multi-center & multi-scanner:
  - Different field strengths (1.5T, 3T).
  - Different vendors (Siemens, GE, Philips).
  - Different imaging protocols within a defined range.

---

## 3. Definition of Accuracy and Performance Metrics

### 3.1 Segmentation Accuracy

On a held-out test set with ground-truth masks, compute:

- **Dice similarity coefficient (3D)**
- **Jaccard similarity coefficient (3D)**
- **Surface-based metrics** (optional): Hausdorff distance, average surface distance.

Report:

- Mean ± standard deviation of Dice & Jaccard per hemisphere.
- Distribution plots (histograms / boxplots).
- Best and worst cases, with visual examples.

### 3.2 Volumetric Accuracy

For each hippocampus:

- Compute **absolute volume error**:
  - |V_algorithm − V_ground_truth|
- Compute **relative volume error**:
  - |V_algorithm − V_ground_truth| / V_ground_truth
- Compute **correlation and agreement**:
  - Pearson/Spearman correlation between algorithm and ground truth volumes.
  - **Intraclass Correlation Coefficient (ICC)** for volumes.
  - Bland-Altman plots to visualize bias and limits of agreement.

Target performance (for example):

- Mean Dice ≥ 0.88–0.90.
- ICC for volume ≥ 0.9.
- No clinically significant systematic bias in Bland-Altman analysis.

### 3.3 Clinical-Level Metrics

To link volumes with clinical interpretation (inspired by HippoFit):

- Derive age- and sex-adjusted normative curves for hippocampal volume in a healthy population.
- Compute **z-scores** or percentiles for each patient:
  - e.g., “Right hippocampus at 5th percentile for age/sex”.
- Validate the algorithm’s ability to correctly classify:
  - Normal vs abnormally small hippocampus (based on predefined percentile cut-offs).
- Contruct ROC curves and compute AUC for this classification task.

---

## 4. Training vs Real-World Performance

### 4.1 Training / Validation Evaluation

During development:

- Split data into training, validation, and test (e.g., 70/15/15) without patient overlap.
- Use validation set to select hyperparameters and monitor overfitting (via Dice, loss curves).
- Only **final** model evaluated on the held-out test set is reported as “development performance”.

### 4.2 Real-World Clinical Validation

Prospective or retrospective clinical study:

- Select multiple sites (2–5 hospitals) that represent real workflow.
- Include consecutive clinical MRIs meeting inclusion criteria (not cherry-picked).
- Run HippoVolume.AI automatically on incoming studies (no manual selection).
- For a representative subset, collect new manual segmentations using the same protocol as training ground truth.
- Compare algorithm performance on this “real-world cohort” using the same metrics:
  - Dice, Jaccard, ICC for volumes, Bland-Altman, z-score classification performance.

Evaluate:

- Subgroup performance (age, sex, scanner vendor, field strength).
- Potential failure modes (motion, artifacts, tumors, prior surgery, severe atrophy).

---

## 5. Data Scope and Limitations

### 5.1 Data on Which the Algorithm Is Intended to Perform Well

- Brain MRI with:
  - T1-weighted (or T2-weighted, depending on training) 3D acquisitions.
  - Isotropic or near-isotropic voxel size (≈ 1 mm³).
  - Adult patients (≥ 18 years).
- No large structural abnormalities that destroy hippocampal anatomy:
  - No major resection in the temporal lobe.
  - No massive hemorrhage or tumor infiltrating the hippocampus.

These conditions should be clearly stated in the Instructions for Use.

### 5.2 Data Where Performance May Be Degraded

- Very poor image quality:
  - Severe motion artifacts, noise, or low SNR.
- Extremely unusual anatomy:
  - Congenital malformations, large tumors, surgical changes.
- Different modalities or protocols:
  - Non-standard sequences (e.g., heavily T2*, FLAIR only, non-3D acquisitions).
  - Very thick slices (e.g., > 2–3 mm) or highly anisotropic voxels.
- Pediatric population (if not included in training).
- Non-human species (if some data is animal models).

For these, the plan should:

- Explicitly investigate performance on small test subsets, and
- Recommend caution or non-use in such conditions, unless specifically validated.

---

## 6. Post-Deployment Monitoring and Updates

- Continuous monitoring of model performance via:
  - Periodic sampling of clinical cases for re-annotation.
  - Tracking gross failures flagged by clinicians.
- Versioning and change management:
  - Any retraining or major change to architecture triggers re-validation on a reference test set.
  - Document all changes and their impact on performance.
- Feedback loop:
  - Provide clinicians with an easy way to flag questionable cases.
  - Use flagged cases to enrich future retraining datasets.

---

## 7. Summary

This validation plan aims to:

- Demonstrate that HippoVolume.AI is accurate and reliable for its **intended use**.
- Show strong agreement with expert-defined ground truth at both segmentation and volumetric levels.
- Define clear **data boundaries** where the algorithm is expected to perform well.
- Highlight potential limitations and commit to ongoing monitoring and improvement.

This structure can be used as a basis for a formal clinical validation protocol in collaboration with clinical and regulatory teams.

