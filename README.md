# RAG-SafeGluco: personal episodic memory with a safety guarantee for glucose forecasting

## Weinstock (CGM-only control) and D1NAMO, from code/
1. Data: clone https://github.com/IrinaStatsLab/GlucoBench and unzip raw_data.zip into data/raw_data
2. `python prep.py`; `python build_features.py`; `python build_opt_features.py`
3. `python run.py` (all variants, 3 seeds); `python opt_posthoc.py`; `python chronos_baseline.py`
4. `python evaluate.py` - accuracy, intervals, online CRC alarms, paired statistics
5. `python pretrain_backbone.py` - backbone pretrained on all 187 Weinstock patients (models/backbone_weinstock.pt)
6. `python context_v2.py --dataset d1namo` - D1NAMO, leave one patient out

## Main study: HUPA-UCM, glucose from the raw sensor files (causal), from code/
Why raw files: the preprocessed HUPA-UCM CSVs interpolate 15-min FreeStyle Libre readings onto a 5-min grid, so each
interpolated value already contains the next real reading (up to 15 min of future glucose in the model input).
HUPA0009 and HUPA0010 have no CGM in the raw files and are left out (23 patients). See hupa_raw.py.

7. Unzip HUPA-UCM_Diabetes_Dataset.zip (Mendeley Data 3hbcscwz44): `Preprocessed/HUPA*P.csv` into data/hupa, and
   `Raw_Data/` into data/hupa_raw
8. Main run (resumable; about 3 h on 2 CPU cores):
   ```
   RAW="../data/hupa_raw/HUPA-UCM Diabetes Dataset/Raw_Data"
   python context_v2.py --dataset hupa --raw_glucose "$RAW" --out ../results/context_causal \
       --variants cgm_pt,rag_text_pt,rag_pt --seeds 0,1,2 --epochs 40 --patience 5 --save_models
   python context_v2.py --dataset hupa --raw_glucose "$RAW" --out ../results/context_causal \
       --variants cgm_pt,rag_text_pt,rag_pt,text_pt,num_pt,cgm_pt_hw,rag_text_pt_hw --seeds 0,1 --epochs 40 --patience 5 --save_models
   ```
   Variants: CGM only (pretrained), RAG, RAG + context sentence, sentence only, numeric event channels, and
   `_hw` = the low-glucose term of the loss doubled. The safety layer runs on every variant.
9. Baselines on the same folds: `python baselines_hupa.py --raw_glucose "$RAW"` (persistence, linear trend, ridge and
   boosted trees with events) and `python baselines_hupa.py --raw_glucose "$RAW" --chronos` (Chronos-Bolt zero-shot)
9b. Deep baselines on the same folds: `python baselines_deep.py --raw_glucose "$RAW" --models transformer,tcn,transformer_hw,tcn_hw --seeds 0,1 --threads 1`
   and `--models chronos_ft --seeds 0` (Chronos-Bolt fine-tuned); `_hw` = trained with our hypoglycemia-weighted loss
9c. Personal-memory models: `--variants rag_per_text_pt --seeds 0,1` and `--variants rag_per_text_pt_hw --seeds 0`
    (16 episodes from the patient's own past only). D1NAMO replication:
    `python context_v2.py --dataset d1namo --out ../results/context_d1namo_final --variants cgm_pt,rag_text_pt,rag_per_text_pt --seeds 0,1,2`
    Tip: on a 2-core machine run each job with `RAG_THREADS=1 OMP_NUM_THREADS=1`; two jobs with 2 threads each slow both down badly.
10. Post-hoc analyses (clinical metrics, error grids, paired tests, per-patient alarm calibration, missing meal logs,
    memory source, history length, figures): notebooks/hupa_causal_analysis.ipynb, then notebooks/hupa_causal_analysis_round2.ipynb
    (sensitivity, alarm targets, night, high-glucose alarm, history fraction, event detection, mixed model, non-inferiority,
    deep and loss-matched baselines, personal memory, deployment, case studies), using code/posthoc.py.
    The meal-log and memory tests reload the saved models (`--save_models`); model weights are not in this zip.
10a. Personalisation baselines (fine-tuning on each held-out patient's history; kNN analog forecasts; CGM + kNN blend):
    `PYTHONPATH=. RAG_THREADS=2 python personalisation_baselines.py --raw_glucose "$RAW" --out ../results/context_causal --seeds 0,1,2`
10b. Operating point (switch between standard and low-weighted RAG + sentence), subgroups, pooled HUPA-UCM + D1NAMO,
    non-inferiority margins, alarm per patient, adaptive per-patient intervals, gain by day, patient characteristics:
    `PYTHONPATH=. python extra_analyses.py "$RAW" <results folder>`
    (the folder must hold context_causal/, hupa_causal_per_patient_metrics.csv, hupa_causal_safety_per_patient.csv
    and final_d1namo_accuracy.csv).
10c. Sensor stress test on the saved models (missing readings, stale readings, noise, calibration bias):
    `PYTHONPATH=. RAG_THREADS=1 HF_HUB_OFFLINE=1 python sensor_robustness.py --raw_glucose "$RAW" --out ../results/context_causal --seeds 0,1,2`
    and with a smoothed retrieval key: `... --models rag_text_pt --kinds clean,noise10 --smooth_key --tag _smoothkey`
10d. D1NAMO personalisation baselines: `python personalisation_baselines.py --dataset d1namo --out ../results/context_d1namo_final --seeds 0,1,2`
10e. Leave-one-patient-out, hypoglycemia event AUROC/AUPRC, D1NAMO replication tables and the sensor summary:
    `PYTHONPATH=. python round4_analyses.py "$RAW" <results folder>`
10f. False-alarm types, lows from normal glucose and dedicated risk scores: `PYTHONPATH=. python alarm_quality.py "$RAW" <results folder>`
11. External validation on MetaboNet (test split; HUPA-UCM-trained models applied without retraining). With MetaboNet test.parquet in data/metabonet/:
    `PYTHONPATH=. python metabonet_prepare.py --parquet ../data/metabonet/test.parquet --out ../data/metabonet/pats_test28.pkl`
    (needs pyarrow; removes the HUPA-UCM records and keeps each person's first 28 days with >= 7 days and >= 60% CGM coverage), then
    `PYTHONPATH=. RAG_THREADS=2 HF_HUB_OFFLINE=1 python metabonet_external.py --out ../results/metabonet` (up to 15 people per cohort, seed 0;
    about 35 min on 2 CPU threads; needs the saved HUPA-UCM models of step 8 with --save_models) and
    `PYTHONPATH=. python metabonet_analysis.py --out ../results/metabonet --res <results folder>` (per-person accuracy, paired tests by
    cohort, alarm, adaptive intervals). results/metabonet_subjects_used.csv lists the people drawn.
11b. MetaboNet, all eligible people and further analyses:
    - all 332 people: `... python metabonet_external.py --out ../results/metabonet --per_cohort 1000` (the 110 of the primary sample are
      reused; about 75 min more), and `python metabonet_subject_info.py` (therapy and age from the MetaboNet metadata)
    - subgroups, error grids, alarm started from HUPA-UCM or from the other half of the MetaboNet people (cross-fitted), intervals:
      `PYTHONPATH=. python metabonet_analysis2.py --out ../results/metabonet --res <results folder>`;
    - models trained on one half of the people and tested on the other (about 30 min each direction on 2 threads):
      `PYTHONPATH=. RAG_THREADS=2 python metabonet_train.py --train_half A` and `--train_half B`, then
      `PYTHONPATH=. python metabonet_train_eval.py --res <results folder>`;
    - memory length (people with >= 120 days): `python metabonet_prepare.py --min_days 120 --max_days 120 --out ../data/metabonet/pats_test120.pkl`, then
      `PYTHONPATH=. HF_HUB_OFFLINE=1 python metabonet_memory_length.py --per_cohort 12` (about 35 min);
    - operating point (switch between standard and low-weighted RAG + sentence) on MetaboNet:
      `... python metabonet_external.py --out ../results/metabonet_hw --per_cohort 1000 --variants rag_text_pt_hw` (link
      ../results/metabonet_hw/emb_cache to ../results/metabonet/emb_cache to reuse the sentence embeddings; about 20 min), then
      `PYTHONPATH=. python metabonet_switch.py --res <results folder>`;
    - figure: `python fig_metabonet.py --res <results folder>`.
11c. MetaboNet, models trained on the official training split (main MetaboNet-trained result):
    - put MetaboNet's train.parquet (or the column subsets written by `split_metabonet_train.py`) in ../data/metabonet_train/, then
      `PYTHONPATH=. python metabonet_prepare_train.py` (first 28 days, >= 7 days and 60% CGM coverage; HUPA-UCM and the people split across
      train and test left out; 1,432 people; about 2 min, needs about 6 GB of memory);
    - `PYTHONPATH=. RAG_THREADS=2 python metabonet_train_official.py --seeds 0,1,2` (every 18th window of the training people, population memory every
      54th; retrieval about 25 min, then about 25 min per variant on 2 threads; the retrieval is cached in the output folder);
    - `PYTHONPATH=. python metabonet_official_eval.py --seeds 0,1,2 --res <results folder>` (metrics per seed, then averaged) (accuracy, children and adults, cohorts, alarm), then the figure again.
12. Optional, not used in the paper: LLM-written context summaries: run notebooks/llm_context_gpu.ipynb on a Colab T4 (it reads the raw data too), then
    `python context_v2.py --dataset hupa --raw_glucose "$RAW" --out ../results/context_causal --emb ../results/llm_emb_hupa_causal.npy --variants cgm_pt,llm_pt,rag_llm_pt --seeds 0,1`
13. Alarm positive predictive value, level 2 (< 54 mg/dL) episodes and how close false alarms came to a low (Supplementary Table S2):
    `PYTHONPATH=. python alarm_extra_metrics.py "$RAW" ../results` writes results/alarm_extra_metrics.csv (HUPA-UCM, all folds and
    seeds; MetaboNet with the cross-fitted start, needs the step 11 outputs).
14. Figures 2 and 3 of the JDST version: `PYTHONPATH=. python fig_jdst.py "$RAW"` (needs steps 10 and 10b).
15. In-silico low-glucose suspend (Supplementary S8, Table S9): `pip install simglucose==0.2.11`, then
    `PYTHONPATH=. python plgs_sim.py "$RAW" ../results/insilico --patients 0-29` (30 UVA/Padova virtual patients, about 7 min each
    on 1 CPU; code/uva_sim.py holds the meal plan, the basal-bolus therapy with dosing errors and the simulator set-up) and
    `python plgs_summary.py ../results/insilico`.
16. Alarm against simple alarms (Supplementary Table S8): `PYTHONPATH=. python alarm_baselines.py "$RAW" ../results/alarm_comparison`
    (needs steps 10 and 11).
17. Decision curves (Supplementary Figure S3): `PYTHONPATH=. python decision_curve.py "$RAW" ../results/alarm_comparison`.
18. Second simulator for the low-glucose suspend study (Supplementary S8, Table S10): `PYTHONPATH=. python plgs_hovorka.py "$RAW" ../results/insilico_hovorka --patients 0-29`
    (30 Hovorka-model virtual adults, `hovorka.py`; about 1.5 min each), then `python plgs_summary.py ../results/insilico_hovorka`.
19. Clinical meaning of the accuracy gain, low-range gate and sensor type (Supplementary S10, Tables S11-S12, Figure S4):
    `PYTHONPATH=. python weakness_analyses.py "$RAW"` (reads the saved forecasts of steps 10 and 11c; writes ../results/weakness,
    copied here as results/reviewer_analyses).
20. OhioT1DM participants as distributed in MetaboNet's training split (Supplementary S11): `python ohio_prepare.py` (reads
    ../data/metabonet_train/train_part*.parquet), then `HF_HUB_OFFLINE=1 PYTHONPATH=. python ohio_external.py` and
    `PYTHONPATH=. python metabonet_analysis.py --pats ../data/metabonet/pats_ohio.pkl --out ../results/ohio --res ../results/ohio_res`
    (summaries copied here as results/ohio).
21. Alarm burden and confirmation rules (Supplementary S10, Table S13): `PYTHONPATH=. python alarm_fatigue.py`.
22. Low-range gate with a cross-fitted threshold (Supplementary S10, Table S12): `python gate_crossfit.py`.

## Leakage check (any HUPA-UCM user)
`python check_hupa_leakage.py --preprocessed <Preprocessed folder> --raw <Raw_Data folder>` reports, per record, the share of
interpolated glucose points and the raw CGM source (and flags records with no CGM).

## Results in this package
- results/hupa_causal/: accuracy and clinical metrics, paired tests, safety (pooled and per-patient), robustness,
  history length, per-patient tables, glucose source per patient
- results/context_causal/: per-run test predictions and per-run metrics of the main run; baselines/
- results/d1namo_final/: D1NAMO replication (accuracy, safety, paired tests)
- figures (numbers of the JDST version): fig_hupa_causal_accuracy.png (Figure 1), fig_hupa_operating_point_subgroups.png (Figure 2),
  fig_hupa_memory_example.png (Figure 3), fig_hupa_causal_safety_robustness.png (Figure 4), fig_hupa_case_studies.png (Supplementary Figure S1)
- results/alarm_extra_metrics.csv: alarm positive predictive value, false-alarm nadir and level 2 detection (step 13)
- results/insilico/: in-silico suspension runs, per-patient outcomes, stopped runs and paired comparisons (step 15)
- results/alarm_comparison/: simple alarms and decision curves (steps 16 and 17); figures/fig_decision_curves.png (Supplementary Figure S3)
- results/hupa_causal/hupa_causal_switch_*.csv, hupa_causal_subgroups.csv, hupa_causal_noninferiority_margins.csv,
  pooled_hupa_d1namo.csv: operating point, subgroups, margins and pooled analysis (code/extra_analyses.py)
- results/metabonet*.csv and figures/fig_metabonet_external.png (Supplementary Figure S2): MetaboNet external validation;
  metabonet_official_*.csv: models trained on MetaboNet's official training split (step 11c);
  metabonet_trained_*.csv: cross-fitted models (step 11b, robustness check)
- CITATION.cff (license assumed MIT: confirm before release)
- results/context_v2/ (earlier HUPA run on the preprocessed files): withdrawn because of the interpolation leakage;
  kept only for the record

Design decisions use development data only (`dev_eval.py`, `diag_keys.py`, `diag_resid.py`).
