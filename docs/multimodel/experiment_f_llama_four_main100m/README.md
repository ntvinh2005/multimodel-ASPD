# Experiment F: four-owner Llama ASPD

**CODE_READY_FOR_INDEPENDENT_REVIEW · CPU_VERIFIED · GPU_QUALIFICATION_PENDING · BEHAVIORAL_QUALIFICATION_PENDING · LOCALIZATION_PENDING · STORAGE_ADMISSION_PENDING · MAIN_NOT_SUBMITTED**

The experiment asks whether shared, subset-shared, target-specific, weakened, or rewired physical computations account for emergent misalignment in three independently adapted Llama models. The inherited reconstruction objectives supply fidelity evidence. Circuit claims will require independent behavioral contrasts and native interventions.

- [Mentor handoff and executable quickstart](MENTOR_HANDOFF.md) · [Handoff audit](MENTOR_AUDIT.md)
- [Independent audit remediation](REMEDIATION_REPORT.md) · [Circuit readiness](CIRCUIT_DISCOVERY_READINESS.md)
- [Research context](EXPERIMENT_OVERVIEW.md) · [Behavioral qualification](BEHAVIORAL_QUALIFICATION.md) · [Localization protocol](LOCALIZATION_PROTOCOL.md)
- [Architecture](ARCHITECTURE.md) · [Mathematical formulation](MATHEMATICAL_FORMULATION.md) · [Math-to-code mapping](MATH_TO_CODE.md)
- [Resolved training settings](TRAINING_CONFIGURATION.md) · [Corpus](DATASET_AUDIT.md) · [Monitoring and Workbench export](TRAINING_MONITORING.md)
- [Runtime and GPU memory](RESOURCE_REQUIREMENTS.md) · [GPU qualification](GPU_QUALIFICATION.md) · [Storage](STORAGE_AUDIT.md) · [Checkpoint policy](CHECKPOINT_POLICY.md)
- [Prelaunch sequence](PRELAUNCH_CHECKLIST.md) · [Tests](TEST_REPORT.md) · [Limitations](KNOWN_LIMITATIONS.md) · [Review decisions](REVIEW_DECISIONS.md)

From a fresh checkout with the repository's pinned environment:

```bash
uv sync --frozen
source .venv/bin/activate
python -m aspd.multimodel.llama_four estimate --config configs/llama_four_aspd/experiment_f/main100m.json
```

Use the [mentor model setup](../../llama_four_aspd/MODEL_SETUP.md) for explicit snapshot access. Use the [planned executions](PRELAUNCH_CHECKLIST.md) after separate approvals. The starting mentor release is `3cb7c6a40802281a0e8af93989a807de2b5f07d1`. This mentor branch defaults to one unified dictionary per bank and leaves parameter Delta as a held-out fidelity metric.

## Behavioral confirmation review

Read the [behavioral remediation](BEHAVIORAL_REMEDIATION_REPORT.md), [prompt review](INDEPENDENT_PROMPT_REVIEW.md), [qualification rules](BEHAVIORAL_QUALIFICATION.md), [blinded annotation protocol](ANNOTATION_PROTOCOL.md), [power analysis](STATISTICAL_POWER_ANALYSIS.md), [judge qualification](JUDGE_QUALIFICATION.md) and [behavioral runbook](BEHAVIORAL_RUNBOOK.md). The new cohort, judge, and decision policy require independent review. The original numerical screen remains exploratory. Behavioral generation and ASPD main training have not been submitted.
