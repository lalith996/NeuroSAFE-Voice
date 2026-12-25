# Prompt-overlap audit and research plan

Date: 26 December 2026. This is a post hoc audit of predictions already in the repository. No model was trained and no audio was processed.

## What was found

**1. The tests hold out speakers but not sentences.** TORGO speakers read many of the same prompts. The earlier reports stated this but did not measure it.

| Test set | Clips | Sentence available in training pool | Sentence actually trained on |
| --- | ---: | ---: | ---: |
| Long recordings | 187 | 181 | 155 |
| "Fresh" multiword | 40 | 39 | 36 |

"Actually trained on" comes from replaying the seeded samplers up to the selected checkpoint. The replay matches the unique-clip count logged during training in all eight runs (four folds, two training stages). The fresh test used new recordings, but nearly all its sentences were familiar to the model.

**2. Most of the adapter's gain over zero-shot is fewer repetition loops.** Whisper sometimes repeats a phrase many times, so one clip can add hundreds of errors. Capping each clip's errors at its reference length limits that effect.

| 187 long clips | Zero-shot | Full-prompt LoRA | Change (95% interval) |
| --- | ---: | ---: | ---: |
| Standard WER | 68.2% | 39.8% | -28.4 points (-86.3 to +0.5) |
| Capped WER | 41.4% | 39.2% | -2.2 points (-5.8 to +1.2) |
| Clips above 100% WER | 18 | 5 | |
| Exactly correct clips | 38 | 43 | |

Without speaker M04, standard WER changes from 35.0% to 32.8% (-2.3 points, -6.5 to +1.5). These data do not show a reliable improvement in recognizing words. Fewer loops are still useful, but a decoding guard may achieve that without training.

**3. Memorized sentences are not shown to be the cause.** Capped WER improves by 2.2 points on trained sentences and 2.6 points on the 32 clips with untrained sentences. The second interval is wide (-14.7 to +7.5), and clips were not randomly assigned, so this neither proves nor rules out a memorization effect. Only a prompt-disjoint retraining run can test it.

**4. Free transcription cannot safely trigger actions yet.** The adapter makes at least one word error on 77% of the long clips. If any word error counted as a wrong action, a system aiming for at most 5% wrong actions would have to decline at least 76% of requests, however good its confidence score. The limit is `(error rate - target) / (1 - target)`. These clips are narrative sentences, not commands, and not every word error changes an action. The practical conclusion is to recognize a small personal command set directly, not to add a confidence threshold to open transcription.

## What was added

- `scripts/audit_prompt_overlap.py` reproduces every number above from committed files.
- `scripts/whisper_full_prompt_training.py --prompt-disjoint` removes training clips whose text equals, or is within 20% word edits of, validation or test sentences. It leaves 2,525, 1,902, 3,380 and 3,769 clips in folds 0-3. It saves to a separate folder and compares against the existing overlapping run.
- `tests/` and a GitHub workflow cover scoring, split disjointness, replay and the confirmation gate.

The disjoint option passed import and split checks. **It has not been trained**, because the corpus audio and model weights were not available where this audit ran. It also shrinks the pool, so a fair paper needs an overlapping control pool of the same size.

## Where this stands against recent work

| Work | Relevance |
| --- | --- |
| [Hui et al., 2024](https://arxiv.org/abs/2411.00980) | Already removes TORGO prompt overlap and reports that overlap overstates accuracy. **Prompt overlap is therefore not a novel claim for this project.** |
| [Systematic SAP study, Dec 2026](https://arxiv.org/abs/2612.13859) | 15.54% WER on the much larger Speech Accessibility Project corpus. Whisper Small on TORGO will not compete on WER alone. |
| [Voice-cloning augmentation, 2026](https://arxiv.org/abs/2606.19823) | 24-26% WER on TORGO with Whisper Medium. Test selection differs, so it is not directly comparable. |
| [Confidence-guided correction, 2025](https://arxiv.org/abs/2509.25048) | Already uses word confidence with an LLM for disordered speech. |
| [Conformal risk control](https://arxiv.org/abs/2208.02814) and [abstention feasibility](https://arxiv.org/abs/2606.29054) | Established methods for limiting error by declining to answer. The second supplies the bound used above. |
| [Vehicle command authorization, 2026](https://arxiv.org/abs/2609.19630) | Finds LLM decisions insufficient as the only safety check, which supports a separate rule-based gate. |
| [HeyJay! corpus, 2026](https://doi.org/10.1038/s41597-026-07497-5) | Atypical speech for spoken language understanding; closest found to this project's assistant task. |

## Recommended paper

**Question:** for a new dysarthric speaker, how many enrolment recordings are needed before a voice assistant can act with a stated limit on wrong actions, and how often must it ask for confirmation?

In the searches for this report, no paper was found that measures wrong *actions* under a risk limit for held-out dysarthric speakers. That is a promising gap, not proof of novelty; a systematic search is still needed. A journal submission would need:

1. A real command dataset from consenting dysarthric speakers, with ethics approval obtained before collection.
2. Per-command confidence, split by speaker into training, calibration and test groups. Eight TORGO speakers are too few to calibrate a guarantee for new speakers.
3. Baselines: zero-shot with a repetition guard, a larger Whisper model, LoRA, and direct command matching.
4. Primary outcomes fixed in advance: wrong-action rate, completed commands, and confirmations per command, each reported per speaker.
5. A second corpus for external validation.

Articulatory inversion should be a reported negative result, not the main claim: it reached r = 0.213 and did not improve recognition.

## Next steps, in order

1. Run the disjoint experiment on the machine that holds the corpus:
   ```bash
   for fold in 0 1 2 3; do
     .venv/bin/python scripts/whisper_full_prompt_training.py --fold "$fold" --prompt-disjoint
   done
   ```
2. Run zero-shot Whisper with the existing repetition guard on validation speakers. If it matches LoRA there, LoRA adds little.
3. Apply for the [Speech Accessibility Project data](https://speechaccessibilityproject.beckman.illinois.edu/conduct-research-through-the-project), which asks for a signed data use agreement and a one-page proposal, and check access to HeyJay!.
4. Start the ethics application and find a speech-language clinician or a local cerebral palsy, ALS or Parkinson's organization as a partner.
5. Build the product around a personal command set with visible confirmation. Test it with users before connecting real calls or messages.

## For client work

The strongest portfolio piece is a short demo: enrol a few phrases, speak one, see the interpreted action, confirm it. Until user testing exists, describe it as a research prototype and quote the capped and per-speaker figures beside the headline WER. Check the terms of TORGO and any other corpus before using adapters trained on them commercially.
