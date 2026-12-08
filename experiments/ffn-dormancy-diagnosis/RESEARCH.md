# Research note: diagnosing FFN activation dormancy

## Scope and evidence boundary

This note gathers external scientific motivation for interpreting activation-frequency measurements, ablations, update evidence, and sample uncertainty in the MiniPLE FFN dormancy analysis. The sources below study other architectures, activations, training regimes, tasks, and scales. They motivate questions and methods; they do **not** establish that MiniPLE ReLU² channels are dead, useful, specialized, harmful, or causally important.

For this note, distinguish:

- **Low observed activation frequency**: an empirical statistic on a specified sample, threshold, checkpoint, and token-position set.
- **Persistent dormancy**: evidence across representative held-out documents or distributions and, if making a training claim, across relevant checkpoints/updates.
- **Causal contribution**: a change in an explicitly specified outcome after a specified intervention. A one-channel ablation estimates that intervention's effect in that context; it does not prove a unique semantic role or global necessity.
- **Learning/update status**: gradients and parameter deltas during training. An activation snapshot alone does not establish whether a channel can or does learn.

## 1. Activation frequency and context specialization

### Voita, Ferrando, and Nalmpantis (2024)

**Full citation:** Elena Voita, Javier Ferrando, and Christoforos Nalmpantis. “Neurons in Large Language Models: Dead, N-gram, Positional.” *Findings of the Association for Computational Linguistics: ACL 2024*, pp. 1288–1301, 2024. The arXiv preprint first appeared as arXiv:2309.04827 (2023); cite the final ACL 2024 paper here. [ACL paper and metadata](https://aclanthology.org/2024.findings-acl.75/) · [arXiv record](https://arxiv.org/abs/2309.04827)

**Task and scale:** Descriptive analysis of FFN intermediate neurons in pretrained OPT models from 125M through 66B parameters. They count ReLU nonzero activations on diverse text and analyze selected units' token, n-gram, positional, and residual-stream update patterns.

**Relevant result:** Many units in early layers never activated on their observed corpus, and many other early FFN units behaved as token/n-gram detectors; activation patterns could also be position-sensitive. Their “dead” label is tied to never firing on their analyzed collection, not a proof of zero activation over every possible input. The paper's own explanation relies on ReLU's exact zero/nonzero property. This is useful precedent for measuring frequency and conditional patterns, but MiniPLE's ReLU² output is positive for every strictly positive preactivation and can have small nonzero values: frequency threshold and magnitude are separate axes. A thresholded ReLU² frequency should therefore be reported with its threshold, in addition to raw activation distributions and document-conditioned rates.

### Gurnee et al. (2024)

**Full citation:** Wes Gurnee, Neel Nanda, Matthew Pauly, Katherine Harvey, Dmitrii Troitskii, and Dimitris Bertsimas. “Finding Neurons in a Haystack: Case Studies with Sparse Probing.” *International Conference on Learning Representations (ICLR) 2024*. arXiv:2305.01610, first posted 2023; use the ICLR 2024 version as the publication version. [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/f90338be8ad676ee02cc32d239fc40e7-Paper-Conference.pdf) · [arXiv record](https://arxiv.org/abs/2305.01610)

**Task and scale:** Sparse probes localized linguistic, contextual, code, document-source, and factual features in seven language models spanning 70M–6.9B parameters, using over 100 features across ten feature collections.

**Relevant result and limit:** They report both seemingly dedicated middle-layer neurons for some high-level contextual features and early-layer features represented by sparse combinations of polysemantic neurons. They explicitly caution that conclusive monosemanticity claims remain methodologically out of reach, and that inspecting only top activating examples can mislead. This supports checking rates conditioned on document/topic/context strata and examining broader held-out samples; a pooled mean or a few maxima cannot establish context specialization. A probe detects decodable information, not by itself causal use of that information.

## 2. Causal ablation and feature-importance limits

### Zhang and Nanda (2023; published 2024)

**Full citation:** Fred Zhang and Neel Nanda. “Towards Best Practices of Activation Patching in Language Models: Metrics and Methods.” arXiv:2309.16042, submitted September 2023; published at the International Conference on Learning Representations (ICLR) 2024. [ICLR OpenReview record](https://openreview.net/forum?id=Hf17y6u9BC) · [arXiv version](https://arxiv.org/abs/2309.16042)

**Task and scale:** Methodological experiments on localization and circuit discovery, including factual recall in GPT-2 XL / GPT-J and the indirect-object-identification circuit in GPT-2 Small.

**Relevant result:** Localization outcomes changed with corruption procedure, outcome metric, token choice, and whether components were intervened on singly or in windows. Some corruption choices moved activations off-distribution; probability and logit-difference metrics could emphasize different effects. This warns against treating one counterfactual ablation number as a context-free “importance” score. For MiniPLE, specify the edited tensor/value, token positions, evaluation population, outcome (for example, frozen full-vocabulary next-token CE), and whether other units remain fixed; report per-document paired changes and uncertainty. A large activation/output perturbation is not automatically a quality improvement or degradation unless measured on the defined task outcome.

### Gurnee et al. (2024), interpretation limits

The same sparse-probing study found representation in superposition and cases where an apparently feature-specific neuron became broader when examined over more text. It warns that max-activating examples can produce interpretability illusions and that sparse predictivity alone does not settle whether a component is used downstream. See the [ICLR paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/f90338be8ad676ee02cc32d239fc40e7-Paper-Conference.pdf), especially its feature-verification discussion. Thus, counterfactual channel ablation can establish a local intervention effect on the chosen examples and metric, while redundancy, compensation, interactions, and context variation still limit broader claims about a channel's semantic identity or necessity.

## 3. Gradient and optimizer-update evidence

### Dewulf et al. (2026), Aurora (preprint v1)

**Full citation:** Alec Dewulf, Dhruv Pai, Li Yang, Ashley Zhang, and Ben Keigwin. “Aurora: A Leverage-Aware Spectral Optimizer.” arXiv:2606.27715v1, submitted June 26, 2026; the record identifies this as a 30-page preprint, with no peer-reviewed venue listed. [arXiv v1 and metadata](https://arxiv.org/abs/2606.27715) · [paper PDF](https://arxiv.org/pdf/2606.27715) · [author research blog](https://blog.tilderesearch.com/blog/aurora)

**Task and scale:** The paper studies neuron-level update imbalance under Muon and proposes Aurora/U-NorMuon to balance updates to tall MLP input-projection matrices. Its main language-model experiments use 340M and 1.1B parameter transformers pretrained for 100B NemotronCC v2 tokens with 4096-token context; Appendix B repeats the 340M analysis with ReLU² and reports matching qualitative results, including persistent low leverage in Muon and more uniform leverage under U-NorMuon. The appendix's plotted 1.1B ReLU² example has 5,632 hidden units per layer. Its post-hoc transfer analysis on an 8.3B GeGLU model uses 1,000 accumulated momentum steps, checking every 100 steps; its thresholds (leverage below 1% of uniform in both up/gate matrices and activation RMS below 5% of the layer median) were selected for that study, not validated for MiniPLE.

**Relevance and limits for MiniPLE:** This makes optimizer-update evidence a priority, not an optional add-on: MiniPLE uses Muon for its tall `fc1.weight` of shape `[3072, 640]`, whose rows correspond to hidden channels. Measure both the channel's activation and its `fc1` row gradient/momentum, Muon leverage, and realized row update over training windows/checkpoints. The `fc2.weight` has shape `[640, 3072]`, is wide, and its corresponding channel is a column; the tall-row mechanism does not transfer directly, so measure its column gradient and actual update separately. The paper's results are a strong, architecture-relevant hypothesis because it includes ReLU², but its model scale, optimizer details, training corpus, and implementation differ from MiniPLE. It does not establish that MiniPLE has low-leverage rows or that an optimizer intervention would improve MiniPLE's loss.

### ReLU² derivative: an analytic distinction, not an external empirical result

For MiniPLE's squared ReLU, let `h(z) = max(0, z)^2`. Then `dh/dz = 2 max(0, z)`: an exactly negative preactivation has zero activation-path derivative, while a positive but small preactivation has a small derivative. This makes binary activity alone insufficient to characterize the gradient signal. The parameter gradients also depend on downstream error and the corresponding input; exact zeros at a fixed input do not show whether the channel receives gradients on other inputs. Optimizer state, weight decay, and the actual parameter delta further affect whether a nominally low-gradient unit changes. These are chain-rule/optimizer facts to check in MiniPLE itself, not evidence supplied by the external papers below.

### Voita et al. (2024), forward contribution vs learning

Voita et al. analyze how an active OPT ReLU neuron contributes its second-layer weight row to the residual stream and study the direction/content of that update. This is a **forward-pass** residual update, not the gradient or training-time optimizer update to the neuron's parameters. Do not conflate their FFN “update” terminology with evidence that a MiniPLE parameter changed or was trainable. [Paper](https://aclanthology.org/2024.findings-acl.75/)

### Sokar et al. (2023)

**Full citation:** Ghada Sokar, Rishabh Agarwal, Pablo Samuel Castro, and Utku Evci. “The Dormant Neuron Phenomenon in Deep Reinforcement Learning.” *Proceedings of the 40th International Conference on Machine Learning*, Proceedings of Machine Learning Research 202:32145–32168, 2023. The arXiv preprint was submitted February 24, 2023 and last revised June 13, 2023 (v2); cite the ICML 2023 proceedings version here. [PMLR paper and metadata](https://proceedings.mlr.press/v202/sokar23a.html) · [arXiv v2](https://arxiv.org/abs/2302.12902v2)

**Task and scale:** Empirical study of low-activation (“dormant”) hidden units during training across deep-RL algorithms and environments, with a ReDo intervention that reinitializes dormant units and their optimizer state. It is not a language-model study.

**Relevant result and limit:** The authors connect low activity with reduced expressivity/adaptation in their RL settings, and report that ReLU units can have zero gradients when saturated at zero. They also report that the dormant-neuron phenomenon persists to some degree with a different activation. This motivates pairing activation measurements with gradients and parameter deltas and treating any proposed fix as a separate outcome experiment. It does not show that low-frequency MiniPLE ReLU² channels have zero gradients, impair language-model loss, or benefit from reinitialization. Verify the exact optimizer behavior and the matching MiniPLE parameter groups before drawing update conclusions.

**Practical update record for a later authorized analysis:** For the same named channels, log over multiple training checkpoints and representative batches (a) thresholded activation frequency and raw positive-value quantiles, (b) preactivation distribution, (c) gradient norms for first-layer weights/bias and second-layer outgoing row before the optimizer step, (d) parameter delta after the step, and (e) optimizer-state behavior. Separate weight-decay-only changes from gradient-driven changes if the optimizer applies decoupled weight decay. This is a proposed measurement checklist, not a result or permission to train.

## 4. Sample design and document-level uncertainty

### Field and Welsh (2007)

**Full citation:** C. A. Field and A. H. Welsh. “Bootstrapping clustered data.” *Journal of the Royal Statistical Society: Series B (Statistical Methodology)* 69(3), 369–390, 2007. [Publisher record and DOI](https://doi.org/10.1111/j.1467-9868.2007.00593.x)

**Task and scale:** Statistical-methods paper on nonparametric and model-based bootstrap procedures for one-way clustered data, with theory and simulations; it is not an NLP or neural-network experiment.

**Relevant result:** Bootstrap consistency depends on the assumed cluster/data model; their analysis supports cluster resampling under the transformation and random-effects models considered. The key design implication is that correlated observations should not automatically be treated as independent resampling units. For token-level measurements drawn from contiguous text, tokens/windows in one document are nested and likely dependent. If the intended population is documents, sample and bootstrap whole documents (preserving all selected windows/tokens within each sampled document) and compute paired candidate-minus-control document summaries. State the target population and any stratification explicitly.

### Koehn (2004)

**Full citation:** Philipp Koehn. “Statistical Significance Tests for Machine Translation Evaluation.” *Proceedings of EMNLP 2004*, pp. 388–395, 2004. [ACL Anthology paper and metadata](https://aclanthology.org/W04-3250/) · [PDF](https://aclanthology.org/W04-3250.pdf)

**Task and scale:** Empirical calibration of paired bootstrap significance tests for MT metrics using sentence-aligned system outputs, including comparisons across test-set sizes and much larger reference sets.

**Relevant result and limit:** The paper demonstrates paired resampling for comparing two systems on matched evaluation units and studies how conclusion reliability varies with sample size and effect size. Its experimental resampling unit is sentence/segment; it does not validate treating correlated windows from the same source document as independent. For the dormancy analysis, preserve pairing between model/control outputs on the same sampled texts, but use document as the resampling unit when the corpus contains multiple windows per document.

### Recommended sample structure for this question

- Define the estimand before sampling: e.g., average per-document proportion of tokens above a stated ReLU² threshold, or paired per-document CE change after a specified channel intervention. These are different outcomes and answer different questions.
- Draw a reproducible random sample of documents from the fixed corpus, optionally stratified by source/domain or document-length bands if those strata are in scope. Sample documents first, then select token windows within each document according to a fixed rule. Avoid treating adjacent windows as independent replicates.
- Keep all candidate/control measurements paired on identical documents, token positions, and targets. Summarize within each document first; report the number of documents, tokens/windows per document, stratum counts, and exclusions.
- Quantify uncertainty by resampling documents as clusters; if few documents are available, report that limitation and avoid strong population-level claims. The bootstrap represents corpus-sampling uncertainty conditional on this checkpoint and analysis pipeline; it does not capture seed/training-run variability.
- Inspect heterogeneity across documents and strata as well as a pooled statistic. Rare contexts may be masked by a low overall rate; conversely, one long/repetitive document can dominate a token-pooled rate.

## MiniPLE-specific conclusion

External work establishes that FFN activation sparsity and contextual specialization occur in some ReLU language models, and that interpreting them requires more than activation counts. It also shows intervention results depend on the precise causal protocol and that clustered observations call for cluster-aware uncertainty. None of these sources validates the existing MiniPLE ReLU² thresholds or turns its fixed-panel statistics/counterfactual output perturbations into population estimates, persistent dormancy, optimizer inactivity, semantic specialization, or a training-quality effect. Those claims require measurements matched to MiniPLE's activation, corpus sampling unit, optimizer, checkpoint, and frozen evaluation protocol.

\r\n