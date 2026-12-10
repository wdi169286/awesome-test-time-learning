# Research catalog

The 108 references are organized by primary research role. Each entry links
its primary source and available official implementation. Variant-level
learning goals appear in [the coding records](../review/task_goals.csv).
[The source ledger](../review/sources.csv) records inspected versions and coverage.

## Language models

| Reference | Year | Scope / reading focus | Links |
| --- | --- | --- | --- |
| **agenticttt** · Agentic-TTT: Training test-time policy for test-time training | 2026 | Source-trained selection of deployment adaptation, tools and reusable skills. | [Primary source](https://arxiv.org/abs/2610.12002v1) |
| **inplace** · In-Place Test-Time Training | 2026 | Learned local update targets inside an existing language-model interface. | [Primary source](https://arxiv.org/abs/2604.06169) |
| **miras** · It's All Connected: A Journey Through Test-Time Memorization, Attentional Bias, Retention, and Online Optimization | 2026 | A framework connecting memorization objectives, retention and online optimization. | [Primary source](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d55f39791f04745b2e0c8abebf3dd5d7-Abstract-Conference.html) |
| **tttdiscover** · Learning to Discover at Test Time | 2026 | Problem-specific learning from a continuous objective and candidate buffer. | [Primary source](https://proceedings.mlr.press/v306/yuksekgonul26a.html) |
| **mesanet** · MesaNet: Sequence Modeling by Locally Optimal Test-Time Training | 2026 | Regression statistics with a query-time memory solve. | [Primary source](https://arxiv.org/abs/2506.05233v2) |
| **seal** · Self-Adapting Language Models | 2026 | Source-learned production of self-edit data and update directives. | [Primary source](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6b41e04c41726e2a60e456d0a2b961ab-Abstract-Conference.html) · [Official code](https://github.com/Continual-Intelligence/SEAL) |
| **selfguided** · Self-Guided Test-Time Training for Long-Context LLMs | 2026 | Question-conditioned span selection before context-local fitting. | [Primary source](https://arxiv.org/abs/2607.09415) |
| **lact** · Test-Time Training Done Right | 2026 | Chunked nonlinear memory writes; the visual extension has its own interface. | [Primary source](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ffbfff81fb78e4bb558273b91e12e318-Abstract-Conference.html) |
| **tttntp** · Test-Time Training with Next-Token Prediction | 2026 | Next-token-oriented memory preparation and deployment residual solving. | [Primary source](https://aclanthology.org/2026.findings-emnlp.936/) |
| **titans** · Titans: Learning to Memorize at Test Time | 2026 | Neural memory with momentum and forgetting. | [Primary source](https://arxiv.org/abs/2501.00663) |
| **ttrl** · TTRL: Test-Time Reinforcement Learning | 2026 | Policy learning from sampled-answer agreement. | [Primary source](https://arxiv.org/abs/2504.16084v3) · [Official code](https://github.com/PRIME-RL/TTRL) |
| **ttsr** · TTSR: Test-Time Self-Evolving via Reflection | 2026 | Coupled Student/Teacher updates with diagnosed failures and persistent weakness memory. | [Primary source](https://arxiv.org/abs/2603.03297v3) |
| **atlas** · ATLAS: Learning to Optimally Memorize the Context at Test Time | 2025 | Optimization over a revised context history for test-time memory. | [Primary source](https://proceedings.mlr.press/v306/behrouz26b.html) |
| **ttte2e** · End-to-End Test-Time Training for Long Context | 2025 | Meta-prepared observed-token updates for long-context language modeling. | [Primary source](https://arxiv.org/abs/2512.23675v2) · [Official code](https://github.com/test-time-training/e2e) |
| **gateddelta** · Gated Delta Networks: Improving Mamba2 with Delta Rule | 2025 | Gated delta-rule state updates. | [Primary source](https://arxiv.org/abs/2412.06464) |
| **tlm** · Test-Time Learning for Large Language Models | 2025 | Observed-input perplexity fitting; distinguish pooled adaptation from online prediction. | [Primary source](https://proceedings.mlr.press/v267/hu25z.html) |
| **tttlayers** · Learning to (Learn at Test Time): RNNs with Expressive Hidden States | 2024 | Source-prepared linear or MLP inner learners used as recurrent sequence state. | [Primary source](https://proceedings.mlr.press/v267/sun25h.html) · [Official code](https://github.com/test-time-training/ttt-lm-pytorch) |
| **deltanet** · Parallelizing Linear Transformers with the Delta Rule over Sequence Length | 2024 | Delta-rule memory and sequence-parallel computation. | [Primary source](https://arxiv.org/abs/2406.06484) |
| **tttnn** · Test-Time Training on Nearest Neighbors for Large Language Models | 2024 | Adaptation using text selected by nearest-neighbor retrieval. | [Primary source](https://arxiv.org/abs/2305.18466) |
| **fewshotttt** · The Surprising Effectiveness of Test-Time Training for Few-Shot Learning | 2024 | Contextual support-sequence fitting; preserve support construction and answer access. | [Primary source](https://proceedings.mlr.press/v267/akyurek25a.html) · [Official code](https://github.com/adamzweiger/Fewshot-TTT) |
| **doctolora** · Doc-to-LoRA: Learning to Instantly Internalize Contexts | 2026 | Document-conditioned adapter generation through meta-learned context distillation. | [Primary source](https://proceedings.mlr.press/v306/charakorn26a.html) · [Official code](https://github.com/SakanaAI/doc-to-lora) |
| **texttolora** · Text-to-LoRA: Instant Transformer Adaption | 2025 | Task-description-conditioned LoRA generation with reconstruction and supervised training variants. | [Primary source](https://proceedings.mlr.press/v267/charakorn25a.html) · [Official code](https://github.com/SakanaAI/text-to-lora) |
| **fgttl** · Future-Gain Guided Test-Time Learning for Large Language Models | 2026 | Generated-token entropy adaptation with future-gain selection and uncertainty-dependent update strength. | [Primary source](https://proceedings.mlr.press/v306/bian26b.html) · [Official code](https://github.com/BianLangyu/FG-TTL) |


## Vision–language models

| Reference | Year | Scope / reading focus | Links |
| --- | --- | --- | --- |
| **judgettrl** · Beyond Majority Vote: Judge-Guided Test-Time Reinforcement Learning for Vision-Language Models | 2026 | Answer-policy adaptation using a source-trained correctness judge. | [Primary source](https://arxiv.org/abs/2611.36766v1) |
| **mit3** · Memory Internalization via Test-Time Training for Long-Video Understanding | 2026 | Video-specific internalization evaluated through later text-only questions. | [Primary source](https://arxiv.org/abs/2610.26910v1) |
| **pta** · Prototype-Based Test-Time Adaptation of Vision-Language Models | 2026 | Soft-confidence-weighted prototypes combined with text anchors. | [Primary source](https://proceedings.mlr.press/v306/huang26cc.html) |
| **ttavlmbench** · The Illusion of Progress? A Critical Look at Test-Time Adaptation for Vision-Language Models | 2026 | Broad evaluation of VLM adaptation against strong source and frozen references. | [Primary source](https://papers.nips.cc/paper_files/paper/2025/file/b57ddd8726c217a6fef9a48ce3e09ffd-Paper-Datasets_and_Benchmarks_Track.pdf) |
| **ttrsd** · TTRSD: Test-Time Reinforcement Learning with Self-Distillation for Vision-Language Models | 2026 | Cross-view self-distillation with updates restricted to visually sensitive tokens. | [Primary source](https://arxiv.org/abs/2609.33414v1) |
| **ttrv** · TTRV: Test-Time Reinforcement Learning for Vision Language Models | 2026 | Visual-answer policy learning from sampled-answer frequency. | [Primary source](https://arxiv.org/abs/2510.06783v2) |
| **ttabc** · What Drives Test-Time Adaptation for CLIP? A Controlled Empirical Study from a Update Perspective | 2026 | Controlled investigation of which update components account for CLIP adaptation gains. | [Primary source](https://arxiv.org/abs/2606.14299v2) |
| **dynaprompt** · DynaPrompt: Dynamic Test-Time Prompt Tuning | 2025 | Selection, admission and eviction of prompts in a changing visual stream. | [Primary source](https://proceedings.iclr.cc/paper_files/paper/2025/hash/8270bf9237b7d2c9a8dfce5488f000a4-Abstract-Conference.html) |
| **realisticvlm** · Realistic Test-Time Adaptation of Vision-Language Models | 2025 | Statistical adaptation under changes in class composition and stream correlation. | [Primary source](https://openaccess.thecvf.com/content/CVPR2025/html/Zanella_Realistic_Test-Time_Adaptation_of_Vision-Language_Models_CVPR_2025_paper.html) |
| **tda** · Efficient Test-Time Adaptation of Vision-Language Models | 2024 | Confidence-filtered positive and negative feature caches for contrastive predictions. | [Primary source](https://arxiv.org/abs/2403.18293) · [Official code](https://github.com/kdiAAA/TDA) |
| **zero** · Frustratingly Easy Test-Time Adaptation of Vision-Language Models | 2024 | Frozen view selection and voting as references for test-time prompt adaptation. | [Primary source](https://papers.nips.cc/paper_files/paper/2024/hash/e92cb6f981a2cacb2a710ecaa0d7b141-Abstract-Conference.html) |
| **tpt** · Test-Time Prompt Tuning for Zero-Shot Generalization in Vision-Language Models | 2022 | Separate unlabeled-view classification from support-defined Bongard-HOI concept induction. | [Primary source](https://arxiv.org/abs/2209.07511) · [Official code](https://github.com/azshue/TPT) |
| **difftpt** · Diverse Data Augmentation with Diffusions for Effective Test-time Prompt Tuning | 2023 | Diffusion-generated adaptation views with similarity filtering and entropy-based prompt fitting. | [Primary source](https://openaccess.thecvf.com/content/ICCV2023/html/Feng_Diverse_Data_Augmentation_with_Diffusions_for_Effective_Test-time_Prompt_Tuning_ICCV_2023_paper.html) · [Official code](https://github.com/chunmeifeng/DiffTPT) |
| **promptalign** · Align Your Prompts: Test-Time Prompting with Distribution Alignment for Zero-Shot Generalization | 2023 | Multimodal prompt updates constrained by layerwise proxy-source token statistics. | [Primary source](https://proceedings.neurips.cc/paper_files/paper/2023/hash/fe8debfd5a36ada52e038c8b2078b2ce-Abstract-Conference.html) · [Official code](https://jameelhassan.github.io/promptalign/) |
| **dmn** · Dual Memory Networks: A Versatile Adaptation Approach for Vision-Language Models | 2024 | Static labeled support and dynamic test history with distinct adaptation variants. | [Primary source](https://openaccess.thecvf.com/content/CVPR2024/html/Zhang_Dual_Memory_Networks_A_Versatile_Adaptation_Approach_for_Vision-Language_Models_CVPR_2024_paper.html) |
| **dpe** · Dual Prototype Evolving for Test-Time Generalization of Vision-Language Models | 2024 | Persistent visual/text prototypes with sample-specific entropy and alignment residuals. | [Primary source](https://arxiv.org/abs/2410.12790v1) · [Official code](https://github.com/zhangce01/DPE-CLIP) |


## Vision–language–action and robot foundation models

| Reference | Year | Scope / reading focus | Links |
| --- | --- | --- | --- |
| **memttt** · Mem-TTT: Plug-in Memory for Pretrained VLAs via Recall-Supervised Test-Time Training | 2026 | Historical-recall preparation followed by action-reader training. | [Primary source](https://arxiv.org/abs/2611.35793v1) |
| **ttvla** · On-the-Fly VLA Adaptation via Test-Time Reinforcement Learning | 2026 | Within-episode policy adaptation from learned visual progress feedback. | [Primary source](https://aclanthology.org/2026.acl-long.1863/) |
| **recastvla** · RecastVLA: From Past Interaction to Future Control with Adaptive Policy States | 2026 | A defined read/write schedule across action-generation calls. | [Primary source](https://arxiv.org/abs/2609.32155v1) |
| **robottt** · RoboTTT: Context Scaling for Robot Policies | 2026 | Source-prepared fast MLP history in a robot policy. | [Primary source](https://research.nvidia.com/labs/gear/robottt/) |
| **t3vf** · Test-Time Training for Visual Foresight Vision-Language-Action Models | 2026 | Future-visual prediction updates with action-variability-based timestep filtering. | [Primary source](https://arxiv.org/abs/2605.08215v2) |
| **tttvla** · TTT-VLA: Test-Time Latent Prompt Optimization for Vision-Language-Action Models | 2026 | State-grounded preparation followed by latent-prompt fitting from deployment observations. | [Primary source](https://arxiv.org/abs/2606.03127v1) |
| **t2mem** · T²Mem: Learning Test-Time Memory for Robotics | 2026 | Alternating preparation of memory and its action-policy reader. | [Primary source](https://arxiv.org/abs/2609.36720v1) |
| **vane** · VANE: Reliable Test-Time Training for Vision-Language-Action Models via Future Visual Representation Prediction | 2026 | Shadow prompt candidates, future-representation loss and guarded commitment. | [Primary source](https://arxiv.org/abs/2608.09448v2) |
| **wamttt** · WAM-TTT: Steering World-Action Models by Watching Human Play at Test Time | 2026 | Human-video steering of a world–action model; a related robot-model interface. | [Primary source](https://arxiv.org/abs/2607.06988v3) |
| **evolvevla** · EVOLVE-VLA: Test-Time Training from Environment Feedback for Vision-Language-Action Models | 2025 | Feedback-driven policy learning with repeated rollouts and longer horizons. | [Primary source](https://arxiv.org/abs/2512.14666v1) |

## Recursive and self-editing systems

| Reference | Year | Scope / reading focus | Links |
| --- | --- | --- | --- |
| **basersi** · BaseRSI: Recursive Self-Improvement of a Base Vision-Language Model via Training-Free Harness Internalization | 2026 | Visual harness internalization; distinguish the solver and evaluator roles. | [Primary source](https://arxiv.org/abs/2611.24578v1) |
| **ttrsi** · Beyond Self-Consistency: Recursive Self-Improvement at Test Time | 2026 | Updated reference generation changes later distillation evidence. | [Primary source](https://arxiv.org/abs/2611.30965v1) |
| **dgm** · Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents | 2026 | Agent-code evolution; distinguish task-agent gains from improvement-producer gains. | [Primary source](https://arxiv.org/abs/2505.22954v3) |
| **evarsi** · EVA-RSI: Recursive Self-Improvement of Video Evaluators for Judging Temporal Quality | 2026 | Recursive improvement of video evaluation under a declared supervision regime. | [Primary source](https://arxiv.org/abs/2611.23890v1) |
| **hyperagents** · Hyperagents | 2026 | Editable task and meta-agent artifacts. | [Primary source](https://arxiv.org/abs/2603.19461v2) |
| **physevo** · PhysEvo: Astra Can Act, Let It | 2026 | Retained robot diagnostic tools as an editable improvement producer. | [Primary source](https://arxiv.org/abs/2610.08995v1) |
| **aide2** · Recursive self-improvement of AI research agents | 2026 | Research-agent optimization with a separate question about improver effectiveness. | [Primary source](https://arxiv.org/abs/2609.26457v1) |
| **selfeditsearch** · Search over Self-Edit Strategies for LLM Adaptation | 2026 | Search over self-edit recipes and adaptation strategies. | [Primary source](https://arxiv.org/abs/2601.14532v1) |
| **waitinggodel** · Waiting for Gödel: Do Self-Improving Agents Improve at Improving? | 2026 | Initial/evolved editor comparisons on shared targets and editing budgets. | [Primary source](https://arxiv.org/abs/2612.06167v1) |
| **godelagent** · Gödel Agent: A Self-Referential Agent Framework for Recursively Self-Improvement | 2025 | A self-referential editable agent framework. | [Primary source](https://aclanthology.org/2025.acl-long.1354/) |
| **stop** · Self-Taught Optimizer (STOP): Recursively Self-Improving Code Generation | 2023 | An editable code-generation optimizer with recursive application. | [Primary source](https://openreview.net/forum?id=46Zgqo4QIU) |

## Mechanistic foundations and evaluation controls

| Reference | Year | Scope / reading focus | Links |
| --- | --- | --- | --- |
| **kvlinear** · Test-Time Training with KV Binding Is Secretly Linear Attention | 2026 | Assumptions connecting a memory write to its effective read computation. | [Primary source](https://proceedings.mlr.press/v306/liu26ae.html) |
| **vit3** · ViT³: Unlocking Test-Time Training in Vision | 2026 | Vision-only source/write coupling; keep its scope distinct from VLM answering. | [Primary source](https://arxiv.org/abs/2512.01643v2) |
| **deyo** · Entropy is not Enough for Test-time Adaptation: From the Perspective of Disentangled Factors | 2024 | Prediction changes under destructive transformations as a reliability signal. | [Primary source](https://whitesnowdrop.github.io/DeYO/) |
| **selfcorrect** · Large Language Models Cannot Self-Correct Reasoning Yet | 2024 | Prompt and feedback access matter when evaluating reasoning self-correction. | [Primary source](https://arxiv.org/abs/2310.01798v2) |
| **rotta** · Robust Test-Time Adaptation in Dynamic Scenarios | 2023 | Reliability-aware memory under temporally correlated target streams. | [Primary source](https://openaccess.thecvf.com/content/CVPR2023/html/Yuan_Robust_Test-Time_Adaptation_in_Dynamic_Scenarios_CVPR_2023_paper.html) |
| **sar** · Towards Stable Test-Time Adaptation in Dynamic Wild World | 2023 | Reliability filtering and robust optimization under dynamic conditions. | [Primary source](https://arxiv.org/abs/2302.12400) |
| **cotta** · Continual Test-Time Domain Adaptation | 2022 | Teacher averaging, augmentation and stochastic restoration. | [Primary source](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html) |
| **eata** · Efficient Test-Time Model Adaptation without Forgetting | 2022 | Selective entropy adaptation and anti-forgetting regularization. | [Primary source](https://proceedings.mlr.press/v162/niu22a.html) |
| **memo** · MEMO: Test Time Robustness via Adaptation and Augmentation | 2022 | Selected-input augmentation and marginal-entropy optimization. | [Primary source](https://arxiv.org/abs/2110.09506) |
| **tttmae** · Test-Time Training with Masked Autoencoders | 2022 | Masked reconstruction with source/readout compatibility. | [Primary source](https://arxiv.org/abs/2209.07522) |
| **contextcalibration** · Calibrate Before Use: Improving Few-shot Performance of Language Models | 2021 | A reference for label semantics and contextual prediction bias. | [Primary source](https://proceedings.mlr.press/v139/zhao21c.html) |
| **schlag2021** · Linear Transformers Are Secretly Fast Weight Programmers | 2021 | Fast-weight interpretations of linear attention. | [Primary source](https://proceedings.mlr.press/v139/schlag21a.html) |
| **tttpp** · TTT++: When Does Self-Supervised Test-Time Training Fail or Thrive? | 2021 | Auxiliary-task alignment and feature-distribution assumptions. | [Primary source](https://proceedings.neurips.cc/paper/2021/hash/b618c3210e934362ac261db280128c22-Abstract.html) |
| **tent** · Tent: Fully Test-time Adaptation by Entropy Minimization | 2020 | Entropy-based normalization adaptation. | [Primary source](https://arxiv.org/abs/2006.10726) |
| **sun2020** · Test-Time Training with Self-Supervision for Generalization under Distribution Shifts | 2020 | Joint source auxiliary preparation and deployment self-supervision. | [Primary source](https://proceedings.mlr.press/v119/sun20b.html) |
| **salimans2017es** · Evolution strategies as a scalable alternative to reinforcement learning | 2017 | Evolution-strategy reference for the bounded residual action study. | [Primary source](https://arxiv.org/abs/1703.03864) |
| **maml** · Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks | 2017 | Outer training prepares an initialization for subsequent learning. | [Primary source](https://proceedings.mlr.press/v70/finn17a.html) |
| **dynamic_eval** · Dynamic Evaluation of Neural Sequence Models | 2018 | Prediction-before-update adaptation to local sequence structure. | [Primary source](https://proceedings.mlr.press/v80/krause18a.html) |


## Benchmarks

| Reference | Year | Scope / reading focus | Links |
| --- | --- | --- | --- |
| **rmbench** · Rmbench: Memory-dependent robotic manipulation benchmark with insights into policy design | 2026 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/2603.01229v4) |
| **robomme** · RoboMME: Benchmarking and Understanding Memory for Robotic Generalist Policies | 2026 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://proceedings.mlr.press/v306/dai26c.html) · [Official code](https://github.com/RoboMME/robomme_benchmark) |
| **longbench2** · LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks | 2025 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://aclanthology.org/2025.acl-long.183/) |
| **simplerenv** · Evaluating real-world robot manipulation policies in simulation | 2024 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/2405.05941) · [Official code](https://github.com/simpler-env/SimplerEnv) |
| **math500** · Let's verify step by step | 2024 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/2305.20050) · [Official code](https://github.com/openai/prm800k) |
| **mmmu** · Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi | 2024 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://openaccess.thecvf.com/content/CVPR2024/html/Yue_MMMU_A_Massive_Multi-discipline_Multimodal_Understanding_and_Reasoning_Benchmark_for_CVPR_2024_paper.html) |
| **ruler** · RULER: What's the Real Context Size of Your Long-Context Language Models? | 2024 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://openreview.net/forum?id=kIoBbc76Sy) |
| **bbh** · Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them | 2023 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/2210.09261) |
| **libero** · LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning | 2023 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://proceedings.neurips.cc/paper_files/paper/2023/hash/8c3c666820ea055a77726d66fc7d447f-Abstract-Datasets_and_Benchmarks.html) · [Official code](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| **vsr2023** · Visual Spatial Reasoning | 2023 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://aclanthology.org/2023.tacl-1.37/) |
| **bongardhoi** · Bongard-hoi: Benchmarking few-shot visual reasoning for human-object interactions | 2022 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/2205.13803) |
| **imageneta** · Natural adversarial examples | 2021 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://openaccess.thecvf.com/content/CVPR2021/html/Hendrycks_Natural_Adversarial_Examples_CVPR_2021_paper.html) |
| **imagenetr** · The many faces of robustness: A critical analysis of out-of-distribution generalization | 2021 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/2006.16241) · [Official code](https://github.com/hendrycks/imagenet-r) |
| **arc** · On the measure of intelligence | 2019 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/1911.01547) · [Official code](https://github.com/fchollet/ARC-AGI) |
| **cifar101** · Do CIFAR-10 Classifiers Generalize to CIFAR-10? | 2018 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://arxiv.org/abs/1806.00451) |
| **imagenet** · Imagenet large scale visual recognition challenge | 2015 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://doi.org/10.1007/s11263-015-0816-y) |
| **pets2012** · Cats and dogs | 2012 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://www.robots.ox.ac.uk/~vgg/data/pets/) |
| **cifar10** · Learning Multiple Layers of Features from Tiny Images | 2009 | Benchmark resource; evaluation access and split depend on the declared protocol. | [Primary source](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf) |

## Related surveys and evaluation reviews

| Reference | Year | Scope / reading focus | Links |
| --- | --- | --- | --- |
| **ttisurvey** · A Survey on Self-Improving Test-Time Intelligence: Feedback-Driven Adapting, Learning, and Scaling at Inference | 2026 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://arxiv.org/abs/2609.01679v1) |
| **rsiaudit** · Auditing the Product, Not the Recursion: The Evaluation Evidence Behind Recursive Self-Improvement Claims | 2026 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://arxiv.org/abs/2610.27610v1) |
| **reliableevolutionsurvey** · Diving into Reliable Self-Evolving Agents: A Survey | 2026 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://www.preprints.org/manuscript/202609.0913/v1) |
| **staticsurvey** · From Static to Adaptive Inference: A Survey on Test-Time Learning | 2026 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://doi.org/10.1111/exsy.70446) |
| **rsievidencesurvey** · Recursive Self-Improvement in AI: A Survey | 2026 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://www.preprints.org/manuscript/202609.2680/v1) |
| **rsiloopsurvey** · Recursive Self-Improvement in AI: From Bounded Self-Refinement to Autonomous Research Loops | 2026 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://arxiv.org/abs/2607.07663v1) |
| **agentimprovesurvey** · Self-Improvements in Modern Agentic Systems: A Survey | 2026 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://arxiv.org/abs/2607.13104v1) |
| **ttasurvey** · A Comprehensive Survey on Test-Time Adaptation Under Distribution Shifts | 2025 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://link.springer.com/article/10.1007/s11263-024-02181-w) |
| **ttssurvey** · A Survey on Test-Time Scaling in Large Language Models: What, How, Where, and How Well? | 2025 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://arxiv.org/abs/2503.24235v3) |
| **ottasurvey** · In Search of Lost Online Test-Time Adaptation: A Survey | 2025 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://link.springer.com/article/10.1007/s11263-024-02213-5) |
| **rewardssurvey** · Sailing by the Stars: A Survey on Reward Models and Learning Strategies for Learning from Rewards | 2025 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://arxiv.org/abs/2505.02686v2) |
| **beyondsurvey** · Beyond Model Adaptation at Test Time: A Survey | 2024 | Complementary review; consult its stated model and evaluation scope. | [Primary source](https://arxiv.org/abs/2411.03687) |
