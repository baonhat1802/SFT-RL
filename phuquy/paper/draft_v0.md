# Draft v0 — Capstone write-up (ICLR template)

> **[Ghi chú chung]** Bản nháp để góp ý, chưa phải LaTeX. Phần thân viết tiếng Anh theo văn phong ICLR. Các khối `> [Ghi chú]`
> (tiếng Việt) là chỗ cần bạn quyết định hoặc chỗ số liệu chưa khớp. Các khối `> [Ý tưởng thêm]` là ý mình đề xuất thêm vào bài.
> Nguồn số liệu: `FP.pdf` (nhóm), `exp2_script.md` + slide 5–6 `mid-capstone.pptx` (cặp phản thực tế), `research/STATE.md` và
> `research/mentor_updates.md` (các phép chẩn đoán). Chưa chạy thêm thí nghiệm nào cho bản nháp này.

---

## Title

**Supervised Fine-Tuning on Expert Solutions Optimizes an Implicit Reward That Only Partly Reflects Correctness** (chốt 18/12;
đã bỏ tiêu đề kiểu khẩu hiệu và kiểu "On the …" không có mệnh đề)

> [Ghi chú] Câu chuyện của cả bài: lời giải mẫu có ích khi model học **tác dụng** của nó (điều gì làm bài
> giải đúng), và có hại khi model học **văn bản** của nó. Về toán: SFT = policy gradient với phần thưởng ngầm $\rho = q/\pi$;
> $\rho$ tách chính xác thành phần tỉ lệ với phần thưởng thật và phần dư $\varepsilon$ không mang thông tin về độ đúng (§3.3).
> Với lời giải đúng của chính model thì $\varepsilon = 0$ (SFT = RL); với lời giải mẫu thì $\varepsilon$ gom mọi khác biệt của
> phân phối thầy so với trò. Hai phương pháp đều thay $\rho$ bằng một trọng số rút ra từ phần thưởng.

---

## Abstract

Reinforcement learning with verifiable rewards improves the mathematical reasoning of language models, but such training receives
no signal from problems on which every sampled solution fails. Expert solutions could fill this gap, and supervised fine-tuning on expert
solutions, alone or before reinforcement learning, is the standard way to use expert data. The effect of this fine-tuning, however, depends on how the expert
data relate to the student. In the setting studied here, where a small base model is trained on short solutions written by a stronger model,
supervised fine-tuning lowers accuracy, and a supervised stage before reinforcement learning ends below reinforcement learning
alone. To explain this failure, we view supervised fine-tuning as a policy gradient. Under this view, supervised
fine-tuning on solutions drawn from another distribution maximises an implicit reward, namely the likelihood ratio between that
distribution and the student. This implicit reward splits exactly into a term proportional to the verifiable reward and a residual
that carries no information about correctness. On the student's own correct solutions, the residual vanishes, so supervised
fine-tuning reduces to reinforcement learning. On expert solutions, by contrast, the residual records every way in which the expert
distribution departs from the student, and much of this departure stems from information that the student never observes. Gradient measurements
confirm that this residual dominates the update in the present setting. Consequently, an expert solution should enter training
with a weight derived from the reward, rather than with the implicit weight of imitation. We put this principle into practice
with two methods that differ in where the weight comes from. Counterfactual pairs derive the weight from the expert text itself: each
expert solution is contrasted with a copy that differs only in one intermediate value, so that the terms of all shared tokens
cancel and only the correct value is reinforced. Forced Prefix instead derives the weight from the student's own rollouts: when
the model fails a problem, the opening of the expert solution is added to the rollouts, and the supervised loss on this opening is weighted by the
student's advantage for the opening, measured as the gain in success rate that the opening produces. Both methods train in a
single phase alongside reinforcement learning and remain stable. In experiments, the two methods match reinforcement learning alone and
clearly outperform two-stage training; in addition, counterfactual pairs produce shorter solutions, and Forced Prefix reduces its
own supervised signal as training progresses. Finally, an analysis of problems that the model never solves shows that an
intermediate result of the expert solution, inserted into a failed attempt, changes the outcome far more often than an opening
hint, which points to the next design step.

> [Ghi chú] Abstract không có số, theo yêu cầu cũ của bạn. Câu "match reinforcement learning alone" là trung thực với cả hai
> bảng (mỗi phương pháp so với GRPO trong chuẩn của chính nó, xem §5.1).

---

## 1 Introduction

Reinforcement learning with verifiable rewards (RLVR) (Lambert et al., 2024; Guo et al., 2025), usually implemented with Group
Relative Policy Optimization (GRPO) (Shao et al., 2024), has become the standard way to improve mathematical reasoning after pre-training. For each problem, GRPO samples several
solutions and raises the probability of those that score above the group mean. As a consequence, the update depends entirely on
the model's own successes: when all sampled solutions to a problem are incorrect, the group carries no learning signal, and the
problem contributes nothing to training (Yu et al., 2025).

A natural remedy is to draw on expert solutions, which many training sets already provide for every problem. The usual way to do
so is supervised fine-tuning (SFT), applied either before RL (Guo et al., 2025) or mixed with RL (Yan et al., 2025; Fu et al.,
2025). Whether SFT actually helps, however, depends strongly on the expert data. On the one hand, distilling long reasoning traces
into a model before RL is a strong recipe (Guo et al., 2025; Limozin et al., 2026). On the other hand, several studies report the
opposite outcome. For instance, models with 3B parameters or fewer do not reliably improve from long chain-of-thought data or from
much larger teachers, and instead learn better from shorter solutions or smaller teachers (Li et al., 2025). Similarly, across
hundreds of SFT-then-RL runs, a higher score after SFT does not predict a higher score after RL; in some cases, RL started from a
stronger SFT model ends below RL started from the base model, and SFT on short examples alone scores well before RL but worse
after RL (Kang et al., 2026). The same pattern appears in vision-language reasoning, where SFT before GRPO raises the starting
point but lowers the final ceiling by narrowing exploration (Chen et al., 2025). Beyond these reasoning benchmarks, SFT tends to
fit its training data while RL generalizes (Chu et al., 2025), and on-policy RL stays closer to the base model and forgets less
than SFT at equal task accuracy (Shenfeld et al., 2026). Yet SFT can match RL when its data source and scale are chosen
appropriately (arXiv 2611.14912). Taken together, these results indicate that the outcome of SFT depends not only on whether the
expert data are correct, but also on how the expert data relate to the student.

Our setting falls on the unfavourable side of this divide. We train a 3B base model on a dataset in which each problem comes with
one short solution written by a stronger model. Under these conditions, SFT on the expert solutions lowers accuracy on every
benchmark in two independent pipelines, and SFT followed by GRPO ends below GRPO alone. Since the expert solutions are correct,
this failure calls for an explanation. The studies above document when SFT fails and even propose empirical predictors of the
outcome after RL (Kang et al., 2026). However, these studies do not explain, at the level of the update itself, why the same recipe
succeeds with some expert data and fails with others. In this paper, we provide such an explanation, and the explanation covers
both cases.

> [Ghi chú — trích dẫn, đã kiểm bằng web 18/12] Li et al. 2025 = "Small Models Struggle to Learn from Strong Reasoners",
> arXiv 2502.12143, ACL Findings 2025. Kang et al. 2026 = "Quagmires in SFT-RL Post-Training: When High SFT Scores Mislead and
> What to Use Instead", arXiv 2510.01624, ICLR 2026 (Meta + Virginia Tech; có kết quả "short-only SFT tốt trước RL nhưng tệ sau
> RL" — khớp thẳng với dữ liệu Luna ngắn của mình). Chen et al. 2025 = "SFT or RL? An Early Investigation into Training R1-Like
> Reasoning Large Vision-Language Models", arXiv 2504.11468 (cần kiểm tên tác giả đầu). Chu et al. 2025 = "SFT Memorizes, RL
> Generalizes", arXiv 2501.17161, ICML 2025. Shenfeld et al. 2026 = "RL's Razor", arXiv 2509.04259, ICLR 2026. "Rethinking 'RL
> Generalizes, SFT Memorizes': The Role of SFT Data", arXiv 2611.14912 (cần tên tác giả). CHƯA kiểm bằng web, chỉ theo trí nhớ:
> Yan et al. 2025 = LUFFY (arXiv 2504.14945); Fu et al. 2025 = SRFT (arXiv 2506.19767).
> Đoạn 1 (đã kiểm bằng web): Lambert et al. 2024 = "Tülu 3: Pushing Frontiers in Open Language Model Post-Training", arXiv
> 2411.15124 (bài đặt tên RLVR). Guo et al. 2025 = DeepSeek-R1, arXiv 2501.12948, Nature 645:633–638 (2025). Shao et al. 2024 =
> DeepSeekMath, arXiv 2402.03300 (bài giới thiệu GRPO). Yu et al. 2025 = DAPO, arXiv 2503.14476 ("dynamic sampling" bỏ nhóm toàn
> đúng/toàn sai vì advantage bằng 0 → không có gradient; nên mở §3 bản HTML để trích đúng câu). Có thể thêm BREAD (2506.17211)
> ở cùng chỗ vì bài đó nhắm đúng câu khó mà mọi rollout đều sai. BRIDGE (2509.06948) cũng báo cold-start kém RL-zero trên Llama 3B, nhưng không trích theo nhận định trước của bạn.
> Câu định vị đóng góp: văn liệu có ĐẠI LƯỢNG DỰ ĐOÁN thực nghiệm (Kang et al.: loss trên tập giữ ngoài, Pass@large-k) nhưng
> chưa có giải thích ở mức cơ chế cập nhật; phép tách ρ = phần theo r + ε ở §3.3 là giải thích đó. Nên thêm một câu ở §3.4 so
> ‖g_ε‖/‖g_SFT‖ với đại lượng của Kang et al. nếu kịp đo (cùng dự đoán hay không).

Our explanation starts from a simple identity. For a student $\pi$ and expert data drawn from a distribution $q$, the SFT
gradient $\mathbb{E}_{y\sim q}[\nabla\log\pi(y\mid x)]$ equals $\mathbb{E}_{y\sim\pi}[\rho(x,y)\,\nabla\log\pi(y\mid x)]$ with
$\rho = q/\pi$. In other words, SFT is a policy gradient whose reward is the likelihood ratio $\rho$. Building on this identity,
Section 3 shows that $\rho$ splits exactly into a term proportional to the verifiable reward and a residual that is uncorrelated
with correctness. The size of this residual then determines whether imitation helps. When $q$ is the student's own distribution
restricted to correct solutions, the residual is zero, and SFT coincides with RL. When $q$ is instead an expert that conditions on
information the student lacks, the residual records every other departure of $q$ from $\pi$, and nothing constrains the residual
to agree with the reward. Our gradient measurements on the initial model confirm that, for the expert data used here, the residual
dominates: every token class of the expert text, the computational skeleton without prose, and even solutions that the student
writes after seeing a hint transfer at or below zero to the reward gradient. Conversely, the same view suggests why imitation
succeeds elsewhere, since expert data that lie closer to the student's distribution carry a smaller residual.

This diagnosis leads to a simple principle: **an expert solution should enter training with a weight derived from the reward, not
with the implicit weight $\rho$ that imitation assigns to the solution.** Under this principle, the expert text serves only as a direction
of update, while the reward decides how strongly to follow that direction. We develop two methods that apply the principle in
complementary ways: the first derives the weight from the expert text itself, and the second from the student's own
rollouts.

- **Counterfactual pairs** compare the expert solution with a minimally altered copy of itself. Specifically, the copy changes one
  intermediate value and keeps every other token, and a bounded contrastive loss raises the likelihood of the correct copy relative
  to the altered one. Because the two copies share every token except the edited values, the gradient terms of the shared tokens,
  which carry the residual of the implicit reward, cancel in the contrast. What remains is a signal concentrated on the values
  that decide correctness.
- **Forced Prefix (FP)**, in contrast, compares the model with and without access to the expert solution. Whenever the model
  fails a problem, part of the rollout budget continues from the opening of the expert solution. The SFT weight on this opening is
  then set to the student's own advantage for the opening, estimated as the gain in success rate that the opening produces on the
  same problem at the current step and clipped at zero. In this way, the supervised term becomes advantage-weighted imitation,
  whose strength is set by the reward rather than by a fixed schedule.

Both methods add the expert signal to GRPO within a single training phase. We evaluate both methods on the same model (Qwen2.5-3B with
LoRA) and the same training set of curated MATH problems.

**Contributions.**

1. An exact decomposition of the SFT gradient into a reward-aligned policy gradient and a residual driven by the part of the
   expert–student likelihood ratio that is unrelated to correctness, together with gradient measurements showing that this residual
   dominates for short expert solutions on a small base model, and a mediation analysis of where along a solution the expert
   information acts.
2. Counterfactual pairs, a bounded contrastive objective that learns the correct values of expert solutions while cancelling the
   residual carried by the tokens that the correct and altered copies share.
   Inside GRPO, it trains stably, shortens solutions without an explicit length penalty, and preserves accuracy where a placebo pair
   loses it.
3. Forced Prefix, a single-phase combination of SFT and RL in which the SFT weight on an expert prefix is the student's own
   measured advantage for that prefix.
   On the same data, Forced Prefix matches GRPO, outperforms two-stage SFT followed by GRPO, and anneals its own supervised signal without a schedule.
4. An analysis of problems that the model never solves, showing that the next intermediate result of the expert solution, inserted
   into a failed attempt, turns a large share of failures into successes where an opening hint or a placebo does not. The result
   identifies where expert information should enter the next generation of methods.

> [Ghi chú] Intro và danh sách đóng góp chỉ nêu kết quả. Các điểm yếu (lợi thế @512 của cặp phản thực tế trùng với phạt độ dài;
> FP chưa giúp khi bài có prefix cũng sai hết) để ở §5 và §7, theo quy ước cũ.

> [Ghi chú] Thứ tự 2 phương pháp: mình đặt cặp phản thực tế trước vì nó đi thẳng từ chẩn đoán "phần dư của phần thưởng ngầm". Nếu nhóm
> muốn FP là phương pháp chính (số tốt hơn, là kết quả của cả nhóm) thì đảo lại: FP là phương pháp chính, cặp phản thực tế là phân
> tích "phần có tác dụng vs phần lệch" giải thích vì sao FP chỉ SFT trên prefix ngắn và để trò tự viết phần sau. Cần bạn chọn.

---

## 2 Related Work

**Two-stage and single-stage combinations of SFT and RL.** The standard pipeline runs SFT and then RL. To avoid two separate
stages, several works mix the two objectives in a single stage: LUFFY adds off-policy expert traces to the GRPO group (Yan et al.,
2025), SRFT and ReLIFT interleave or weight the two losses (Fu et al., 2025; *[cite ReLIFT]*), and HPT chooses SFT or RL per
problem from rollout outcomes (arXiv 2509.04419). These methods report clear gains over SFT-then-RL. However, a recent re-evaluation
attributes most of these gains to a weak baseline rather than to the mixing itself (Limozin et al., 2026). The authors identify two
silent bugs in widely used training frameworks, an optimizer bug in CPU-offloaded DeepSpeed and a loss-aggregation bug in
OpenRLHF, both of which degrade the SFT stage. Once the bugs are fixed, the standard SFT-then-RL pipeline outperforms every
mixed-policy method they evaluate, including LUFFY, ReLIFT and SRFT, on both Qwen2.5-Math-7B and Llama-3.1-8B. With long
reasoning traces as expert data, SFT-then-RL is therefore a strong recipe (see also Guo et al., 2025). Other studies, by contrast,
report that the recipe fails for small models, short expert solutions or narrow SFT data (Li et al., 2025; Kang et al., 2026;
Chen et al., 2025), as summarised in Section 1. Our setting belongs to this second group, and Section 3 relates the difference to
how closely the expert data match the student. *[add the PPO-controller line of work if Exp 1 is kept]*

> [Ghi chú — kiểm bằng web + README trong `third_party/sft_then_rl`] Limozin, Durech, Hoefler, Schlag, Pyatkin, "SFT-then-RL
> Outperforms Mixed-Policy Methods for LLM Reasoning", arXiv 2604.23747, NeurIPS 2026. Hai lỗi: optimizer khi bật CPU offload
> trong DeepSpeed (chiếm phần lớn khoảng chênh; đã sửa ở DeepSpeed PR #7967) và cách cộng loss trong OpenRLHF. Sau khi sửa:
> SFT-then-RL hơn mọi phương pháp trộn họ chạy lại +3,8 điểm (Qwen2.5-Math-7B) và +22,2 điểm (Llama-3.1-8B). Bài KHÔNG chạy lại
> HPT, nên không viết là HPT bị bác bỏ.
> **Hệ quả cho bài mình — reviewer sẽ hỏi ngay:** "SFT làm tụt điểm" có phải cũng do lỗi cài đặt không? Bài cần một câu trả lời.
> (1) SFT của mình chạy trên Unsloth/TRL với LoRA, không dùng DeepSpeed CPU offload hay OpenRLHF, nên không dính hai lỗi đó.
> (2) Mạnh hơn: CÙNG code SFT, khi train trên lời giải đúng của chính model, làm điểm TĂNG (16,8 → 19,6, phase 1), nên phần cài
> đặt SFT không hỏng — chính dữ liệu mới làm tụt. Mình đã thêm câu này vào §3.2. (3) Cần hỏi các anh nhánh FP dùng framework gì
> cho SFT only và SFT→GRPO; nếu có DeepSpeed CPU offload hay OpenRLHF thì phải kiểm lại.

**Prefix guidance.** BREAD (arXiv 2506.17211) provides an expert prefix when the model fails and learns only with RL on the
continuation. TRAPO (arXiv 2512.17636) trains SFT on the prefix and RL on the continuation, grows the prefix over training, and
bounds SFT with a trust region. Prefix-RFT samples a prefix length and trains on the expert prefix. Forced Prefix differs from
these methods in one respect: the SFT weight on the prefix equals the gain in success rate that the prefix produces on the same
problem, measured against a held-out set of free rollouts.

**On-policy self-distillation and teacher signals.** Another family conditions the model on the reference solution and uses the
resulting token distribution as a teacher (on-policy self-distillation, RLSD, Guide). The pre-screens in Appendix B find that, for
this base model, the conditioned teacher barely reacts to the reference solution and that most of its signal comes from the prompt
format.

**Distribution mismatch under imitation.** Imitating off-policy or reference-conditioned text is known to shift the student away
from its own distribution: DASD (arXiv 2606.00628) and arXiv 2603.24472 report style drift, and work on rationalization and
privileged-information distillation reports an imitation gap when the demonstrator sees information the learner does not.
*[cite the imitation-gap / privileged-information line, e.g. learning from a privileged expert in imitation learning]* The
reading of SFT as a policy gradient with an implicit reward is known: DFT (arXiv 2508.05629 *[verify]*) identifies the implicit
reward of SFT as inversely proportional to the student's probability, and rejection-sampling fine-tuning is known to approximate
RL. Section 3 adds an exact split of the implicit reward into a reward-aligned term and a residual, and measures the residual.

**Counterfactual data and contrastive objectives.** Minimal counterfactual edits are used to probe leakage in evaluation (arXiv
2605.21856), and synthetic negatives are used in DPO-style and unlikelihood objectives. Counterfactual pairs use a minimal edit of
the expert solution as the negative so that everything the pair shares cancels, and combine the resulting term with GRPO.

> [Ghi chú] Không trích BRIDGE làm động lực hay mốc (theo nhận định trước đây của bạn); chỉ dùng bộ đánh giá của nó. Danh sách
> trích dẫn đầy đủ: `research/rounds/prior_art.md`, `related-work/`.

---

## 3 Why Imitating Expert Solutions Hurts

### 3.1 Setup shared by all experiments

| Item | Value |
|---|---|
| Model | Qwen2.5-3B (base), LoRA r = 32, α = 64, all linear layers |
| Training data | Curated MATH levels 3–5 with one expert solution per problem (8,519 problems; FP uses 8,445 after filtering) |
| Reward | Binary, team verifier (`reward.py`) |
| RL | GRPO, learning rate 1e-5, 8 rollouts per problem |
| Benchmarks | AIME24, AMC23, MATH500, Minerva Math, OlympiadBench; mean over the five sets |
| Decoding at evaluation | Temperature 0.6, Math-Verify |

The expert solutions are short. Their median length is 115 tokens, against 356–489 tokens for the model's own correct solutions to
the same problems.

> [Ghi chú] Hai nhánh hiện dùng hai chuẩn khác nhau. Cặp phản thực tế: train @2048, đánh giá @512 và @2048, n = 4 mẫu/câu,
> 3 seed train. FP: train và đánh giá @1024, "± trên 3 lần eval" (có lẽ 1 seed train). Đã gộp chung Bảng 1 kèm cột "Protocol" — xem §5.1.

### 3.2 In this setting, SFT on the expert solutions lowers accuracy

| Method | Mean accuracy | Budget | Source |
|---|---|---|---|
| Base model | 16.8 | 512 | ours |
| SFT on expert solutions | 12.7 | 512 | ours |
| Base model | 25.7 | 1024 | FP |
| SFT on expert solutions | 13.9 | 1024 | FP |

Both pipelines observe the same drop. After SFT, almost no solution is truncated, so the drop is not caused by running out of
tokens: the model writes short solutions in the manner of the expert and gets more of them wrong. Moreover, the drop does not stem
from a defect of the SFT implementation, a concern raised by Limozin et al. (2026): the same SFT code, trained instead on the
student's own correct solutions, raises accuracy (§3.4). *[Optional: the Qwen3.5-2B rollout breakdown from the
mid-capstone deck, where SFT raises the share of problems with all rollouts wrong.]*

### 3.3 Imitation as a policy gradient with an implicit reward

Let $\pi_\theta(y\mid x)$ be the student, $r(x,y)\in\{0,1\}$ the verifier, and $p(x)=\mathbb{E}_{y\sim\pi}[r(x,y)]$ the student's
success rate on problem $x$. The RL (policy) gradient on $x$ is

$$g_{\mathrm{RL}}(x) = \mathbb{E}_{y\sim\pi}\big[(r(x,y)-p(x))\,\nabla\log\pi_\theta(y\mid x)\big].$$

Let the training solutions be drawn from a distribution $q(y\mid x)$. Because $\mathbb{E}_{\pi}[\nabla\log\pi_\theta]=0$, the SFT
gradient can be rewritten as a policy gradient under the student's own distribution:

$$g_{\mathrm{SFT}}(x) = \mathbb{E}_{y\sim q}\big[\nabla\log\pi_\theta(y\mid x)\big]
= \mathbb{E}_{y\sim\pi}\big[\rho(x,y)\,\nabla\log\pi_\theta(y\mid x)\big],\qquad \rho = q/\pi .$$

SFT is therefore RL with the implicit reward $\rho$. Decompose $\rho$ by its conditional mean given correctness,
$\rho = \mathbb{E}_\pi[\rho\mid x,r] + \varepsilon$, so that $\mathbb{E}_\pi[\varepsilon\mid x,r]=0$. Since $r$ is binary, the
conditional mean is affine in $r$, and its constant part contributes nothing to the gradient. This gives an exact decomposition

$$g_{\mathrm{SFT}}(x) = c(x)\,g_{\mathrm{RL}}(x) + g_\varepsilon(x),\qquad
c(x) = \frac{q_+(x)}{p(x)} - \frac{1-q_+(x)}{1-p(x)},\qquad g_\varepsilon(x)=\mathbb{E}_{y\sim\pi}\big[\varepsilon(x,y)\,\nabla\log\pi_\theta(y\mid x)\big],$$

where $q_+(x)=\mathbb{E}_{y\sim q}[r(x,y)]$ is the accuracy of the training solutions. For correct expert data, $q_+=1$ and
$c=1/p>0$: the first term is the RL gradient, scaled up on problems that the student rarely solves. The second term is driven by
$\varepsilon$, the variation of $\rho$ **among solutions of equal correctness**. It moves the student toward the solutions that $q$
prefers over $\pi$ for reasons unrelated to correctness. Because $\varepsilon$ is uncorrelated with $r$, $g_\varepsilon$ carries no
information about the reward, and nothing constrains its inner product with $g_{\mathrm{RL}}$ to be positive. Its magnitude grows
with the spread of $\rho$ within each correctness class, which is large when the training solutions are improbable under the
student.

Three cases illustrate the decomposition.

- **The student's own correct solutions** (rejection sampling): $q=\pi(\cdot\mid x, r=1)$, so $\rho=r/p$ and $\varepsilon\equiv0$.
  SFT is exactly RL, reweighted per problem.
- **Solutions that the student writes with privileged information $z$** (for example a hint from the reference):
  $q=\pi(\cdot\mid x,z)$, so $\log\rho$ is the pointwise mutual information between the solution and $z$. The writer is the same,
  yet $\varepsilon\neq0$ whenever $z$ changes the solution in ways other than its correctness.
- **Expert solutions:** $q$ is another model that conditions on information the student lacks, and $\varepsilon$ collects every
  departure of $q$ from $\pi$ within the class of correct solutions.

The decomposition also states what a better use of expert data must do. On problems where $p(x)$ is close to zero, the student's
own samples give almost no estimate of $g_{\mathrm{RL}}$, and the expert is the only source of correct solutions. The goal is to
keep the reward-aligned term, which the expert can supply exactly where RL cannot, and to remove $g_\varepsilon$.

> [Ghi chú] Phép viết SFT thành policy gradient với phần thưởng ngầm đã có (DFT 2508.05629 — cần kiểm lại số arXiv; RFT/RAFT ≈ RL).
> Phần mới của mình là phép tách CHÍNH XÁC $\rho$ = phần affine theo $r$ + phần dư $\varepsilon$, công thức $c(x)$, và việc ĐO
> phần dư. Cần rà văn liệu xem phép tách này đã có ai viết chưa trước khi nhận là đóng góp. Chứng minh (vài dòng) để ở Phụ lục.
> Lưu ý: $\rho$ đòi hỏi $q \ll \pi$; với softmax thì luôn thoả, nhưng $\rho$ có thể cực lớn — nên nói rõ đây là khung để đọc, còn
> phép đo ở §3.4 là gradient thật trên mẫu của $q$.

### 3.4 Measuring the residual

For a training signal *s*, the **transfer** of *s* is the cosine between the gradient of *s* on one half of a batch of problems and
the GRPO reward gradient on the other half, measured at the initial model. A positive transfer means that a step along *s* would
also raise the reward on unseen problems. The GRPO gradient on the first half serves as the reference. Under the decomposition
above, a signal with a small residual should transfer like GRPO, and a signal dominated by its residual can transfer at any sign.

| Signal (gradient on half A) | Part of the training text kept | Transfer to GRPO gradient on half B |
|---|---|---|
| Reference: GRPO on half A | — | positive (+0.08 to +0.15 across runs) |
| SFT on the model's own correct solutions ($\varepsilon\equiv0$) | all | +0.07 |
| SFT on expert solutions | all | −0.09 on average over six batches (negative in four) |
| — | prose tokens only | −0.13 |
| — | notation tokens without digits | −0.12 |
| — | numbers inside formulas | −0.06 |
| — | final boxed answer | about 0 |
| SFT on the computational skeleton of expert solutions | steps the answer depends on, prose removed | −0.065 (random steps of equal size: −0.049) |

| Training data for SFT (accuracy at 512 tokens; base 16.8) | Distribution $q$ | Mean accuracy |
|---|---|---|
| Expert solutions | another model, with the full solution | 12.7 |
| Solutions written by the student after a hint from *y\** | $\pi(\cdot\mid x,z)$, with a hint $z$ | 17.7 |
| Correct solutions found by the student alone | $\pi(\cdot\mid x,r=1)$ | **19.6** |

The measurements match the three cases of §3.3.

1. **The residual is spread over the whole text.** Every token class of the expert solutions transfers at or below zero, and masking
   any class does not rescue SFT. Removing the prose and keeping only the computational steps on which the answer depends does not
   help either: the skeleton transfers about as poorly as randomly chosen steps.
2. **The residual is caused by the information, not by the writer.** Solutions that the student itself writes after a hint are
   better data than expert solutions but worse than its own unaided solutions, as predicted for $q=\pi(\cdot\mid x,z)$. A mediation
   test shows why: given three quarters of a correct informed solution, the uninformed student finishes correctly 40% of the time,
   against 69% for three quarters of its own correct solutions. Text written with $z$ contains steps that are improbable for the
   student without $z$, which is exactly where $\rho$ varies within the class of correct solutions.
3. **Removing the residual recovers the reward direction.** SFT on the student's own correct solutions, where $\varepsilon\equiv0$,
   transfers positively, and its gradient has a negative cosine (−0.12) with SFT on expert solutions.

In the setting studied here, the residual term $g_\varepsilon$ therefore dominates the SFT gradient on expert solutions. The
decomposition makes a testable prediction about the opposite finding in the literature: expert data whose solutions are closer to
the student's distribution within the class of correct solutions, such as long reasoning traces with small steps, should carry a
smaller residual (see idea 6 in the list at the end).

> [Ghi chú] Mốc GRPO của từng phép đo khác nhau (+0,08 ở lần đo theo loại token, +0,14 ở lần đo khung), nên khi lên LaTeX cần ghi
> mốc từng dòng hoặc tách bảng theo lần đo. Hàng "khung tính toán" lấy từ R05-A (6 batch). Bảng thứ hai lấy từ phase 1
> (`experiments/phase1/`, 1 seed) — nếu kịp nên thêm seed. Có thể đo thẳng phần dư: ước lượng $c(x)$ từ $p(x)$, tính
> $g_{\mathrm{SFT}} - c\,g_{\mathrm{RL}}$ trên cùng batch, rồi báo tỉ lệ chuẩn $\|g_\varepsilon\|/\|g_{\mathrm{SFT}}\|$ — một con số
> gọn hơn cả bảng loại token.

### 3.5 Where the expert information acts along a solution

Two further measurements locate the useful part of an expert solution (no training, initial model, problems with at most 2 of 8
correct samples).

- **Mediation curve.** Solutions written with the expert solution in context were cut at increasing lengths and completed by the
  model without the expert solution. The share of the total effect that the cut solution carries rises steadily with its length
  (2% at 16 tokens, 18% at half the solution, 31% at three quarters). No single opening step carries the effect.
- **Openings versus hints.** The opening of an informed solution, inserted as the start of the answer, carries about 4.5% of the
  effect. The first sentence of the expert solution helps as a hint in the prompt but hurts when forced as the start of the answer:
  placed inside the answer, the expert text pulls the continuation toward the expert's short, large-step solutions.

> [Ghi chú] §3.5 là cầu nối sang §6: FP dùng phần mở đầu (đúng chỗ tác dụng còn yếu), còn chèn kết quả trung gian giữa bài thì
> mạnh. Có thể chuyển §3.5 xuống §6 nếu bài quá dài.

---

## 4 Methods

Section 3 suggests that an expert solution should enter training with a weight derived from the reward, rather than with the
implicit weight $\rho$ of imitation. We now describe two methods that follow this principle. Both methods keep GRPO on the
student's own rollouts unchanged and add a single expert term to the same update. They differ, however, in where the weight of
that term comes from: counterfactual pairs obtain the weight from the expert text itself, whereas Forced Prefix obtains the
weight from the student's own rollouts.

### 4.1 Counterfactual pairs

The first method builds, for each problem with expert solution *y\**, a counterfactual copy *ỹ\** that changes one or two derived
values inside formulas and keeps every other token. The following pair illustrates the construction:

> *y\**: There are 81 integers, average 10. Thus the sum is **81** · 10 = 810.
> *ỹ\**: There are 81 integers, average 10. Thus the sum is **84** · 10 = 810.

To compare the two texts, we define the margin Δ = log p(*y\**) − log p(*ỹ\**), averaged per token, and its change
h = Δ − Δ_init relative to the frozen base model. The pair loss is a bounded function of this change and is added to the GRPO
objective with a weight λ:

  L_pair = softplus(−β·h) / β,  L = L_GRPO + λ · L_pair,

where β controls how quickly the pair term saturates. Because the gradient of the pair loss carries the factor σ(−βh), the term
weakens as the margin grows and switches itself off once the model prefers the correct value. This bound prevents the model from
lowering the probability of *ỹ\** without limit.

**Reading in terms of §3.3.** To see why the pair removes the residual, consider first the SFT gradient on one expert solution. This
gradient is a sum over tokens, $\nabla\log\pi(y^*) = \sum_t \nabla\log\pi(y^*_t\mid y^*_{<t})$. Most of these tokens do not decide
correctness; instead, these tokens mark where the expert's way of writing departs from the student's, and their sum therefore acts as the
sample counterpart of the residual term $g_\varepsilon$ (a heuristic identification, since the exact decomposition is over
distributions rather than tokens). The pair gradient, by contrast, is σ(−βh)·[∇log π(*y\**) − ∇log π(*ỹ\**)]. Tokens before the
edit are identical in both texts, so their terms cancel exactly. Tokens after the edit are also identical and differ only through
their context, so their terms nearly cancel. As a result, what remains is concentrated on the edited values, which are precisely
the tokens that separate a correct solution from an incorrect one. In this way, the pair removes the residual token by token while
keeping the direction that the reward favours. Note that *ỹ\** is not a sample from the expert distribution; the argument therefore
concerns which token-level terms survive, not the value of ρ on *ỹ\**.

### 4.2 Forced Prefix

Counterfactual pairs act only on the expert text, so the pairs do not change what the student sees during its own rollouts. The second
method takes the opposite route: Forced Prefix shows the student part of the expert solution while the student is solving the
problem, and lets the outcome of those rollouts decide how much to imitate.

Concretely, for each problem the model draws G free rollouts and m additional rollouts that continue from a prefix *u* of *y\**.
The prefix consists of the first few steps of *y\**, is capped in length, and always stops before the final answer. Problems
without a usable prefix are trained on free rollouts only. Each update then proceeds in four steps.

1. **Stuck test.** First, the model is considered stuck on a problem if the first k free rollouts are all incorrect.
2. **Selection.** Next, if the model is not stuck, the update uses the G free rollouts. Otherwise, the update uses G − m free
   rollouts together with the m prefix rollouts, so that every problem contributes G rollouts.
3. **SFT weight.** For a stuck problem, the weight is w = max(0, accuracy of the m prefix rollouts − accuracy of free rollouts
   k+1, …, k+m). These free rollouts are not used in the stuck test, so these rollouts give an unbiased estimate of the free success rate;
   the first k rollouts, in contrast, are all incorrect by construction and would overstate the benefit of the prefix.
4. **Loss.** Finally, the loss is L = L_RL on model-written tokens + w · L_SFT on prefix tokens. Free rollouts and prefix rollouts
   form separate GRPO groups, so that a free rollout is not penalised merely for lacking the hint.

The table below summarises which loss applies to each part of a rollout.

| Part of a rollout | Written by | Loss |
|---|---|---|
| Free rollout | model | RL |
| Prefix | expert solution | SFT with weight w |
| Continuation after the prefix | model | RL |

**Reading in terms of §3.3.** The weight w has a direct interpretation once the prefix *u* is treated as an action taken from the
expert. Let $V^\pi(s)$ denote the student's success rate from state *s*. The prefix rollouts then estimate $V^\pi(x\oplus u)$, and
the held-out free rollouts estimate $V^\pi(x)$, so that

$$w = \big(\hat V^\pi(x\oplus u) - \hat V^\pi(x)\big)_+ = \hat A^\pi(x,u)_+ ,$$

which is the student's own advantage for the expert action, clipped at zero. Consequently, the SFT term
$w\,\nabla\log\pi_\theta(u\mid x)$ is advantage-weighted imitation. Plain SFT, in contrast, would weight the same direction by the
implicit reward $\rho(x,u)=q(u\mid x)/\pi(u\mid x)$, which is large precisely when the prefix is improbable for the student,
regardless of whether the prefix helps. Forced Prefix replaces this weight with a quantity measured through the reward; as a
result, a prefix that does not raise the student's success rate receives no imitation at all. As in other advantage-weighted
methods, the importance ratio between the student and the expert is dropped.

### 4.3 Both methods replace the implicit reward

Viewed side by side, the two methods share one structure. Both keep the expert text as the direction of the update, and both
replace the implicit weight $\rho$ of plain SFT with a weight tied to correctness. Table 1 contrasts the three options.

**Table 1.** Plain SFT and the two proposed methods, read through the decomposition of §3.3.

| | SFT on *y\** | Counterfactual pairs | Forced Prefix |
|---|---|---|---|
| Direction of update | ∇log π(*y\**) | ∇log π(*y\**) − ∇log π(*ỹ\**) | ∇log π(*u*), *u* a prefix of *y\** |
| Weight on that direction | implicit, ρ = q/π | σ(−βh), bounded preference for the correct value | student advantage $\hat A^\pi(x,u)_+$ |
| Residual term | kept | shared-token terms cancel within the pair | imitation gated by the reward, not by ρ |
| How the weight is obtained | fixed by the data | from a known correct/incorrect pair | measured with the reward, per problem and step |
| When the expert signal fades | never | when the margin saturates | when the prefix stops raising success |

The two methods are thus complementary. Counterfactual pairs need no extra rollouts but act only on the expert text, whereas
Forced Prefix spends extra rollouts in exchange for a weight measured on the student's own behaviour.

> [Ghi chú] Bảng §4.3 là "keo" nối hai phương pháp, giờ đọc theo toán của §3.3: cả hai giữ lời giải mẫu làm HƯỚNG cập nhật nhưng
> thay trọng số $\rho$ bằng một đại lượng gắn với phần thưởng. Góc nhìn nhân quả vẫn khớp: $w$ của FP là hiệu ứng can thiệp của
> prefix (= advantage), cặp phản thực tế là do(giá trị đúng) khi giữ mọi thứ khác cố định. Nếu muốn có thể thêm câu "advantage
> chính là hiệu ứng can thiệp của hành động" để nối hai ngôn ngữ.

---

## 5 Experiments

### 5.1 Setup and evaluation protocol

All methods are evaluated on the same five benchmarks (AIME24, AMC23, MATH500, Minerva Math and OlympiadBench) with temperature
0.6 and Math-Verify, and we report the mean accuracy over the five sets. The two methods were, however, developed in two
pipelines that differ in their token budgets and in how variability is reported.

| | Protocol A (counterfactual pairs) | Protocol B (Forced Prefix) |
|---|---|---|
| Token budget during training | 2,048 | 1,024 |
| Token budget at evaluation | 512 and 2,048 | 1,024 |
| Samples per problem at evaluation | 4 | 4 |
| Reported ± | standard deviation over 3 training seeds | standard deviation over 3 evaluation runs *[confirm: one training seed?]* |
| Baselines run in the same protocol | base, SFT, GRPO, placebo pairs, GRPO with length penalty | base, SFT, SFT → GRPO, GRPO |

Because the budgets differ, absolute numbers are not comparable across the two protocols: the same base model scores differently
at 512, 1,024 and 2,048 tokens. We therefore compare each method only with the baselines of its own protocol, and every protocol
contains its own GRPO baseline, which serves as the common reference point.

> [Ghi chú] Không chấm lại được vì không có checkpoint của nhánh FP, nên chọn cách "mỗi phương pháp so trong chuẩn của mình, GRPO
> của từng chuẩn làm mốc chung". Còn một ô *[confirm]* cần hỏi các anh: ± là 3 lần eval hay 3 seed train. (Số mẫu mỗi câu khi eval = 4, đã xác nhận 18/12.)

**Hyperparameters of the two methods.**

| | Value |
|---|---|
| Counterfactual pairs | one pair per problem; one or two derived values changed; λ = 0.2, β = 10 |
| Forced Prefix: rollouts | G = 8 free rollouts and m = 2 prefix rollouts per problem; stuck test on the first k = 4 free rollouts |
| Forced Prefix: prefix | first two steps of *y\**, at most 96 tokens, stopping before the final answer |
| Forced Prefix: batch | 8 problems × 8 rollouts = 64 rollouts per update |
| Both | Qwen2.5-3B, LoRA r = 32, α = 64, learning rate 1e-5 |

The prefix rule yields a usable prefix for 97% of the problems, with a typical length of 55 tokens, about half of an expert
solution.

### 5.2 Main results

Table 2 collects all methods. The columns give the evaluation budget, so each protocol fills only its own columns, and comparisons
are made within a protocol (Section 5.1).

**Table 2.** Mean accuracy (%) over the five benchmarks. Protocol A: ± is the standard deviation over 3 training seeds. Protocol B:
± is the standard deviation over 3 evaluation runs. Best result within each protocol and budget in bold.

| Protocol | Method | One phase | @512 | @1,024 | @2,048 |
|---|---|---|---|---|---|
| A | Base | — | 16.8 | — | 26.4 |
| A | SFT on expert solutions | — | 12.7 | — | — |
| A | GRPO | ✓ | 17.9 ± 1.0 | — | **32.3 ± 0.3** |
| A | GRPO + length penalty (1 seed) | ✓ | **21.4** | — | 31.7 |
| A | Placebo pairs | ✓ | 19.7 ± 0.8 | — | 30.5 ± 0.6 |
| A | **Counterfactual pairs** | ✓ | 20.4 ± 1.7 | — | 31.6 ± 0.6 |
| B | Base | — | — | 25.7 ± 1.3 | — |
| B | SFT only | — | — | 13.9 ± 1.2 | — |
| B | SFT → GRPO | ✗ (two stages) | — | 30.1 ± 1.3 | — |
| B | GRPO only | ✓ | — | **34.1 ± 0.9** | — |
| B | **Forced Prefix** | ✓ | — | 33.4 ± 1.1 | — |

Across both protocols, the same ordering holds. SFT on the expert solutions falls below the base model, and the two-stage
pipeline falls below GRPO. At the largest budget of each protocol, both proposed methods stay within noise of the GRPO baseline
while using the expert data in a single phase. At 512 tokens, counterfactual pairs exceed GRPO, a gain that Section 5.3 examines
against a length penalty. The per-benchmark results and the analyses specific to each method follow.

### 5.3 Counterfactual pairs (Protocol A)

**First-order check before training.** Before any training run, the gradient of the pair term was compared with the GRPO
gradient at the initial model, using the transfer measure of §3.4 on two batches of 256 problems. The pair gradient transfers
positively in both batches (+0.10 and +0.11), above the GRPO reference on the same batches (+0.07 and +0.09), and is close to
orthogonal to SFT on *y\** (cosine −0.05). Two controls behave as expected: changing signs instead of values transfers more weakly
(+0.08 and +0.02), and shuffling the lines of *y\**, which breaks the solution without editing any value, does not transfer
(0.00 and −0.08). The edit of a value therefore carries the reward-aligned signal that the pair is designed to isolate.

**Table 3.** Training statistics at 512 tokens (3-seed means).

| Method | Truncated @512 | Mean length (tokens) |
|---|---|---|
| Base | 60% | — |
| SFT on *y\** | 2% | — |
| GRPO | 67% | 749 |
| GRPO + length penalty (1 seed) | 54% | 619 |
| Placebo pairs | 59% | — |
| Counterfactual pairs | 58% | 666 |

Per benchmark (3-seed means; GRPO / pairs / placebo):

| Budget | AIME24 | AMC23 | MATH500 | Minerva | Olympiad |
|---|---|---|---|---|---|
| @512 | 1.9 / 1.7 / 1.4 | 15.6 / 16.0 / 14.6 | 44.9 / 49.0 / 50.0 | 14.8 / 20.2 / 17.9 | 12.3 / 15.2 / 14.7 |
| @2048 | 7.5 / 7.2 / 6.7 | 36.0 / 34.2 / 33.3 | 64.1 / 63.9 / 61.9 | 26.5 / 25.5 / 25.1 | 27.4 / 27.2 / 25.6 |

**Reading.** Counterfactual pairs shorten solutions during training without any length term, which lowers truncation and raises
accuracy at the 512-token budget. At 2,048 tokens, where truncation is rare, the method stays within noise of GRPO, while the placebo
pair loses accuracy on all five benchmarks. Both pairs share every other property of the expert text, so the difference between them is the
edit itself: changing a value that matters preserves correctness, and changing words that do not matter costs accuracy.

**Ablations (seed 1).**

| Variant | Outcome |
|---|---|
| Bounded pair loss (default) | stable for the full epoch |
| Unbounded pair loss (−NLL of *ỹ\** without a bound) | collapsed at rollout 30 of 66; the margin grew without limit |
| Positive term only (no *ỹ\**, pull toward *y\** with a bound) | collapsed at rollout 9 |
| Model's own wrong solution as the negative | collapsed at rollout 6 |

Both the bound and the minimal edit are necessary, as §3.3 predicts. Without *ỹ\**, the pair term reduces to a bounded SFT term
on *y\**, which keeps the residual $g_\varepsilon$. With the student's own wrong solution as the negative, the two texts share
almost no tokens, so none of the expert-specific terms of *y\** cancel and the contrast again imitates the expert. Only a minimal
edit makes the residual terms of the two texts cancel.

**Length control.** A GRPO run with a length penalty on long correct solutions (1 seed) reaches 21.4 at 512 tokens and 31.7 at
2,048 tokens. The 512-token gain of counterfactual pairs is therefore consistent with a length effect. The pair loss obtains this
behaviour from the expert solutions without a hand-set target length, and, unlike the placebo, it does not trade correctness for
brevity at 2,048 tokens.

> [Ghi chú] Đoạn "Length control" là chỗ yếu nhất của nhánh này, nên phải nằm ở đây, nói thẳng. Phạt độ dài mới 1 seed; nên chạy
> thêm 2 seed để bảng đủ 3 seed cho mọi dòng.

### 5.4 Forced Prefix (Protocol B)

Per benchmark (± over 3 evaluation runs):

| Method | AIME24 | AMC23 | MATH500 | Minerva | Olympiad | Mean |
|---|---|---|---|---|---|---|
| Base | 6.7 ± 3.3 | 25.0 ± 2.5 | 53.7 ± 0.9 | 21.0 ± 0.9 | 22.2 ± 0.6 | 25.7 ± 1.3 |
| SFT only | 0.0 ± 0.0 | 15.0 ± 4.3 | 35.9 ± 1.8 | 11.0 ± 1.0 | 7.6 ± 0.9 | 13.9 ± 1.2 |
| SFT → GRPO | 3.3 ± 3.3 | 39.2 ± 5.2 | 60.4 ± 0.9 | 25.2 ± 1.5 | 22.2 ± 1.6 | 30.1 ± 1.3 |
| GRPO only | 8.9 ± 6.9 | 39.2 ± 2.9 | 65.1 ± 0.8 | 28.7 ± 3.3 | 28.5 ± 1.5 | 34.1 ± 0.9 |
| Forced Prefix | 7.8 ± 1.9 | 39.2 ± 3.8 | 63.9 ± 0.1 | 29.5 ± 1.4 | 26.8 ± 1.2 | 33.4 ± 1.1 |

**Reading.** Forced Prefix uses the expert solutions in the same phase as RL and avoids the loss that SFT on these expert
solutions causes in this setting. It outperforms SFT followed by GRPO and lies within noise of GRPO alone.

**The SFT signal anneals itself.** The SFT term is active in 37% of updates during the first 100 steps and in 8% between steps 800
and 1,200, without a schedule. As the model solves more problems on its own, fewer problems pass the stuck test, and the prefixes add
less over free rollouts. Late in training, Forced Prefix behaves almost like GRPO, which is consistent with the two methods reaching
the same accuracy.

> [Ý tưởng thêm — Hình] Vẽ chung một hình hai trục theo bước train: tỉ lệ cập nhật có w > 0 của FP, và tỉ lệ nhóm cả-sai của GRPO.
> Hình cho thấy FP "tắt" SFT đúng nhịp với lúc nhóm cả-sai giảm — đây là hình đẹp nhất của nhánh FP.

> [Ghi chú] Cần hỏi các anh: ± ở bảng FP là 3 lần eval của 1 checkpoint hay 3 seed train? Nếu là 1 seed thì ghi rõ, và nếu kịp thì
> chạy thêm seed (ít nhất cho FP và GRPO only).

---

## 6 Analysis: Problems the Model Never Solves

Both methods match GRPO. Both also leave the same set of problems untouched: problems on which every rollout fails. For such a
problem, GRPO has no signal, the counterfactual pair teaches only a value preference on the expert text, and Forced Prefix assigns
w = 0 whenever the prefix rollouts also fail. This section asks what form of expert information can change the outcome on these
problems.

### 6.1 Opening prefixes help little

In Forced Prefix training, on stuck problems, the prefix raises the success rate from 6.3% to 8.4%. A separate measurement on
problems that the initial model fails in all 8 samples gives the same picture:

| Continuation on all-fail problems | Success rate |
|---|---|
| Resample from scratch | 4.8% |
| Current prefix (about 58 tokens) | 8.2% |
| Prefix rewritten by the base model, longer (about 192 tokens) | 22.6% |

The rewritten prefix comes from the student's own distribution, which shrinks the residual ε, but it is also three times longer,
so the two factors are confounded.

### 6.2 An intermediate result inside a failed attempt helps much more

A coupled experiment takes a failed attempt, inserts the next intermediate result of *y\** that the attempt has not yet reached, and
lets the model continue **with the same random seed** (Gumbel-max coupling of the sampling noise). An empty insertion reproduces the
original attempt exactly in 100% of cases, so any change in the outcome is caused by the inserted content.

| Insertion point in the failed attempt | 0% | 25% | 50% | 75% |
|---|---|---|---|---|
| Next intermediate result of *y\** | 31% | 30% | 22% | 27% |
| Placebo (a step from another problem) | 1% | 1% | 4% | 3% |

*(14 hard problems, 75 failed attempts; share of attempts flipped from incorrect to correct.)*

A related measurement on 900 states inside failed solutions lets the model write one segment of about 96 tokens with *y\** in
context, removes *y\**, and lets the model finish: the success rate rises from 4.5% to 9.4%, with no change under a placebo.

### 6.3 Implications

The results in §3.5 and §6 point in one direction. The effect of the expert solution is spread along the solution rather than
concentrated in its opening, and it transfers best when it enters the model's own text as a fact the model can build on, not as
a stretch of text weighted by the expert's likelihood ratio. Forced Prefix places the expert information at the weakest point (the opening), and counterfactual pairs place
it on the expert's own text rather than on the model's attempts. The next step follows directly: a counterfactual GRPO group, in
which a failed attempt and its coupled twin with one inserted expert result are compared by GRPO, gives an on-policy signal on
exactly the problems where both methods currently give none.

> [Ghi chú — cảnh báo cần nói trong bài] Trong phép chèn sự kiện, phần lớn sự kiện "đủ một mình" là kết quả trung gian **cuối cùng
> trước đáp án** (79%), tức gần với việc cho đáp án. Tách ra: một sự kiện sớm chỉ lật 9,4% ≈ placebo 7,2%; mọi sự kiện trừ cái cuối
> 18,0%. Bảng §6.2 cần thêm cột "bỏ sự kiện cuối" hoặc ghi rõ hạn chế này, không thì reviewer sẽ hỏi rò rỉ đáp án. Mẫu cũng nhỏ
> (14 câu).

---

## 7 Limitations

- The 512-token gain of counterfactual pairs coincides with a simple length penalty; at 2,048 tokens, neither method exceeds GRPO.
- Forced Prefix assigns no SFT weight when the prefix rollouts also fail, so it gives no signal on the hardest problems.
- The failure of SFT and of SFT followed by GRPO is specific to the expert data used here (short solutions from a stronger model);
  with long reasoning traces, the two-stage recipe is reported to work well, and the present results do not contradict that.
- All results use one base model (Qwen2.5-3B with LoRA) and one training set; the size of the residual ε may differ for larger
  models, for expert solutions produced by a model closer to the student, or for solutions rewritten by the student itself.
- The decomposition of §3.3 is exact, but the measurements are first-order (gradient cosines at the initial model) and do not
  by themselves predict the training trajectory; the unbounded pair loss, for example, passed the first-order check and later
  collapsed.
- The analysis in §6 uses small samples and the strongest effects involve intermediate results close to the final answer.
- The two methods were developed in pipelines with different token budgets and different sources of variance (Section 5.1).
  Each method is compared only within its own protocol, so the two methods are not compared directly with each other.

## 8 Conclusion

SFT is RL with an implicit reward, the likelihood ratio between expert and student, and that reward splits into a part aligned
with correctness and a residual. In the setting studied here, the residual dominates, and expert solutions hurt when the model
imitates them. Counterfactual pairs cancel the residual token by token inside a minimal pair; Forced Prefix replaces the implicit reward by the
student's own advantage for an expert prefix. Both methods combine expert data and RL in
a single phase, remain stable, and avoid the loss that two-stage training shows on these data. The analysis of never-solved problems indicates that the
largest remaining gain lies in inserting expert results into the model's own failed attempts, under coupled sampling, which is the
direction of ongoing work.

---

## Appendix (planned)

- **A. Implementation details.** Pair construction (which values are changed, filters), bounded loss derivation, FP prefix cutting
  rules, compute cost per method (pairs ≈ 1.05× GRPO).
- **B. Negative results of teacher-based signals.** Self-distillation teacher conditioned on *y\**: reacts to about 1% of tokens;
  placebo teacher with another problem's solution gives almost the same signal; teacher with *y\** in its weights transfers
  negatively; Meta-OPSD collapse traced to the update machinery. (Source: `research/mentor_updates.md`.) These results justify why
  neither method uses a teacher model.
- **C. Training curves.** Response length per rollout (GRPO vs pairs vs placebo); pair margin and pair weight σ(−βh); FP activation
  rate.
- **D. Exp 1, phase-level PPO controller** *(if kept)*.

---

## Ý tưởng thêm (mình đề xuất, chờ bạn duyệt)

> Xếp theo độ ưu tiên: (1) đã bỏ vì không có checkpoint; (2)–(4) và (6) rẻ, nối hai nhánh và nối với văn liệu; (5), (7) là hướng tiếp và trình bày.

1. ~~**Một chuẩn đánh giá chung (§5.1).**~~ Bỏ: không có checkpoint của nhánh FP. Đã thay bằng Bảng 1 gộp chung, mỗi phương pháp
   so với GRPO trong chuẩn của mình. Nếu sau này có checkpoint thì chấm lại ở 512 / 1024 / 2048 là bảng sạch nhất.
2. **Prefix viết lại, cùng độ dài — tách phần dư $\varepsilon$ khỏi độ dài.** Bảng §6.1 có 8,2% → 22,6% nhưng prefix viết lại dài gấp ba. Chạy
   thêm một nhánh: prefix viết lại **cắt về cùng ~58 token**, và prefix gốc **kéo dài tới ~192 token**. Nếu prefix viết lại vẫn hơn ở
   cùng độ dài, đó là bằng chứng thứ hai (độc lập với phép đo gradient ở §3.4) rằng phần dư $\varepsilon$ là nút thắt. Có thể thêm một
   nhánh nữa: prefix do chính trò viết *khi thấy y\** (cùng người viết nhưng có thông tin đặc quyền) để tách trục "thông tin" khỏi trục
   "người viết", giống bảng phase 1 ở §3.4. Phép đo này không cần
   train, chỉ sinh lời giải.
3. **FP với w ghép cặp cùng seed.** Hiện w so 2 bài có prefix với 2 bài tự giải khác seed, nên w chỉ nhận 0 / 0,5 / 1 và rất nhiễu.
   Dùng ghép nhiễu Gumbel như §6.2 (bài có prefix và bài tự giải dùng chung số ngẫu nhiên) thì hiệu số là phép so sánh ghép cặp,
   phương sai thấp hơn nhiều mà không thêm rollout. Code ghép nhiễu đã có (`diag_causal.py`, đã kiểm chèn rỗng tái tạo 100%).
4. **FP + cặp phản thực tế trên prefix.** Thay SFT trên prefix bằng loss cặp phản thực tế trên prefix (đổi một giá trị trong
   prefix). Đây là phép thử trực tiếp nhất cho câu chuyện của bài: nếu chỉ học giá trị đúng trong prefix (mọi phần lệch khác triệt tiêu) làm FP tốt hơn, hai
   nhánh trở thành một phương pháp. Có cờ tắt riêng nên ablation sạch.
5. **FP giữa bài (= counterfactual GRPO).** Khi cả 2 bài có prefix đều sai (vùng w = 0), chèn kết quả trung gian kế tiếp của y\*
   vào bài sai của chính model thay vì đặt prefix ở đầu. Đây chính là hướng đi tiếp số 2 trong FP.pdf ("tăng SFT khi model sai hoàn
   toàn") và slide 6 của mid-capstone, nên có thể trình bày như một phương pháp hợp nhất ở §6 nếu kịp train một run.
6. **Kiểm phép tách $\rho$ bằng chính chỗ nó khác văn liệu.** Văn liệu thấy SFT→RL giúp khi dữ liệu là chuỗi suy luận
   dài (R1); mình thấy ngược lại với lời giải ngắn của Luna. Phép tách ở §3.3 dự đoán điều này: trong lớp lời giải đúng, chuỗi R1
   (bước nhỏ, dài) gần phân phối của trò hơn, nên $\varepsilon$ nhỏ hơn. Repo đã có sẵn bộ `luffy8k` (lời giải R1 ≤ 4.096 token). Chạy lại phép đo chuyển giao ở §3.4 (và tỉ lệ $\|g_\varepsilon\|/\|g_{\mathrm{SFT}}\|$) với SFT trên R1 so với SFT
   trên Luna, không cần train: nếu R1 chuyển giao ít âm hơn (hoặc dương), bài có một kết quả giải thích được cả hai phía, thay vì chỉ
   nói "trong thiết lập của mình thì SFT hỏng".
7. **Hình "độ chính xác theo trần token"** (Bảng 1 đã có dạng này, nhưng mỗi chuẩn mới phủ một phần cột). Một hình 3 điểm (512 / 1024 / 2048) cho mọi phương pháp gọn hơn hai bảng, và cho thấy
   ngay phương pháp nào thắng nhờ viết gọn, phương pháp nào thắng nhờ giải đúng hơn.

## Câu hỏi cho bạn

1. Phương pháp chính là FP hay cặp phản thực tế (xem ghi chú cuối §1)?
2. Giữ Exp 1 (bộ điều khiển PPO chọn SFT/GRPO từng batch) trong bài không? Mình chưa có số kết quả của Exp 1; hiện để ở Phụ lục D.
3. Tác giả và phần đóng góp của từng người (FP là của các anh trong nhóm) — ghi thế nào?
4. Có muốn khung nhân quả (do(·), hiệu ứng can thiệp) thành trục chính của bài không, hay giữ ở mức một bảng §4.3?
