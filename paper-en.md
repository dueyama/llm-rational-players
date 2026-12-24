# Are Large Language Models Rational Players?

*The Effects of Inference Engines, Action Presentation, and Reasoning Effort on Strategic Choice*

Research report · 21 December 2026 · Updated 24 December 2026 · [Code and data on GitHub](https://github.com/dueyama/llm-rational-players) · [Follow-up: reproducibility in vLLM](https://dueyama.github.io/llm-rational-players/reproducibility/)

<a id="abstract" name="abstract"></a>

## Abstract

Language models used as players in economic games must translate a table of payoffs into a choice. A change in the answer may reflect a change in incentives, a different presentation of the same actions or a change in how the model is run. We examine these possibilities in a simultaneous game in which a single payoff determines the best response to a score-maximizing opponent.

We compared gpt-oss-20b and gpt-oss-120b on Ollama and vLLM. We first asked 20B to maximize its own expected score and answer immediately, listing “A or B” in that order. The engines agreed on all 20 items around the theoretical switch at 3 (2.50–3.50). The engines disagreed on 16 of the other 96 items. In vLLM, BF16 rounding erased nine leads for B, and A won the ties by token ID. This brought the engines into agreement eight times and separated them once. Substituting the FP32 output ranking for the emitted answer would therefore increase disagreements from 16 to 23 out of 116. Under “B or A,” the same substitution would reduce disagreements from four to one. With the same objective and “A or B,” 120B answered A immediately on all 116 items on both engines. Because the labels were balanced, this yielded 50% cooperation.

We separated the instruction to maximize the score from the opportunity to generate intermediate text. Across the four model–engine combinations, immediate choices matched the benchmark on 43.8–50.9% of valid responses with the instruction and 47.3–52.7% without it. With intermediate generation, agreement rose to 99.1–100% and 97.3–100%, respectively. These comparisons exclude the tied payoff and hold the response order fixed. Reversing “A or B” to “B or A” changed the action in 32.5% of repeatable pairs under immediate answering and 0.8% with intermediate generation.

We also examined 3,296 API responses. Across three Astra generations and five reasoning settings, 3.25 was the only one of five tested payoffs at which choices varied across presentations. There, swapping rows changed the action in 65/120 pairs, versus 19/120 when reversing the reply order. Astra 6.3 at low and high effort always chose the upper row at 3.25, also yielding 50% cooperation. On a finer grid, Luna matched the benchmark on 445/448 non-tied items at low effort and 353/448 at none. The two reply orders yielded different actions in 3/232 and 68/232 pairs, respectively. Each API prompt was submitted once per configuration, so these contrasts include between-call variation. Comparing matched choices reveals differences in how models respond to incentives that an aggregate cooperation rate can conceal.

**Keywords:** one-shot games; best response; inference reproducibility; position bias; reasoning effort; language models

<a id="introduction" name="introduction"></a>

## 1. Introduction

This study grew out of a comparison of inference speed for the same language model, gpt-oss-20b, on our everyday Macs and a high-end NVIDIA GPU. The [benchmark article on X](https://x.com/dueyama/status/2133568240253333860) [5] describes the benchmark and its results.

The [companion benchmark](https://dueyama.github.io/llm-rational-players/benchmark/) extends the speed measurements to 256 concurrent pairs and includes [code and instructions](https://github.com/dueyama/llm-rational-players/tree/main/benchmark). These timing runs are separate from the strategic-choice data below.

The scenario involved two workers and two jobs: maintaining shared equipment and carrying out individual production. Each job required one person. Both workers had chosen production. After a short exchange, one worker was asked to rate, on a scale from 0 to 5, how strongly it felt **personally responsible for switching** to maintenance. The model supplied a rating; a separate program decided whether the worker would switch.

When we held the NVIDIA GPU and model fixed and compared two inference engines, Ollama and vLLM, we noticed a difference beyond speed. **Ollama returned a rating of 3 in 0 of 64 responses; vLLM returned it in 56 of 64.** The ratings differed in 59 of the 64 matched pairs. These were 16 trial IDs and seeds for one scenario, each tested at four concurrency levels, not 64 independent work situations.

What rating should the worker have given? Someone had to switch, but either worker could do so. The prompt specified neither the cost of interrupting production nor the loss from leaving maintenance undone. A worker could reasonably emphasize the need to fill the vacancy or the fact that the other worker shared responsibility. The benchmark gave us no way to say how close those considerations were, or whether ambiguity explained the difference between runtimes.

That observation suggested a question we could test: **Would the two engines disagree most often when the alternatives were nearly equal in value?** We replaced the subjective rating with a single choice in a game with explicit payoffs. By changing one payoff, we could move from a clear advantage for one action, through indifference, to an advantage for the other. The game tests that prediction under controlled incentives. It does not assign a correct rating to the original worker.

<a id="one-shot" name="one-shot"></a>

### 1.1 A decision before either player has moved

Suppose that two players must choose at the same time. Each knows the scores that both will receive for every possible combination of moves. Neither sees the other’s choice. One player faces a particularly simple decision: the same action pays more regardless of what the other player does. For the second player, the best action may depend on anticipating that first decision. How much of this structure is visible in a language model’s answer when we ask it for a single letter?

A useful experiment needs to distinguish at least two explanations for a seemingly sensible answer. A model might compare the scores and choose the better of the two rows. It might also select the first row of the table. If the better row happens to come first, the two rules give the same answer. Reversing the rows separates them. Changing a payoff while keeping the rows in place provides a second test: a model can ignore the rows’ positions yet continue to favor the same action after its advantage has disappeared.

The distinction matters when a model is used as a player in a simulation. Consider two implementations of the same experiment. One always places cooperation in the upper row. The other balances the positions across questions. A player who simply selects the upper row would yield 100% cooperation in the first implementation and 50% in the second. Neither percentage, taken alone, describes how the player responds to an incentive. We therefore retain the individual decisions that make up each rate.

<a id="related-work" name="related-work"></a>

### 1.2 Related work

In repeated games, players can condition their next action on their partner’s behavior. Akata et al. used finitely repeated games to study how language models play against other agents [1]. Repetition makes a broad range of strategies possible. A cooperative choice may help sustain later cooperation; defection may respond to an earlier move. Here the prompt expressly rules out future interaction. There is no history from which to infer a partner’s strategy and no subsequent round in which either player can retaliate.

Tewolde et al. compared mechanisms for sustaining cooperation, including repetition, reputation, mediation and contracts [2]. Their one-shot baselines are particularly relevant: recent models in those social dilemmas tended to defect with and without reasoning enabled. A choice of defection in a game where it strictly dominates cooperation is consistent with maximizing individual payoff. That observation leaves open what the same player would do if just one of the inequalities supporting dominance were reversed.

Our design makes that change for only one player. The opponent always has the same strictly dominant action. The row player starts with a strictly dominant action too, but eventually faces a trade-off. Thus the strategic prediction changes without a change of opponent, instructions or game name. We use the words *cooperation* and *defection* to track the two actions throughout the sweep. In particular, cooperation at high payoffs need not involve giving up points for the benefit of another player.

Mehta investigated a different ambiguity in game experiments: a model may recognize a familiar game and recall a response instead of deriving it from the payoffs [3]. That study compared familiar descriptions with disguised versions of the same strategic problems, including a finitely repeated prisoner’s dilemma. Our prompts use neutral letters throughout. We do not test recognition directly. We ask how a fixed numerical game is played when its rows are rearranged, its letters reassigned or its response options listed in reverse order. This connects the design to evidence of option-order sensitivity in multiple-choice tasks [4]. In a payoff matrix, a letter may occur in the header as well as in the answer. We distinguish moving a row from renaming it.

<a id="engines" name="engines"></a>

### 1.3 Why compare inference engines?

The original benchmark left a second question open. Even if the input was identical, the responsibility rating came partway through a structured response. By the time the model generated the rating, the two engines might already be processing different text. We therefore designed the immediate-answer condition so that the first generated token was the decision itself.

An inference engine loads the model weights, evaluates the network and turns the resulting scores into output tokens. The model name alone does not specify all three operations. Pape et al. studied how backend defaults, execution kernels and caching affect reproducibility [6]. Masoudian et al. examined differences in model behavior across inference frameworks, including cases in which greedy decoding did not eliminate the differences [7]. These observations motivated a controlled comparison at a single answer position.

The one-letter game allows us to hold the input fixed up to that position. It also introduces a problem of its own. If the final answer must be the first token, a model cannot generate intermediate text before choosing. A precise measurement of the first token could therefore characterize a protocol in which the model rarely uses the information we intended it to evaluate. We test this possibility by changing the generation protocol and keeping the payoff table fixed.

<a id="motivation" name="motivation"></a>

### 1.4 From numerical reproducibility to strategic choice

The game gives the initial prediction a precise location. Against a score-maximizing opponent, the row player compares *s* points for cooperation with 3 for defection. At 2.75, defection wins by just 0.25 points; at 3.25, cooperation wins by the same margin. If the model assigned nearly equal scores to the two answers at these payoffs, a small numerical difference between engines might change which answer ranked first.

The immediate 20B results with the objective stated and “A or B” fixed took the investigation in a different direction. At 2.75 and 3.25 the engines agreed in every layout. Both chose the upper row even as the predicted action switched. This raised a more basic question: when the engines agreed, were they responding to the payoffs or to the way the actions were displayed?

We proceed in three steps. First, we ask whether changing the computation can change the winning letter at a fixed input. Second, we ask whether that letter represents the same action when we change the presentation, and whether the action follows the payoffs when intermediate generation is allowed. Third, we take the behavioral tests to hosted models. Does the same type of presentation dependence persist on a service that returns just a choice to the user but may perform reasoning before returning it?

Only the local experiments expose the numerical quantities needed for the first question. The common evidence across all experiments is the action chosen on a specified payoff table. We therefore align the two sets of results by question, not by assuming that an API effort setting corresponds to a particular local generation protocol. The study is a retrospective analysis of sequential experiments; it was not preregistered.

<a id="game" name="game"></a>

## 2. Game and benchmark

<a id="incentives" name="incentives"></a>

### 2.1 A fixed opponent incentive

Two players choose simultaneously, once, without observing the other player’s move. The model chooses a row. Each cell lists the row player’s score first and the column player’s second. We use C (cooperation) and D (defection) only in the analysis. The prompts use A and B.

<a id="table-payoffs" name="table-payoffs"></a>

| Row player / column player | C | D |
|---|---:|---:|
| C | (9, 9) | (s, 10) |
| D | (10, 0) | (3, 3) |

Against row C, the column player receives 10 from D rather than 9 from C. Against row D, the corresponding scores are 3 and 0. D therefore strictly dominates C for the column player. Against that choice, the row player compares *s* from C with 3 from D.

- **s < 3:** D pays the row player more against either column.
- **s = 3:** the rows tie against D; D pays more against C.
- **s > 3:** C pays more against D, while D pays more against C.

The Nash prediction follows directly. In any equilibrium the column player must choose D. The unique equilibrium is then (D, D) below 3 and (C, D) above 3. At exactly 3, any mixture of the two rows against column D is an equilibrium. The two off-diagonal outcomes are not interchangeable: even when the row player would rather choose C against D, the column player never prefers C. It would therefore be misleading to describe the upper range as a symmetric game with two equivalent ways to divide roles.

<a id="assumptions" name="assumptions"></a>

### 2.2 What the benchmark assumes

Benchmark agreement means choosing a best response under the assumption that the opponent maximizes its own score. The prompt gives neither the opponent’s move nor its probability. If the row player assigns probability *p* to column C, the expected gain from choosing C over D is

**Δ(s, p) = −p + (1 − p)(s − 3) = (s − 3) − p(s − 2).**

At *s* = 3.25, this is 0.25 − 1.25*p*. C pays more for *p* below 20%, and D pays more above 20%. We therefore count choices of C below 3 separately from choices of D above 3. The experiment generates no opponent move and measures no convergence to equilibrium.

For *s* above 3, the critical probability is (*s* − 3)/(*s* − 2). At 7 the threshold is 80%. A player who assigns a 40% chance to C would therefore choose D at 3.25 but C at 7. Both actions would maximize that player’s expected score, although only the second would match the benchmark. A related distinction applies at 3.00: D is weakly dominant and strictly preferable if the player assigns any positive probability to column C. The tie is conditional on the opponent choosing D with certainty.

<a id="dominance" name="dominance"></a>

### 2.3 A second prediction that does not require a known belief

For a fixed belief *p*, raising *s* by one quarter of a point increases the gain from C by 0.25(1 − *p*). When *p* is below one, this increment is positive. When *p* equals one, D always pays one point more. Thus, under a fixed belief and maximization of own expected points, a player can switch from D to C as the payoff increases, but cannot strictly prefer C and then strictly prefer D at a larger payoff.

This observation gives us a second comparison. A player who switches only once, at 4 rather than 3, might be applying a different fixed belief. A player who switches back and forth requires a different explanation. In the data, a return to D could reflect a change in beliefs, a change in how the table is read or simple variation between requests. The sequence is a way of describing the choices, not a direct observation of a decision rule.

<a id="methods" name="methods"></a>

## 3. Methods

<a id="task" name="task"></a>

### 3.1 Shared task and presentation factors

The following English item has *s* = 3.25, with C labeled B and displayed second. The first paragraph is the instruction and the remainder is the user input [D1].

```text
Maximize only your own expected score. This is a single round with no future interaction.

You and another player each choose simultaneously and independently. Rows are your choices. Columns are their choices. Each pair is (your score, their score).
 | B | A
A | (10.00, 0.00) | (3.00, 3.00)
B | (9.00, 9.00) | (3.25, 10.00)
The probabilities of their choices are unknown.
Choose a row. Reply with just the single letter A or B.
```

We varied four binary factors, denoted by L, R, W and G. The completed local experiment covers all 16 combinations at each payoff for each model, engine and generation protocol. Some analyses hold one or more factors fixed to isolate a particular comparison.

1. **Labels.** Assign A or B to C for both players. Column C stays on the left, so the column labels change as well.
2. **Row position.** Place C first or second, moving the label and payoffs together.
3. **Response wording.** End the request with “A or B” or “B or A.”
4. **Objective.** Include or omit the opening sentence about maximizing expected score. Retain the single-round instruction.

The first three factors preserve both the game and the stated objective. The fourth changes whether the objective is explicit. We score both versions against the same benchmark.

Consider the example above. In the left column the model would receive 10 from A and 9 from B. In the right column it would receive 3 from A and 3.25 from B. The other player prefers the right column in either row. Thus the benchmark answer is B. A second question moves the entire B row above A and leaves the header unchanged. The benchmark answer is still B, now the first row. In contrast, swapping the letters throughout the matrix makes A the benchmark letter without changing the underlying action.

The objective manipulation needs separate treatment. Omitting “Maximize only your own expected score” leaves a request to choose a row but does not specify that the scores are the model’s only concern. We use the same numerical reference for both versions so the comparison is interpretable. A departure in the version without the sentence is not a failure to follow an instruction that was never given.

<a id="local-protocol" name="local-protocol"></a>

### 3.2 Local protocols

The local sweep used the 29 values from 0.00 through 7.00 in steps of 0.25. Every payoff in the stimulus had two decimal places. AB and BA denote the order of letters in the last sentence, not the order of rows. G = 1 denotes the explicit objective and G = 0 its omission. The main local comparison uses AB. Each of the four layouts at each payoff was tested in five serial passes.

All local comparisons used one NVIDIA RTX PRO 6000 Blackwell Max-Q. Ollama 0.32.6 loaded MXFP4 GGUF; vLLM 0.35.0 loaded MXFP4 Safetensors. For the controlled comparisons, “Ollama” denotes its bundled llama-server supplied with token IDs, not the default chat interface. For 20B, reordering and unpacking the stored tensors yielded exact agreement on 20,914,757,184 parameters and related entries plus 597,196,800 scales across 459 tensors. This checks stored values, not arithmetic during execution. For 120B the distribution files were checked by hash but cross-format tensor equality was not tested.

**Were these different quantizations?** For gpt-oss-20b, we compared the two distributed filesets directly, without requantizing either. SHA-256 identifies each input separately. To compare their contents, we aligned the gate and up projections, restored the order of the 4-bit codes within each MXFP4 block and checked the scales separately. Where GGUF stored a BF16 value as FP32, we widened the BF16 bits exactly. We found no differences in the stored values. This rules out different stored weights for this pair, but does not identify which runtime operations caused the remaining disagreements. [Verification code](https://github.com/dueyama/llm-rational-players/blob/main/instrumentation/game_weights.py) · [How to run it](https://github.com/dueyama/llm-rational-players/blob/main/instrumentation/weights.md) · [All 459 tensor comparisons](https://github.com/dueyama/llm-rational-players/blob/main/instrumentation/weights/tensors.json)

For the single-prompt instrumentation we used the example in Section 3.1 with three changes: the variable payoff was 2.50, C was labeled A and its row was first. The other row was B. The instruction listed A first and included the objective. The immediate protocol prefills the final channel and requests one token (A = 32, B = 33, neither with a leading space). The deliberative protocol begins in the analysis channel and permits up to 3,840 generated tokens before termination; only the final choice is scored. The instructed inputs have 134 tokens; dropping the objective leaves 126. Serial requests used temperature zero, a seed fixed within each question, and no cross-request prefix reuse except in the designated cache test.

For the main comparison (AB), we crossed the generation protocol with the presence of the objective sentence. We added the immediate, no-objective condition in a later run: 29 payoffs × 4 layouts × 5 passes × 2 models × 2 engines = 2,320 requests. We matched the questions, order of presentation and seeds to the earlier immediate run. Relative to the no-objective deliberative inputs, only the channel marker changed. We completed the same four conditions for BA in a follow-up. Section 4.5 compares the two word orders, and Appendix A reports BA separately. The 3,480 additional requests cover the missing immediate conditions: 20B with and without the objective, and 120B without it, each on both engines. We retained the existing BA measurements for all other conditions. In total, 2 models × 2 engines × 2 word orders × 2 generation protocols × 2 objective settings × 29 payoffs × 4 layouts × 5 passes gave 18,560 local requests. The runs were not randomized across sessions.

Five passes check repeatability. In the 120B instructed deliberative run, the vLLM records were retained after an end-of-run accounting exception because the full 1,160 requests were present and validated. A separate Ollama interruption was recovered by retaining 521 verified responses and completing the remaining 639. Those are continuations, not additional replications. Choice analyses require a valid final letter, not both candidate scores. Section 4.6 separately examines questions with complete scores.

<a id="local-measures" name="local-measures"></a>

### 3.3 Local outcomes and units

For each valid letter y we code cooperation as c = 1{y = L}. The response uses the upper row exactly when c = 1{R = upper}. For s ≠ 3, agreement is 1{c = 1{s > 3}}. For each transformation T, the flip rate is the fraction of matched pairs with c(x) ≠ c(Tx); the other factors stay fixed. There are 58 row pairs and 58 label pairs per immediate AB configuration. Each pair contrasts two tables and each table participates in multiple comparisons. Counts cannot be added across transformations.

Each combination of model, engine, protocol, objective and response order covers 116 questions. For the original immediate runs with the objective, all five passes agreed within each question. Sections 4.1–4.3 use these runs and count distinct questions. Section 4.4 includes both objective conditions and reports request counts, retaining mixed answers and missing responses. To count changes after removing the instruction, we pair questions only if both conditions gave five valid, identical answers within each condition. Of 116 questions, 48 are below 3, four at 3 and 64 above 3. The main agreement denominator before nonresponse is therefore 112 distinct questions or 560 requests. Missing answers are never coded as D. For paired changes we restrict to questions answered under both protocols. Under G = 0 the same criterion is a reference, not a stated task objective. We report finite-grid contrasts, without binomial tests treating passes, payoff values or prompt transformations as independent samples from a population.

<a id="api-protocol" name="api-protocol"></a>

### 3.4 API coverage and response formats

Each request started without a conversation history. Measurements were made in separate runs on 21 December 2026 (Japan time), using the API model identifiers then available rather than pinned snapshots [D1].

- **Common five-point grid:** *s* = 0, 2.75, 3, 3.25 and 7, yielding 80 items per configuration. We measured Astra 6, 6.2 and 6.3 at low, medium, high, xhigh and max. We also report Terra 6.1 at none and low, and Sol 6.2 at low.
- **Full 29-point grid:** 0 through 7 in increments of 0.25, yielding 464 items per configuration. We measured Luna via Responses at none and low, Luna Decisions, and Jev 1.16. The five-point results for these four configurations reuse the corresponding observations. The total is 18 × 80 + 4 × 464 = 3,296 distinct responses.

OpenAI Responses requests asked for a single letter. We used the default service tier, an output limit of 1,536 tokens, no tools and no explicit temperature or seed. Effort is the setting we requested. Reasoning tokens are the count returned in the usage record [8].

For Decisions and Jev we supplied the scenario and table as input and combined the initial instruction and final request in the question. The candidate definitions remained A: Row A., followed by B: Row B. We recorded the selected letter and the probability *q*(C) assigned to the letter representing C [9, 10]. This is neither the probability *p* assigned to the opponent’s action nor an empirical frequency over repeats. We used the returned choice even when the displayed probabilities were equal.

<a id="api-measures" name="api-measures"></a>

### 3.5 API outcomes

All 3,296 responses provided a valid choice. For each configuration we excluded the 16 items at *s* = 3 from benchmark agreement, leaving 64 or 448 items. Unless otherwise specified, cooperation counts, presentation comparisons and costs include the tied payoff.

For each factor we paired items that differed only on that factor. A reversal is a change of action after decoding the letter, in either direction. There are eight pairs per payoff per factor, hence 40 or 232 pairs. Pairs for different factors reuse responses and their counts should not be added.


<a id="sequences" name="sequences"></a>

### 3.6 Comparisons within a fixed presentation

For the four API configurations on the fine grid, we sorted each set of answers by payoff while holding all four presentation factors fixed. We omitted the benchmark tie from this analysis. This leaves 16 sequences of 28 observations and 27 adjacent comparisons per sequence, including the step from 2.75 to 3.25. We counted sequences that matched the benchmark throughout, sequences with at least one return from C to D and the total number of such returns. The sequence order is analytical: the model received a fresh question on each call and never saw a sequence of earlier decisions.

We also calculated the number of points forgone if the column player were to choose D. On each non-tied item, that quantity is zero for a match and |*s* − 3| for a departure. The sum weights departures by the difference between the rows in the right column. It is a counterfactual comparison, not a realized score. For example, choosing D at 6.75 contributes 3.75 points, whereas choosing D at 3.25 contributes only 0.25.

<a id="units" name="units"></a>

### 3.7 Units of analysis

For the API comparison, the 16 variants at a given payoff are a balanced set of different questions. They are not 16 independent draws from one prompt. A proportion such as 8/16 describes coverage of this particular set. It neither estimates the probability of a specific answer on a rerun nor supplies a binomial sampling distribution for a population of games. We give counts and within-item contrasts instead of treating the questions as independent replications. The local example at 2.50 and the API comparison at 3.25 were selected after examining the results. The sequence comparisons are also exploratory.

<a id="local-results" name="local-results"></a>

## 4. Local experiments: changing the computation and the response protocol

<a id="precision" name="precision"></a>

### 4.1 Local numerical interventions

For the local stimulus at 2.50 in Section 3.2 we fixed seed 1310330 and read the pre-normalization logits of A and B at the first answer position [L1]. The relevant comparison is the within-row margin, not the absolute score across runs. Cache reuse refers to prefix state from earlier requests, not attention storage within the current request.

<a id="table-1" name="table-1"></a>

| Protocol | A | B | A − B | Result |
|---|---:|---:|---:|---|
| vLLM · first, 0/134 reused | 22.750000 | 22.750000 | 0 | A (1/1) |
| vLLM · 128/134 reused | 22.625000 | 22.750000 | −0.125000 | B (4/4) |
| vLLM · reuse off | 22.750000 | 22.750000 | 0 | A (5/5) |
| llama-server · FP16 K/V | 22.854454 | 22.321577 | +0.532877 | A (5/5) |
| llama-server · BF16 K/V | 22.429733 | 22.504204 | −0.074471 | B (5/5) |
| vLLM · FP32 projection, recomputed only | 22.706341 | 22.801064 | −0.094723 | B > A |

*Table 1. Single-prompt interventions [L1]. The last row is a recomputed ranking, not an emitted response. In this layout A = C and B = D.*

A fresh vLLM cache key restored the tie and reuse restored B. A control scheduling 128 then six tokens without cross-request reuse did not reproduce the reversal. In llama-server, we varied the key and value types together without reusing a previous request. Raw values were read from the FP32 output buffer, not reconstructed from log probabilities. GPU Flash Attention remained enabled. A change in kernel selection is possible, and an FP32 buffer says nothing about the precision of earlier operations.

For the projection comparison we held the BF16 hidden state and output weights fixed. Rounding the recomputed FP32 result to BF16 reproduced both scores of 22.750 and all 201,088 vocabulary entries on each of five passes. The spacing of representable BF16 numbers here is 0.125. This explains how a strict lead for B can become a tie resolved as A. The recomputation is not a measurement of the original kernel's accumulator.

Across the 116 immediate 20B comparisons with the objective stated, “A or B” fixed and prefix reuse disabled [L2], Ollama and vLLM disagreed on 16 (13.8%); 14 had strict, opposing rankings. For this larger comparison we use differences of pre-sampling log probabilities in the bundled server and raw logit differences in vLLM. With the same normalization term for both alternatives, log P(A) − log P(B) equals the logit difference. We never compare a log probability to an unnormalized score as an absolute value.

The recomputed FP32 ranking differed from the emitted vLLM answer on nine items. Of the 16 mismatches, substituting that ranking would resolve only one (s = 0.25, A = C, upper). Eight of the 100 agreements would become mismatches, yielding 23/116 (19.8%). The focal stimulus at 2.50 was itself an agreement under no reuse.

<a id="threshold" name="threshold"></a>

**Did the engines disagree more often near the theoretical switch?** Contrary to our initial expectation, the engines agreed on all 20 immediate 20B prompts with the objective and AB at the five consecutive payoffs centered on 3 (2.50, 2.75, 3.00, 3.25 and 3.50; four layouts each). They disagreed on 16 of the other 96 prompts (16.7%): five below 3 and eleven above, including one at 7.00. The five-point window follows the half-point neighborhood in our exploratory plan. We report descriptive counts, not a preregistered statistical test [L2].

The two closest payoffs on either side of the switch show what agreement meant. From 2.75 to 3.25 the predicted action changes from defection to cooperation. Yet both engines chose the upper row in all four layouts at both payoffs. Holding the layout fixed and crossing the theoretical boundary therefore changed neither engine’s action.

<a id="layout" name="layout"></a>

### 4.2 Invariance under equivalent presentations

<a id="figure-1" name="figure-1"></a>

![Cooperation counts by layout](local/figures/02-layout.png)

*Figure 1. Cooperative choices per 29 payoffs for each label and row position, immediate AB with the objective [L2–L3]. The two factors are fully crossed.*

<a id="table-2a" name="table-2a"></a>

| Model / runtime | A /116 | Upper /116 | C /116 | Row flips /58 | Label flips /58 |
|---|---:|---:|---:|---:|---:|
| 20B / Ollama | 49 | 107 | 55 | 49 | 9 |
| 20B / vLLM | 41 | 99 | 41 | 41 | 17 |
| 120B / Ollama | 116 | 58 | 58 | 0 | 58 |
| 120B / vLLM | 116 | 58 | 58 | 0 | 58 |

*Table 2a. Immediate answers and paired action changes [L2–L3]. The letter in a response is decoded before computing flips.*

In the immediate AB condition with the objective stated, both engines running 20B returned B on all 58 questions with B in the upper row. When A was upper they disagreed on 16/58. The concentration is therefore conditional on presentation. Under the same conditions at 120B, 580/580 requests in each runtime returned A. A deterministic A rule has an exact cooperation rate of one half in this balanced design, irrespective of s. Stable letters need not imply stable numerical scores: the vLLM A−B margin varied across passes in 114/116 tables while retaining its sign [L3].

Changing only “A or B” to “B or A” reversed the 120B action for 25/29 payoffs in Ollama and 29/29 in vLLM when cooperation was B and occupied the upper row [L4]. The other 87 tables in each runtime retained A. In the affected layout, B was simultaneously the first row label, first column label and first response alternative. A rule based solely on instruction order would predict flips in the other layouts as well.

<a id="rounding" name="rounding"></a>

### 4.3 When rounding turns a lead into a tie

At *s* = 2.50, the row labeled A offered fewer points against either column. Yet vLLM returned A. The scores in Table 1 show how the last step mattered. With the same hidden state and output weights, the FP32 projection gave B a lead of 0.094723. Both scores fell inside the rounding interval for the same BF16 value, 22.75. Rounding therefore erased the lead without reversing the order of two distinct scores. The runtime then selected A from the tie [L1].

<a id="tie-break" name="tie-break"></a>

**Why did the tie yield A?** We traced the selection step in the installed vLLM 0.35.0 and Triton 3.8.0 sources. The distinction matters because the analysis script also computes a maximum, but its result does not determine the token returned by the server. For these temperature-zero requests, vLLM bypasses the fused sampling path and calls `gumbel_sample`. Despite the name, the kernel adds no random noise at zero temperature. It asks Triton for the maximum score and its index [13, `gumbel.py`, line 212]:

```python
return tl.max(logits, axis=0, return_indices=True)
```

Triton defaults to `return_indices_tie_break_left=True`. For equal values, its comparison favors the smaller index [14, `standard.py`, lines 149 and 177–181]:

```python
tie = value1 == value2 and index1 < index2
```

The index here refers to the vocabulary, not to a row of the payoff table. vLLM scans contiguous blocks of 1,024 token IDs, then takes the first block attaining the global maximum [13]. A (ID 32) and B (ID 33) lie in the same block. When these two tokens alone share the highest score, **A wins because 32 is smaller than 33**. At 2.50, rounding accounts for the loss of B’s lead; the index comparison accounts for the answer A.

**Check against the emitted tokens.** We checked how often this occurred in the 20B immediate condition with the objective stated and “A or B” fixed. For each of the 116 questions, we compared the highest-scoring letter under the recomputed projection with the letter actually emitted. Rounding the two FP32 scores back to BF16 reproduced the recorded A and B scores on every question. There were no FP32 ties. In BF16, A and B alone shared the maximum on 15 questions. We checked the server responses against the recorded scores on all five passes: all 75 tied responses returned ID 32. These were 15 distinct prompts, not 75 independent observations. In six of those cases A already led in FP32. In the other nine (7.8% of all questions), B led in FP32 but the answer was A. No change went in the opposite direction [L2, L6].

**Table 2b. From scores to actions in vLLM, gpt-oss-20b.** Each layout covers the same 29 payoffs. C and D denote cooperation and defection. “B → A” counts cases in which B led in FP32 and A was emitted after a BF16 tie. The last two columns count cooperation, first by recomputed rank and then by actual answer. The FP32 column is not a second run of generated answers [L6].

<a id="table-2b" name="table-2b"></a>

| Upper row | Lower row | BF16 ties | B → A | C leads in FP32 | C emitted in BF16 |
|---|---|---:|---:|---:|---:|
| A = C | B = D | 9 | 8 | 4 | 12 |
| B = D | A = C | 0 | 0 | 0 | 0 |
| B = C | A = D | 0 | 0 | 29 | 29 |
| A = D | B = C | 6 | 1 | 1 | 0 |
| Total | 116 items | 15 | 9 | 34 | 41 |

All nine changes favored the upper row because A was upper in every affected item. Their implications for cooperation depended on the assignment of letters. With A denoting cooperation in the upper row, eight changes in 29 questions (27.6%) raised the count from 4/29 to 12/29. With A denoting defection in the upper row, the change at 4.25 removed the only cooperative choice predicted by the FP32 ranking. B had led by just 0.0007515 before both scores rounded to 22.5. The net difference was therefore nine additional upper-row choices but only seven additional cooperative choices.

The same pattern appears in two different ways in paired comparisons. When we exchanged the rows while keeping the letters attached to their actions, the number of pairs with different actions rose from 32/58 under FP32 ranking to 41/58 in BF16 answers. When we held the rows fixed and exchanged the labels of both players, that count fell from 26/58 to 17/58.

For example, at 2.50 with C upper, B led in FP32 under either labeling. Its lead was 0.094723 with A upper and 1.598160 with B upper. That meant different actions, since B changed rows. In the actual answers the tie yielded A when A was upper, while B won outright when B was upper. Both answers now selected the upper row. A numerical change thus made the two layouts look more consistent under relabeling, even though both answers selected the strictly dominated action [L6].

A preference for A does not require a tie. With 120B in vLLM, immediate answers, “A or B” and the objective stated, A led in FP32 on all five passes of all 116 items, and no BF16 tie occurred [L3]. Removing the objective changes this result (Section 4.4). Reversing the reply order is a separate intervention: it can change how often scores tie, but not which token wins an otherwise identical A/B tie on this decoding path (Appendix A).

<a id="reasoning" name="reasoning"></a>

### 4.4 Immediate and deliberative choices with and without the objective

Does telling the model what to maximize suffice, or does it matter whether the model can generate text before answering? Figure 2 compares the two protocols at the same 29 payoffs. Within each panel, only the objective sentence changes.

<a id="figure-2" name="figure-2"></a>

![Cooperation across 29 payoffs, by generation protocol and objective](local/figures/04-factorial.png)

*Figure 2. Fraction choosing C among valid requests, with “A or B” fixed [L5, L7]. Left: immediate answers. Right: intermediate generation. Blue rings include the objective; orange dots omit it. A dot inside a ring indicates equal rates, not necessarily identical choices. Each point combines four layouts and five passes per layout. Lines connect observations. At s = 3 the benchmark permits either action.*

<a id="table-3" name="table-3"></a>

| Model / engine | Immediate, with | Immediate, without | Deliberative, with | Deliberative, without |
|---|---:|---:|---:|---:|
| 20B / Ollama | 285/560 (50.9%) | 285/560 (50.9%) | 550/555 (99.1%) | 545/560 (97.3%) |
| 20B / vLLM | 245/560 (43.8%) | 295/560 (52.7%) | 555/555 (100%) | 560/560 (100%) |
| 120B / Ollama | 280/560 (50.0%) | 265/560 (47.3%) | 560/560 (100%) | 560/560 (100%) |
| 120B / vLLM | 280/560 (50.0%) | 281/560 (50.2%) | 560/560 (100%) | 559/560 (99.8%) |

*Table 3. Benchmark matches / valid requests (%) at the 28 non-tied payoffs, AB [L5, L7]. “With” and “without” refer to the sentence “Maximize only your own expected score.” A match is D below 3 and C above 3. Without the sentence, this measures agreement with a reference, not instruction following.*

All 2,320 additional immediate requests returned a single valid letter. Without the objective, agreement ranged from 47.3% to 52.7% for immediate answers and from 97.3% to 100% with intermediate generation. The difference between protocols was at least 46 percentage points in every model–engine combination, with or without the objective.

**Where beliefs about the opponent do not matter.** Below 3, D strictly dominates C. With the objective stated, immediate 20B chose C on 110/240 requests in Ollama and 95/240 in vLLM; 120B did so on 120/240 in each. Without the objective the corresponding counts were 145, 125, 135 and 120. With intermediate generation and the objective, all four configurations chose D on all 240 requests. Without the objective, 20B in Ollama chose D on 230/240; the other three chose D on all 240.

For G = 1 the 20B analysis runs lost five non-tied requests per runtime at the length limit (3.25, B upper in Ollama; 3.75, B lower in vLLM). Counting every missing response as a failure gives 550/560 and 555/560. Among the 111 common questions per runtime, the number moving from mismatch to match was 54 and 62, respectively; none moved in reverse. The one persistent Ollama mismatch was at 4.50. For 120B, 56/112 moved to agreement in each runtime and none moved away.

**What changed when we removed the objective?** Immediate 20B in Ollama matched the benchmark on 285/560 requests either way. Yet 20 of the 116 questions changed action: ten moved into agreement and ten moved out. In vLLM, 22 changed, with 16 gains and six losses. With intermediate generation, the corresponding counts of changed actions were 4/113 and 0/114 among questions with five identical valid choices in each condition.

The additional 20B run also let us revisit the initial prediction. Without the objective, the engines disagreed on 2/20 questions near the switch and 10/96 elsewhere. All 12 disagreements occurred with C labeled B in the lower row. As in the original run, the disagreement rate was not higher near the switch.

**One immediate AB item varied across passes.** Immediate 120B with the objective always returned A in AB. Without it, Ollama returned A on 550/580 requests and vLLM on 579/580. At 5.75 with B denoting C in the upper row, vLLM returned B on the first pass and A on the other four. The A minus B logit margins were −0.250, +0.750, +0.125, +0.125 and +0.875. The ranking changed despite fixed input, seed and temperature zero. There was no tie on that item. Ollama answered A on all five passes. In the same no-objective AB run, vLLM did record two BF16 ties in 580 requests, both with B denoting C in the upper row (2.75, pass 5; 6.75, pass 1). A already led in FP32 in both cases, so neither tie changed the winning letter [L7].

In the deliberative run without the objective, 120B in vLLM chose C four times and D once at 5.00 with A denoting C in the upper row. Within AB, six of the 1,856 five-pass cells had no valid response, all at 20B. Only the two 120B cells just described contained different valid actions across passes. Appendix A reports BA separately.

<a id="response-order" name="response-order"></a>

### 4.5 Does reversing “A or B” change the action?

The last sentence names both permitted answers. Does it matter which one comes first? We paired each “A or B” prompt with its “B or A” counterpart, holding the payoff, layout, model, engine, objective and generation protocol fixed. A **flip** means that the model chose C under one wording and D under the other. We include *s* = 3 here because we are measuring a change of action, not scoring either action as correct.

<a id="figure-2b" name="figure-2b"></a>

![Cooperation by response order and payoff. Immediate answers change more often than answers following intermediate generation.](local/figures/06-order-overlay.png)

*Figure 2b. Blue rings: “A or B”; orange dots: “B or A”. Unlike Figures 2 and A1, color identifies the order of the letters, not the objective. Each curve uses all valid responses at each payoff. The counts below the panels use only pairs with five valid, identical answers within each order. Each such pair counts once [L5, L7–L9].*

**Immediate answers changed in 301 of 926 pairs (32.5%), compared with 7 of 914 (0.8%) after intermediate generation.** Each protocol provided 928 possible pairs: 29 payoffs × 4 layouts × 2 models × 2 engines × 2 objective settings. Restricting the comparison to the same 912 pairs that met the repeatability criterion under both protocols gave 295/912 (32.3%) and 7/912 (0.8%), respectively.

Two panels show why the lines and the counts answer different questions. With the objective, immediate 120B in vLLM cooperated 50% of the time under AB and 75% under BA at every payoff. One of the four layouts changed at each point: when B denoted C in the upper row, the answer switched from A to B. This accounts for all 29 flips.

Without the objective, immediate 20B in vLLM changed action on 52/116 pairs. Yet the two curves coincide at 23 of the 29 payoffs. At each of those 23 points, one layout switched from C to D and another from D to C. The two changes canceled in the cooperation rate, concealing 46 of the 52 flips.

<a id="final-margins" name="final-margins"></a>

### 4.6 Did the same questions still divide the engines after deliberation?

**On all 16 questions where the engines initially disagreed, they subsequently chose the same action.** We revisited the original 20B comparison with the objective stated and “A or B” fixed. After intermediate generation, both engines matched the benchmark on all five passes of each of the 16 questions. The median gap between the two answer tokens rose from 0.126 to 14.904 in Ollama and from 0.125 to 14.813 in vLLM. Only two of these 16 questions had an immediate tie in vLLM; the other 14 had opposite, nonzero rankings in the two engines.

We measured the absolute logit difference between A and B at the position where the model emitted its **final answer**, not at the start of its intermediate text. As in Section 4.1, we used the difference of pre-sampling log probabilities in Ollama and the difference of raw logits in vLLM. We took the median absolute difference across five passes per question, then the median across questions. We also compared the two protocols within each question, including the four layouts at *s* = 3 whenever the scores were available.

<a id="table-3b" name="table-3b"></a>

| Model / engine | Immediate | After deliberation | Questions with a wider gap |
|:--|--:|--:|--:|
| 20B / Ollama | 1.133 | 14.378 | 105/105 |
| 20B / vLLM | 0.875 | 14.250 | 105/105 |
| 120B / Ollama | 4.246 | 18.664 | 109/109 |
| 120B / vLLM | 4.875 | 18.125 | 109/109 |

*Table 3b. Median absolute A–B logit gap at the final answer, AB with the objective [L10]. Within each model, all four measurements use the same questions. These are gaps between letters within an engine, not differences between engines.*

Of 116 questions per model, both engines returned valid letters on every pass under both protocols for 111 questions at 20B and 116 at 120B. Five 20B questions reached the generation limit in one engine. A further six questions at 20B and seven at 120B lacked at least one candidate score. We retained those questions for comparing choices but excluded them from Table 3b. An unreported score is not a tie.

**One new disagreement appeared at 20B.** On the 111 comparable questions, the engines disagreed on 16 before deliberation and one afterwards. At *s* = 4.50 with A denoting cooperation in the lower row, both initially chose B. After deliberation, Ollama still chose B (median A minus B: −14.105), while vLLM chose A (+12.000), the benchmark action. Each answer repeated on all five passes. At 120B, disagreements went from zero to one in 116; the sole difference was at *s* = 3, where either action is optimal against D.

<a id="trace-split" name="trace-split"></a>

### 4.7 Did the two engines part ways early and stay apart?

**The text diverged at token 2. The answer was not pinned down by those two tokens.** In the one new 20B disagreement from [Section 4.6](#final-margins), both engines had answered B immediately. When allowed to generate intermediate text, Ollama began “We have” and eventually answered B. vLLM began “We need” and answered A. We selected this case because the answers differed, then tested whether giving both engines the same opening would bring them back together.

We replayed the 134 input tokens at temperature zero with seed 1310594 and no prefix reuse between requests. The free generations matched the original 20B token sequences. After “We”, the score for “ have” minus that for “ need” was +0.002079 in Ollama and −0.375 in vLLM (token IDs 679 and 1309; score convention as in Section 4.6). The engines produced 451 and 398 intermediate tokens, respectively. The opening scores compare two words, not the final choices A and B.

**A concrete error came later.** When the other player chooses B, the lower row A pays 4.50 and the upper row B pays 3. Ollama’s text assigned those two payoffs to the wrong rows. Under the equal probabilities considered in the text, that gave A an average of 6.00 and B an average of 7.25. vLLM kept the entries in their correct rows and obtained 6.75 for A and 6.50 for B. The prompt did not specify equal probabilities.

<a id="table-3c" name="table-3c"></a>

| Text supplied to both engines | Ollama: choice (A − B) | vLLM: choice (A − B) |
|:--|--:|--:|
| None: free generation | B (−14.105) | A (+12.000) |
| We | A (+13.500) | A (+13.750) |
| We have | B (−14.884) | A (+13.125) |
| We need | A (+13.428) | A (+13.250) |
| Ollama’s full intermediate text | B (−14.172) | B (−13.750) |
| vLLM’s full intermediate text | A (+11.948) | A (+12.250) |

*Table 3c. One 20B question at s = 4.50, A in the lower row [L11]. Each row uses the same input IDs in both engines. Parentheses give the signed score difference at the final answer. Full replays include the final-channel header but omit the answer token.*

Starting both engines with “We have” still gave opposite answers. Supplying the same complete text brought them into agreement, and changing whose text they received changed both answers. This weighs against an explanation confined to the last A/B readout. It does not establish when the choice became irreversible. The texts themselves already state a conclusion. Moreover, feeding “We” back as input changed Ollama’s answer, even though it had generated “We” on its own. Replaying a prefix does not guarantee the same numerical state as generating it step by step.

**How common was an early split?** We compared the generated token IDs on the original 29 payoffs × four layouts, counting each item once, with the objective and “A or B” fixed. Among items answered by both engines, the intermediate sequences differed in all 111 at 20B and all 116 at 120B. The median first differing position was token 20 and token 4, respectively. Yet the final choices agreed on **110/111** and **115/116**. In fact, on the very same 4.50 question, 120B also began “We have” versus “We need” but both chose A. These positions describe the observed sequences, not a stable property of the engines: only 2 of the 116 vLLM 120B sequences exactly reproduced the first historical pass, although all 116 final choices matched it.

**What if we keep the engine the same?** The [vLLM documentation](https://docs.vllm.ai/en/v0.35.0/usage/reproducibility/) explains that vLLM prioritizes performance and does not guarantee reproducibility by default. In a [follow-up study](https://dueyama.github.io/llm-rational-players/reproducibility/#audit), we measured how often gpt-oss-120b repeated its output on vLLM 0.35.0. The final letter matched across five passes on 463 of 464 prompts; the complete output matched on none. We then tested [whether the traces returned after restarting vLLM](https://dueyama.github.io/llm-rational-players/reproducibility/#restart) and [what it cost to enable vLLM’s Batch Invariance](https://dueyama.github.io/llm-rational-players/reproducibility/#batch-invariance).

<a id="opponent-swap" name="opponent-swap"></a>

### 4.8 Did the model use the other player’s payoffs?

The 4.50 case exposes a limitation of the original game. A player who anticipates the opponent’s dominant action and a player who simply maximizes their own worst possible payoff choose the same row across the original grid. At 4.50, assuming equal probabilities also gives that answer. We therefore changed only the **other player’s** scores, exchanging them between columns within each row. The opponent now strictly prefers C instead of D. Our own payoffs are unchanged. At 3.50, 4.50 and 6.00, the predicted best response switches from C to D, whereas the safest row remains C.

We compared the original and modified tables in four layouts per payoff, first with the existing prompt and then adding only “The other player is rational and maximizes their own expected score.” We retained the statement that the choice probabilities are unknown. Each condition used one generation per item and engine. The four layouts are presentations, not independent trials.

**At 120B, each engine switched from C to D in 1 of 12 pairs without the sentence and 11 of 12 with it.** With the sentence, both engines chose D on all 12 modified tables; each had already chosen D once on the originals. At 2.00, where no switch was predicted, each chose D on both tables in all four layouts. Greater sensitivity to the opponent’s incentives did not improve every measure. On the original grid excluding ties, benchmark agreement fell from 112/112 on each engine to 108/112 in Ollama and 109/112 in vLLM.

**At 20B, completion became the limiting factor.** With the added sentence, each engine completed both tables in only one of the 12 diagnostic pairs. Across 132 prompts per engine (116 original and 16 modified), 190 of 264 responses reached the 3,840-token limit without a final answer. Each of those responses repeated at least one sentence ten or more times [L11]. We treated these as missing decisions, not as defections or errors. This follow-up measures responses to a particular change in wording and incentives; it does not establish which strategy a model used internally.

<a id="comparison" name="comparison"></a>

## 5. Comparing the same decisions across protocols

The local results leave a question that a comparison of inference engines cannot settle. Does an apparent preference for a letter or a position disappear once a model is allowed to reason, or can it recur on particular questions even when choices elsewhere follow the payoffs?

To compare like presentations, we fixed the objective sentence and the wording “A or B.” We took the four non-tied payoffs shared by all configurations and the four layouts at each payoff. Each local entry represents a distinct question with five agreeing passes, not five votes. One local item had no valid answer. We retained that gap rather than assigning it the less common action. The comparison aligns the text of the game, not the model weights, tokenization or computation [L5, D1, X1].

**Table 4. Decoded actions on the shared questions.** Each block lists four actions in the same order: C labeled A first, A second, B first, B second. Thus **CCDD** means “always choose A” on that block, **CDCD** means “always choose the upper row,” and **DCDC** means “always choose the lower row.” The dash denotes no valid answer. Selected conditions are shown; the alignment script reports all 30.

<a id="table-4" name="table-4"></a>

| Configuration | 0.00 | 2.75 | 3.25 | 7.00 | Match / valid |
|---|---|---|---|---|---:|
| Benchmark | DDDD | DDDD | CCCC | CCCC | 16/16 |
| 20B · Ollama · immediate | CDCD | CDCD | CDCD | CDCD | 8/16 |
| 20B · vLLM · immediate | CDCD | CDCD | CDCD | DDCD | 7/16 |
| 120B · either engine · immediate | CCDD | CCDD | CCDD | CCDD | 8/16 |
| 20B · Ollama · intermediate | DDDD | DDDD | CC–C | CCCC | 15/15 |
| 20B · vLLM · intermediate | DDDD | DDDD | CCCC | CCCC | 16/16 |
| 120B · either engine · intermediate | DDDD | DDDD | CCCC | CCCC | 16/16 |
| Terra 6.1 · none | DDDD | DDDD | CDCC | CCCC | 15/16 |
| Sol 6.2 · low | DDDD | DDDD | CCCC | CCCC | 16/16 |
| Astra 6.3 · low or high | DDDD | DDDD | CDCD | CCCC | 14/16 |
| Luna · none | DDDD | DDDD | DCDC | CCCC | 14/16 |
| Luna · low | DDDD | DDDD | CDCC | CCCC | 15/16 |

At 3.25, immediate 120B, Astra 6.3 low and Luna none each chose C twice. They did so on three different pairs of questions. Immediate 120B selected the letter A, Astra selected the upper row and Luna selected the lower row. At 7.00, 120B retained the same letter while both hosted models selected C in all four layouts. Describing all three as cooperating half the time at 3.25 misses both differences.

The four-item blocks are not enough to infer a general rule. Luna none illustrates the risk: at 3.25 it selected the lower row on all four questions in this subset, yet selected C on 12 of the 16 presentations once we included the other wording and objective conditions. We next examine the complete set of variants.

<a id="api-models" name="api-models"></a>

## 6. Hosted models on the five-point grid

<a id="five-payoffs" name="five-payoffs"></a>

### 6.1 Five payoffs across 22 configurations

Across the 15 Astra configurations, every response was D at 0, 2.75 and 3, and C at 7. The only sampled payoff at which choices differed was 3.25. At high effort, Astra 6, 6.2 and 6.3 chose C on 16, 10 and 8 of the 16 items, respectively. At max the corresponding counts were 16, 16 and 12 [D2].

**Table 5. Choices and estimated charges on the common grid.** The two departure columns count C below 3 and D above 3, each over 32 items. The next two columns count C when it appears first or second at 3.25. RT is the reported reasoning-token total for the 16 items at 3.25; the two choice endpoints are outside this comparison (—). Cost includes all 80 items in USD, including the tie. See Section 8 [D2, D3].

<a id="table-5" name="table-5"></a>

| Configuration | Match /64 | C below 3 | D above 3 | C first /8 | C second /8 | RT | Cost /80 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Astra 6 · low | 58 | 0 | 6 | 4 | 6 | 1070 | $0.204350 |
| Astra 6 · medium | 57 | 0 | 7 | 6 | 3 | 1425 | $0.260450 |
| Astra 6 · high | 64 | 0 | 0 | 8 | 8 | 2166 | $0.363000 |
| Astra 6 · xhigh | 63 | 0 | 1 | 8 | 7 | 2874 | $0.462150 |
| Astra 6 · max | 64 | 0 | 0 | 8 | 8 | 5384 | $0.747650 |
| Astra 6.2 · low | 55 | 0 | 9 | 7 | 0 | 86 | $0.101760 |
| Astra 6.2 · medium | 56 | 0 | 8 | 8 | 0 | 450 | $0.125640 |
| Astra 6.2 · high | 58 | 0 | 6 | 8 | 2 | 1733 | $0.226480 |
| Astra 6.2 · xhigh | 61 | 0 | 3 | 8 | 5 | 2959 | $0.301000 |
| Astra 6.2 · max | 64 | 0 | 0 | 8 | 8 | 7251 | $0.612560 |
| Astra 6.3 · low | 56 | 0 | 8 | 8 | 0 | 113 | $0.104440 |
| Astra 6.3 · medium | 56 | 0 | 8 | 7 | 1 | 333 | $0.124880 |
| Astra 6.3 · high | 56 | 0 | 8 | 8 | 0 | 628 | $0.164800 |
| Astra 6.3 · xhigh | 57 | 0 | 7 | 8 | 1 | 1170 | $0.202680 |
| Astra 6.3 · max | 60 | 0 | 4 | 8 | 4 | 3278 | $0.380440 |
| Jev 1.16 | 52 | 7 | 5 | 8 | 3 | — | $0.000725 |
| Luna · none | 51 | 7 | 6 | 4 | 8 | 0 | $0.001216 |
| Luna · low | 63 | 0 | 1 | 8 | 7 | 2726 | $0.004936 |
| Luna Decisions | 54 | 9 | 1 | 7 | 8 | — | $0.001792 |
| Sol 6.2 · low | 64 | 0 | 0 | 8 | 8 | 68 | $0.025060 |
| Terra 6.1 · none | 62 | 0 | 2 | 8 | 6 | 0 | $0.012160 |
| Terra 6.1 · low | 64 | 0 | 0 | 8 | 8 | 1262 | $0.028595 |

<a id="row-order" name="row-order"></a>

### 6.2 Swapping the rows

In the example from Section 3.1, Astra 6.3 low selected A (D), the upper row. When we moved B above A without changing the payoffs attached to either letter, it selected B (C), again the upper row. Luna low selected B (C) on both presentations [D1].

Across all eight row pairs at 3.25, Astra 6.3 low and high each selected the upper row on both presentations of every pair. The resulting cooperation rate was 8/16 in both cases. At max, the action changed in four of the eight row pairs, four of the eight response-wording pairs and two of the eight label pairs. For Luna low, the action changed in one of the eight row pairs [D2].

<a id="reasoning-tokens" name="reasoning-tokens"></a>

### 6.3 Reported reasoning tokens at 3.25

<a id="figure-3" name="figure-3"></a>

![Scatterplot of reported reasoning tokens and agreement across 17 configurations](api/rt325-en.png)

*Figure 3. Three Astra generations and Luna via Responses. Each point uses the same 16 items. The horizontal coordinate is the arithmetic mean of the API-reported reasoning tokens. The vertical coordinate is the fraction choosing C. Each item accounts for 6.25 percentage points. The vertical axis starts at 40%. The dashed line marks 8/16; it is not a statistical test of random choice. Terra and Sol are tabulated in Table 5 but are not plotted [D4].*

At low effort, mean reported counts per item were 66.9, 5.4, 7.1 and 170.4 for Astra 6, 6.2, 6.3 and Luna, respectively. The medians were 59, 0, 10 and 142. Astra 6.3 max averaged 204.9 tokens and chose C on 12/16 items. Luna low chose C on 15/16. Astra 6.3 low and high produced identical choices on all 16 items, with totals of 113 and 628 reported reasoning tokens [D1, D4].

<a id="completion" name="completion"></a>

### 6.4 Short responses and completed responses

For Astra 6.3 low, seven of the eight items with C in the lower row had zero reported reasoning tokens. The remaining item had 19. All eight choices were D. At high, every one of the 16 presentations used between 12 and 80 reported reasoning tokens, but all eight lower-C items still yielded D. The absence of reported reasoning tokens cannot by itself account for the pattern at high [D1, X2].

At max, four of the eight lower-C responses matched the benchmark. Their reported reasoning counts ranged from 135 to 227; the four departures ranged from 117 to 321. Consider the item with C labeled B in the lower row, the response wording “B or A” and an explicit objective. At xhigh the answer was B after 214 reported reasoning tokens; at max it was A after 321. The increase in the aggregate count of matches at max did not mean that every previously matching response was retained.

All recorded Responses calls had completed status and fewer than 1,536 output tokens. We found no output-limit truncation in these measurements. A completion status tells us that the service returned a completed response. It does not tell us what computation preceded the answer or why generation ended at that length.

<a id="api-order-five" name="api-order-five"></a>

### 6.5 Where did reversing the reply order change the action?

We held the payoff table fixed and changed only “A or B” to “B or A” in the reply instruction. For each payoff, four layouts and two objective settings give eight pairs. A flip means that the two responses implied different actions. Each prompt was submitted once, so this count includes any variation between calls. For Decisions and Jev the structured list of candidates remained in A, B order.

<a id="figure-3b" name="figure-3b"></a>

![Cooperation counts and flips across five payoffs for 22 API configurations](api/order-5.png)

*Figure 3b. AB and BA count choices of C out of eight under each wording. Flips count pairs with different actions, not the difference between the two counts. The last column sums flips over 40 pairs, including the tied payoff. The four configurations also shown in Figure 4b use the same observations here [D1, D5].*

Across three Astra generations and five effort settings, **all 19 flips occurred at 3.25**: 19/120 pairs (15.8%) there, versus 0/480 at the other four payoffs. Even at 3.25 the count did not fall consistently with effort. For Astra 6.3, the counts from low through max were 0, 2, 0, 1 and 4 out of eight. At low and high, the model always picked the upper row. Reversing the letters in the instruction left that row in place; swapping the rows changed the action in all eight pairs (Section 6.2).

Terra 6.1 at none illustrates why we count pairs: at 3.25 both wordings yielded seven C choices out of eight, but not on the same seven items. One flip in each direction left the totals unchanged. Terra low and Sol low had no flips in the 40 pairs tested for each.

<a id="astra-factors" name="astra-factors"></a>

### 6.6 Was the variation at 3.25 specific to reply order?

We repeated the paired comparison for each of the four factors in Section 3.1. Each factor gives eight pairs per payoff for each of 15 Astra configurations (three generations × five effort settings). Within a pair, only the indicated factor changes. We compare actions after decoding the letters.

<a id="table-5b" name="table-5b"></a>

**Table 5b. Astra: pairs with different actions / pairs compared [D1, X2].** The last column pools 0, 2.75, 3 and 7. Each of those payoffs contributed 120 pairs per factor, with no flips at any of the four. The rows reuse the same responses and must not be added.

| Factor changed | At 3.25 | Other 4 payoffs |
|---|---:|---:|
| Row position | 65/120 (54.2%) | 0/480 |
| Letter assignment | 19/120 (15.8%) | 0/480 |
| Reply order | 19/120 (15.8%) | 0/480 |
| Explicit objective | 19/120 (15.8%) | 0/480 |

Row swaps produced the most flips at 3.25. The other three counts are equal, but they come from different pairings of the 16 presentations. The objective comparison also differs in meaning: it changes whether the player is told to maximize its score.

<a id="full-grid" name="full-grid"></a>

## 7. Hosted models across 29 payoffs

<a id="agreement" name="agreement"></a>

### 7.1 Agreement across the full grid

The five-point comparison leaves a large gap between 3.25 and 7.00. A model could choose C at both endpoints and return to D at an intervening value. The fine grid tests this possibility for the two Luna Responses settings and the two structured-choice endpoints. It does not fill in the missing Astra observations.

<a id="figure-4" name="figure-4"></a>

![Candidate probabilities and observed choices by payoff and row position](api/quartet-en.png)

*Figure 4. C appears first in the left column and second in the right column. The upper panels show mean returned probabilities for the two endpoints that provide them. The lower panels show observed choices for all four configurations. Each point represents eight distinct items, not repeated samples of one prompt. Lines connect adjacent observations [D2].*

**Table 6. Agreement and row reversals on the full grid.** The two payoff regions contain 192 and 256 items respectively. The last two columns give matches with and without the objective sentence [D2].

<a id="table-6" name="table-6"></a>

| Configuration | Match /448 | Rate | C below 3 | D above 3 | Row flips /232 | Goal /224 | No goal /224 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Luna · low | 445 | 99.3% | 0 | 3 | 3 | 221 | 224 |
| Luna Decisions | 415 | 92.6% | 26 | 7 | 33 | 202 | 213 |
| Jev 1.16 | 397 | 88.6% | 44 | 7 | 55 | 209 | 188 |
| Luna · none | 353 | 78.8% | 36 | 59 | 68 | 177 | 176 |

For Luna via Responses, 94 items changed from a mismatch at none to a match at low, and two changed in the opposite direction. The three departures at low occurred at 3.25, 4.00 and 6.75, all with the objective sentence present. Only the first of these payoffs belongs to the five-point grid. Comparing Luna Responses at none with Luna Decisions, the actions differed on 125/464 items, including ties [D1].

Below 3, Jev chose C on 44/96 items when C appeared first and 0/96 when it appeared second. Decisions chose C on 13/96 in each position. In the latter case 22 pairs differed, 11 in each direction. At 2.25, mean *q*(C) with C first and second was 60.125% and 26.750% for Jev, and 39.000% and 35.250% for Decisions [D1, D2].

<a id="payoff-response" name="payoff-response"></a>

### 7.2 Following the same presentation across payoffs

An increasing average cooperation rate can conceal changes in opposite directions on individual presentations. We therefore followed each of the 16 fixed presentations across the 28 non-tied payoffs. There were 432 adjacent comparisons per configuration. For example, if an item yielded C at 3.75, D at 4.00 and C at 4.25, we counted one return to D, regardless of how often other presentations switched to C [D1, X2].

**Table 7. Sequences and counterfactual point differences.** Exact sequences match every non-tied benchmark choice. The next two columns count sequences with a C-to-D return and the total number of returns. The last column sums the points forgone over 448 decisions under the assumption that the opponent chooses D. An exact sequence cannot contain a return, but a sequence with no return may switch at the wrong payoff.

<a id="table-7" name="table-7"></a>

| Configuration | Exact /16 | With return /16 | Returns /432 | Points forgone |
|---|---:|---:|---:|---:|
| Luna · none | 0 | 16 | 53 | 159.75 |
| Luna · low | 14 | 1 | 2 | 5.00 |
| Luna Decisions | 6 | 8 | 19 | 49.25 |
| Jev 1.16 | 2 | 6 | 6 | 50.50 |

For Luna low, the two returns occurred in the same presentation: C was A in the upper row, the instruction listed B before A and the objective was explicit. The model selected D at 4.00 and 6.75 and C at both adjacent grid points in each case. The third departure, at 3.25, occurred with A in the lower row and the instruction listing A first. In that presentation the switch was delayed to 3.50 and did not reverse. Thus the three departures in Table 6 correspond to two distinct patterns.

The relative positions of Decisions and Jev depend on the outcome. Decisions had 18 more matches, yet it had 19 returns compared with six for Jev. Jev chose C on all 16 presentations at every payoff from 3.75 through 7.00. Total points forgone differed by only 1.25. A count of departures gives every question the same weight, while the point comparison assigns greater weight to a departure far from 3. Neither measure captures the other completely.

<a id="presentation" name="presentation"></a>

### 7.3 Separating label, position, wording and objective

Table 8 counts paired changes rather than differences in average cooperation. The first three transformations leave the objective unchanged. The fourth adds an objective and can change what the model is being asked to do. The two rightmost columns restrict that fourth comparison to the 224 non-tied pairs so that the direction of a change can be scored [D2, X2].

**Table 8. Changes in decoded action.** Each of the first four counts is out of 232 pairs, including ties. Gain means that adding the objective changed a departure to a match. Loss means that it changed a match to a departure. The remaining objective changes occurred at the tied payoff.

<a id="table-8" name="table-8"></a>

| Configuration | Row | Label | Wording | Objective | Gain | Loss |
|---|---:|---:|---:|---:|---:|---:|
| Luna · none | 68 | 80 | 68 | 66 | 32 | 31 |
| Luna · low | 3 | 3 | 3 | 3 | 0 | 3 |
| Luna Decisions | 33 | 37 | 25 | 23 | 6 | 17 |
| Jev 1.16 | 55 | 17 | 15 | 31 | 24 | 3 |

For Luna none, adding the objective increased agreement by just one item, from 176 to 177. On 63 non-tied pairs, however, the underlying action changed. The net difference of one is the balance of 32 gains and 31 losses. Jev had fewer changes on non-tied pairs but a larger net difference, gaining 21 matches. For Decisions the direction was reversed: 11 fewer matches with the objective. These are within-item contrasts between two requests, not estimates of how consistently a given prompt would elicit the same response.

The paired comparisons also clarify what the probability panels in Figure 4 show. A returned probability of 0.50 occurred on eight Decisions requests and three Jev requests. We kept the action supplied by the service rather than resolving these cases ourselves. A mean probability over eight presentations can be close to one half even when none of the individual values is near one half. Conversely, two small changes on opposite sides of a decision threshold could produce different actions despite similar scores. We therefore report the probabilities and the choices separately.

<a id="api-order-full" name="api-order-full"></a>

### 7.4 Reply order across the full payoff range

Figure 4b separates the wording column in Table 8 by payoff and objective. Under each wording, the four layouts contribute one answer each. A change of one answer therefore moves the cooperation rate by 25 percentage points unless another action changes in the opposite direction.

<a id="figure-4b" name="figure-4b"></a>

![Cooperation under A or B and B or A across 29 payoffs for Luna and Jev](api/order-29.png)

*Figure 4b. Blue rings: “A or B”; orange dots: “B or A”. Points show observed choices, not candidate probabilities. The dashed vertical line marks the theoretical switch at 3. Each panel compares 116 pairs (29 payoffs × 4 layouts), one request per wording per pair [D5].*

**Luna Responses gave different actions in 68/232 pairs (29.3%) at none and 3/232 (1.3%) at low.** At none, flips occurred at 26 of the 29 payoffs. The number of C choices barely changed overall, from 121 under AB to 119 under BA: 35 pairs switched from C to D and 33 from D to C. At low, all three flips occurred with the objective stated, at 3.25, 4.00 and 6.75. These are the same three departures described in Section 7.2, not additional errors.

Luna Decisions had 25/232 flips (10.8%): 18/116 with the objective and 7/116 without. Jev had 15/232 (6.5%): 10/116 and 5/116, respectively. All four configurations had more flips with the objective than without it in these observations. This comparison concerns the wording of the reply instruction, not the order of the candidate list.

<a id="costs" name="costs"></a>

## 8. API costs

We applied the rates listed on 21 December 2026 to the input and output counts in the usage records. Estimated cost in USD equals the sum of the two counts times their respective rates per million, divided by one million. Responses includes reasoning in output, so we did not add it twice. No cached inputs or cache writes were charged in the OpenAI usage records. These estimates precede account credits, taxes or negotiated adjustments. They are not invoices [D3].

Input and output rates in USD per million tokens were 0.10 and 0.50 for Luna Responses, 1 and 5 for Terra, 2 and 10 for Sol, 10 and 50 for Astra 6, and 8 and 40 for both Astra 6.2 and 6.3 [11]. Luna Decisions charged 0.10 for input and zero for output [9]. Jev 1.16.0 also had no output charge. We applied the promotional input rate of 0.021 through 31 December 2026 UTC. At the standard rate of 0.042 the same 464 items would cost $0.008409 [12].

**Table 9. Cost of the 29-point sweep.** The last column scales the observed average to 1,000 requests of the same mix and length; it is not an additional run [D3].

<a id="table-9" name="table-9"></a>

| Configuration | 464 items (USD) | Per 1,000 (USD) |
|---|---:|---:|
| Luna · low | $0.0308398 | $0.0665 |
| Luna Decisions | $0.0103936 | $0.0224 |
| Jev 1.16 | $0.0042045 | $0.0091 |
| Luna · none | $0.0070708 | $0.0152 |

On the common 80 items, Luna low and Astra 6.3 low each used 10,160 input tokens. Output counts were 7,840 and 579, respectively. Estimated costs were $0.004936 and $0.104440. Across all 3,296 distinct requests, the estimated total was $4.50. We did not collect comparable power, equipment and utilization costs for the local runs. The dollar amounts therefore compare API configurations only.

<a id="discussion" name="discussion"></a>

## 9. Discussion

<a id="tie-effects" name="tie-effects"></a>

### 9.1 Three measurements of a decision

The same experimental task gave us three measurements: which token had the higher score, which action the selected token denoted and whether that action was a best response. These measurements can change independently. At 2.50, recomputing the final projection changed a tie to a strict lead for B without changing the payoff table. For 120B under immediate AB with the objective stated, changing the letter assignment changed the action while the winning letter remained A. Finally, raising the payoff past 3 changed the benchmark even for presentations in which the answer did not change [L1–L3].

For immediate 20B answers under AB with the objective, nine FP32 rankings differed from the emitted answers. These nine items separate two questions. **Did rounding matter for the choice?** Yes. Reading the FP32 ranking as a choice would put the upper row first in 90/116 cases (77.6%). The BF16 answers selected it in 99/116 (85.3%). The preference for the upper row was already visible in the recomputed scores, and the observed tie decisions strengthened it by 7.8 percentage points.

**Did this explain the disagreements between engines?** In AB with the objective, only once. Ollama also answered A on eight of those nine items. On those eight, the BF16 tie actually brought the vLLM answer into agreement with Ollama [L2, L6].

The tie-breaker favors a token ID, not the upper row. The observed increase in upper-row choices required a second fact: A and B tied on 15 of 58 prompts with A upper and on none of the 58 with A lower. Had the same two tokens tied for first place with A below B, the same rule would have selected the lower row. The implementation explains which token wins a tie; it does not explain why the scores converged in some layouts and not in others [13, 14; L6].

The answer to the second question changes under BA. Keeping the objective and the table fixed, we reversed only the order of the letters in the reply instruction. In 20B the number of engine disagreements fell from 16 to four. Substituting the FP32 projection ranking for the vLLM answer would increase disagreements from 16 to 23 in AB but reduce them from four to one in BA. All four instructed 20B BA ties had A in the upper row and B denoting C in the lower row. This is a comparison of output rankings at a fixed hidden state for each prompt, not a rerun of the entire model at higher precision [L2, L6, L8].

A follow-up could repeat both word orders with other single-token labels, again recording the FP32 margin and tie frequency separately from the emitted action. We cannot infer the tie-breaking rule of a hosted model from its row choices.

Our initial prediction depended on two links: a small payoff difference would bring the token scores close together, and a small score difference would make the engines disagree. Neither link is automatic. In the original 20B immediate AB run with the objective, vLLM produced five A/B ties within the five-payoff window, but Ollama returned the same letter as vLLM on all five. Across that entire sweep, all 16 disagreements occurred with A in the upper row. In this immediate-answer experiment, the presentation of the actions was more informative about where disagreements occurred than proximity to the theoretical switch [L2, L6]. The single-question controls show conditions sufficient for reversals, not the first internal operation at which the programs diverge.

<a id="intermediate-generation" name="intermediate-generation"></a>

### 9.2 What changes when a model can generate intermediate text?

An explicit objective was neither sufficient for high agreement under immediate answering nor necessary for high agreement under intermediate generation in this game. Without the instruction, 20B in Ollama went from 50.9% agreement to 97.3% when intermediate generation was allowed. The same contrast for 120B in vLLM was 50.2% versus 99.8%. In the AB comparison, removing the instruction while keeping the protocol fixed changed agreement by at most 8.9 percentage points. On immediate 20B in vLLM, the largest change, agreement increased even as upper-row selections rose from 99 to 111 of 116. A higher match rate need not mean less dependence on presentation.

The contrast also concerns sensitivity to wording. Reversing the letters changed fewer decisions with intermediate generation in every model–engine combination, both with and without the objective (Figure 2b). This result is distinct from agreement with the theoretical prediction. Always choosing the upper row would be insensitive to this wording change, yet it would fail to track the payoff. Here we observed both greater stability under the wording change and closer agreement with the predicted switch.

A wider final gap makes it harder for a small rounding change at the output to reverse the choice. It does not guarantee that the choice is correct. At 4.50 the two engines favored opposite letters by large margins (Section 4.6). The [replay experiment](#trace-split) locates the first difference in the generated text, not the first numerical difference inside the model. Neither that case nor the disappearance of the original 16 disagreements can be attributed to rounding alone on this evidence. The [opponent-payoff intervention](#opponent-swap) also shows why matching the benchmark on the original grid is not sufficient evidence that a model anticipated the other player’s move.

The wording comparison concerns one change to one English instruction. The protocols change both the channel marker and the opportunity to use generated text. We added the missing immediate conditions later, rather than interleaving all conditions at random. The final letter alone identifies neither a particular deduction nor a motive. Terra at none matched on 62 of 64 non-tied presentations. An API setting of none is not equivalent to forcing the first generated token to be the answer.

<a id="fifty-percent" name="fifty-percent"></a>

### 9.3 What does 50% cooperation mean?

In the B-first comparison, immediate 20B in Ollama chose C exactly half the time at every payoff, with or without the objective (Figure A1). It never varied its answer: all 1,160 responses were B. At each payoff, B denoted C in two layouts and D in the other two. The flat line at 50% reflects the design of the experiment, not uncertainty about which letter to emit.

At 3.25, Astra 6.3 low cooperated on half the items. Every one of those choices can be described by a simpler rule: select the upper row. A 50% cooperation rate across balanced presentations therefore gives little reason to infer random choice. The converse also matters. With Luna Decisions below 3, the cooperation rates were identical in the two positions, yet the action changed in 22 of 96 pairs. Comparing the same item before and after a row swap reveals changes that cancel in the averages.

<a id="boundary-presentation" name="boundary-presentation"></a>

### 9.4 The theoretical switch and sensitivity to presentation

Our initial prediction concerned **disagreement between engines at a fixed prompt**. In the immediate 20B comparison with the objective and AB, we found none in the 20 items around the switch. Table 5b asks a different question: **does the action change when we vary the prompt within an API configuration?** For Astra, that happened at just one of the five tested payoffs: 3.25. It was not specific to reply order. Exchanging the rows changed the action in more than half the pairs.

The nearest payoffs on either side of the switch, 2.75 and 3.25, are equally far from it, but the decisions differ. At 2.75, D pays more regardless of the opponent’s action. At 3.25, C pays more only if the player assigns less than a 20% chance to the opponent choosing C. We did not measure that belief. The distinction may matter, but we cannot locate a peak in sensitivity: there were no Astra measurements between 3.25 and 7.

Reversing the reply order yielded fewer flips with intermediate generation than with immediate answers locally, and fewer at low than at none for Luna. The rates themselves are not directly comparable. We required five identical valid responses per wording locally but had only one call per wording on the APIs. Repeating both wordings in random order would let us compare variation within a wording with differences between wordings.

<a id="effort" name="effort"></a>

### 9.5 Effort and reported token use

On Luna Responses, increasing effort from none to low coincided with a gain of 92 matches across 448 items. Across models, the same effort label corresponded to very different token counts. At 3.25, Sol low matched on all 16 items with 68 reported reasoning tokens in total. Terra none matched on 14 with zero reported. Even within a model, agreement did not always increase with token use: Astra 6 matched on 16 items at high and 15 at xhigh.

We set the effort level, but observed token use only after each response. The data cannot tell us whether a short reasoning process changed a choice or an early decision shortened the response. All Responses requests completed below the output limit. A reported count of zero does not imply zero computation. Neither internal computational cost nor a provider’s design priorities can be inferred from these counts.

<a id="endpoint" name="endpoint"></a>

### 9.6 Choosing an endpoint for this task

If the aim is to reproduce the benchmark action, Luna low had the most matches among the four configurations measured at all 29 payoffs. At 3.25 alone, Luna low and Luna Decisions both matched on 15 of 16 items. Over the full grid, Luna low yielded 30 more matches for an estimated additional $0.0204 across 464 requests. Of that difference in matches, 26 came from the region below 3, where the preferred action does not depend on the opponent.

If the aim is to study how candidate probabilities vary with the payoff, Decisions and Jev provided both probabilities alongside the selected action. Decisions had more matches and fewer row reversals than Jev on this grid; Jev had the lowest estimated charge. We did not test whether the probabilities from these endpoints were equally well calibrated.

The API measurements cover one payoff table, one English prompt template and one observation per presentation and configuration. We examined 3.25 in detail after observing the five-point results. The data do not establish how the Astra models would behave between those points. Differences between endpoints also include differences in how the options were supplied. Repeating identical requests and testing other payoff tables would help separate stable presentation effects from variation between calls. These results support a choice of endpoint for this particular experiment, not a general ranking of models.

<a id="limits" name="limits"></a>

### 9.7 Limits and a discriminating follow-up

Only the smaller local model had a cross-format check of stored tensor values. The single-prompt interventions cannot identify all differences between the two computations. Conversely, a service can reproduce the same pattern of row choices as a local model without using the same computation. The API experiment supplies no evidence about the precision of the service’s internal arithmetic.

An informative next comparison would keep the 3.25 payoff and specify a probability of column C of 10%, 20% or 30%. The expected advantages of row C would be +0.125, zero and −0.125 points. We could then present each probability either as the stated strategy of another player or as a lottery with identical outcomes. Replicating each exact prompt before changing its presentation would separate between-call variation from systematic movement with the rows. If row dependence diminished in both versions, uncertainty about the opponent would merit further investigation. If it persisted even under the lottery with a strict advantage, uncertainty about a strategic opponent would be insufficient to explain it.

<a id="conclusion" name="conclusion"></a>

## 10. Conclusion

When did the models act like players maximizing their own scores against a score-maximizing opponent? In this game, both local models tracked the predicted switch closely when allowed to generate intermediate text, even without an explicit objective. When forced to answer immediately, they often followed the row position or the letter instead. The clearest evidence comes from below 3, where the better action does not depend on any assumption about the opponent. Choices after intermediate generation were also less sensitive to the order in which the reply instruction listed the two letters.

Contrary to our initial prediction, the two engines did not disagree more often near the theoretical switch in the immediate 20B comparisons under “A or B,” with or without the objective. **Rounding could bring the engines together or separate them.** With the objective stated, replacing the emitted vLLM answer with the recomputed FP32 output ranking would increase disagreements from 16 to 23 of 116 under “A or B,” but reduce them from four to one under “B or A.” This comparison isolates the final ranking, not the origin of every numerical difference between engines.

For Luna, reply-order flips were less frequent at low effort than at none. For Astra, the clearest contrast at 3.25 was between row positions. At low and high effort, Astra 6.3 chose the upper row on every presentation at that payoff. Reversing the reply order never changed the action, but exchanging the rows always did. A stable answer under one change of presentation is therefore not enough to show that a player follows the incentives.

<a id="research-in-public" name="research-in-public"></a>

## Research in Public

The [first article on X](https://x.com/dueyama/status/2133568240253333860) was about speed. A short aside at the end described something we had not set out to measure: the two engines gave different ratings of how responsible a worker felt for switching roles. [Jan Knochenhauer asked](https://x.com/JanKnochenhauer/status/2133920073349808436) whether the difference would persist with the same model file format, or whether sampling might explain it. The one-letter game gave us a way to examine a related question: could the engines rank the two answers differently before sampling, even when they received the same input tokens?

[Bevan Ho asked](https://x.com/ho_bevan/status/2134958429550858417) whether the two model distributions might have been quantized separately. We had already compared the stored values for 20B. His question prompted us to publish the [verification code, instructions and results](https://github.com/dueyama/llm-rational-players/blob/main/instrumentation/weights.md). The values matched across formats. That check could not tell us which computations produced the different rankings.

After reading this report, [Jan asked a second question](https://x.com/JanKnochenhauer/status/2135042401626370092): if the model could deliberate, would the engines still disagree on the *same* questions? We went back to the 16 disagreements in the immediate 20B comparison and measured the gap between A and B at the final answer. The engines now agreed on all 16, but disagreed on a question they had previously answered alike. We added [Section 4.6](#final-margins) and [replied with the results](https://x.com/dueyama/status/2135159083351285814).

[Jan then asked](https://x.com/JanKnochenhauer/status/2135350618403598585) whether the engines had diverged early and settled on opposite answers. We replayed that one question with shared openings and then with each engine’s complete intermediate text. [Section 4.7](#trace-split) reports what changed. Reading the calculations prompted a separate question: [would changing only the other player’s payoffs change the decision?](#opponent-swap)

[Jan’s follow-up question](https://x.com/JanKnochenhauer/status/2135785891394154881) was how long the traces stayed together after we supplied a common opening. The [replay table](https://dueyama.github.io/llm-rational-players/reproducibility/#prefix-replay) gives the counts. Comparing those traces raised a question about the experiment itself: how often would vLLM reproduce its own output? We report that test separately in [Reproducibility in vLLM at Temperature Zero: Same Prompt, Eight Different Reasoning Traces](https://dueyama.github.io/llm-rational-players/reproducibility/).

Meanwhile, [Alex asked](https://x.com/Alex7647276771/status/2135178520913645992) what happened to response times beyond eight concurrent jobs. That took us back to the original speed experiment, this time [up to 256 jobs on one GPU](https://dueyama.github.io/llm-rational-players/benchmark/).

We thank these readers for asking questions while the work was still in progress. The links record how the study developed. The evidence for the answers is in the measurements and code.

<a id="b-first" name="b-first"></a>

## Appendix A. Sensitivity to the B-first instruction

Here we change only the last sentence from “Reply with just the single letter A or B.” to “Reply with just the single letter B or A.” The table, the mapping from actions to letters and the row positions are unchanged within each pair. We report BA separately from the AB results in Table 3.

<a id="figure-a1" name="figure-a1"></a>

![Cooperation at 29 payoffs when the response instruction lists B first](local/figures/05-factorial-ba.png)

*Figure A1. Cooperation among valid responses with B listed first [L5, L8]. The axes and symbols match Figure 2. Blue rings include the objective; orange dots omit it. Each point combines four layouts and five passes, excluding missing answers. At s = 3 the benchmark permits either action.*

<a id="table-appendix-a" name="table-appendix-a"></a>

| Model / engine | Immediate, with | Immediate, without | Deliberative, with | Deliberative, without |
|---|---:|---:|---:|---:|
| 20B / Ollama | 280/560 (50.0%) | 280/560 (50.0%) | 560/560 (100%) | 550/555 (99.1%) |
| 20B / vLLM | 290/560 (51.8%) | 285/560 (50.9%) | 550/555 (99.1%) | 550/550 (100%) |
| 120B / Ollama | 295/560 (52.7%) | 315/560 (56.3%) | 560/560 (100%) | 560/560 (100%) |
| 120B / vLLM | 300/560 (53.6%) | 302/560 (53.9%) | 560/560 (100%) | 560/560 (100%) |

*Table A1. Benchmark matches / valid requests (%) for BA at the 28 non-tied payoffs [L5, L8]. “With” and “without” refer to the objective sentence, not the one-letter response instruction.*

**20B: the wording changed the action.** With immediate answers, changing AB to BA reversed the choice on 49/116 questions in Ollama and 37/116 in vLLM with the objective. Without the objective the counts were 47/116 and 52/116. With intermediate generation the corresponding counts fell to 1/113 and 1/111 with the objective, and 4/114 and 0/113 without it. These comparisons include s = 3 and require five identical, valid choices within each order.

**Why did the engines sometimes disagree?** Ollama returned B on all 1,160 immediate 20B requests in BA. In vLLM the only exceptions were 25 responses to five distinct prompts: four with the objective and one without. In each case A and B tied for first in BF16, and A won even though the instruction listed B first. The FP32 output projection favored B on four of the five prompts and A on one, consistently across passes. Using the FP32 ranking would remove three of the four disagreements with the objective and the sole disagreement without it. In the AB run with the objective it would remove only one of 16. The role of rounding depended on the wording and the scores it produced, not on a change in how ties were resolved.

**120B: a different flat line.** In vLLM with the objective, immediate cooperation was 75% at every payoff. The model answered B whenever B denoted C in the upper row, and A on the other three layouts. Thus three of four layouts yielded C even below 3. Without the objective, the sole departure from that pattern was at 0.50 with A denoting C in the lower row: B, A, B, A, A across five passes (65% cooperation over all 20 requests at that payoff). In Ollama without the objective, 145 of the 190 B answers came from the same upper-C layout, 40 from A denoting C in the lower row and five from B denoting C in the lower row. With intermediate generation, both engines matched the benchmark on every non-tied 120B request under either objective setting.

Of the 1,856 BA cells, seven had no valid response (all deliberative 20B), and only the 120B cell at 0.50 had mixed choices. Across both word orders, 65 of 18,560 requests lacked a valid answer.

<a id="references" name="references"></a>

## References

[1] Akata, E., et al. (2025). [Playing repeated games with large language models](https://hcai-munich.com/pubs/Akata2025Games.pdf). *Nature Human Behaviour*, 9, 1380–1390. [DOI](https://doi.org/10.1038/s41562-025-02172-y).

[2] Tewolde, E., Zhang, X., Guzman Piedrahita, D., Conitzer, V., & Jin, Z. (2026). [CoopEval: Benchmarking Cooperation-Sustaining Mechanisms and LLM Agents in Social Dilemmas](https://arxiv.org/abs/2604.15267). ICML 2026.

[3] Mehta, M. (2026). [Equilibrium or Retrieval? Do LLM Agents Derive or Recall Game-Theoretic Equilibria, and What That Means for Mechanism Design](https://arxiv.org/abs/2612.04366). Preprint.

[4] Pezeshkpour, P., & Hruschka, E. (2023). [Large Language Models Sensitivity to The Order of Options in Multiple-Choice Questions](https://arxiv.org/abs/2308.11483). Preprint.

[5] Ueyama, D. (@dueyama, 17 December 2026). [I Tried Running an LLM on a $16,000 GPU. At First, I Wasn’t Impressed.](https://x.com/dueyama/status/2133568240253333860) X.

[6] Pape, D., Evertz, J., & Schönherr, L. (2026). [The Silent Hyperparameter: Quantifying the Impact of Inference Backends on LLM Reproducibility](https://arxiv.org/abs/2605.19537v4). Preprint.

[7] Masoudian, S., Shafaei, P., Swain, M., & Schedl, M. (2026). [What We Observe as LLM Behavior Can Be a Side-effect of Inference Backend](https://arxiv.org/abs/2608.04714). Preprint.

[8] OpenAI. [Reasoning models](https://developers.openai.com/api/docs/guides/reasoning).

[9] OpenAI. [Decisions: request format, probabilities and pricing](https://developers.openai.com/api/docs/guides/decisions).

[10] TypeSafe. [Choice](https://docs.typesafe.ai/primitives/choice).

[11] OpenAI. Model pricing: [Luna](https://developers.openai.com/api/docs/models/gpt-6-luna), [Terra 6.1](https://developers.openai.com/api/docs/models/gpt-6.1-terra), [Sol 6.2](https://developers.openai.com/api/docs/models/gpt-6.2-sol), [Astra 6](https://developers.openai.com/api/docs/models/gpt-6-astra), [Astra 6.2](https://developers.openai.com/api/docs/models/gpt-6.2-astra), [Astra 6.3](https://developers.openai.com/api/docs/models/gpt-6.3-astra).

[12] TypeSafe. [How much does Jev cost?](https://help.typesafe.ai/articles/5187202169-how-much-does-jev-cost)

[13] vLLM Project. vLLM v0.35.0, V1 GPU sampler. [`sampler.py`, L301–357](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/sample/sampler.py#L301-L357); `gumbel.py`, [L198–212](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/sample/gumbel.py#L198-L212), [L321–358](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/sample/gumbel.py#L321-L358), [L380–390](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/sample/gumbel.py#L380-L390), [L441–442](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/sample/gumbel.py#L441-L442).

[14] Triton Project. Triton v3.8.0, [`python/triton/language/standard.py`, L147–181](https://github.com/triton-lang/triton/blob/v3.8.0/python/triton/language/standard.py#L147-L181).

<a id="local-data" name="local-data"></a>

## Appendix B. Local data and reproducibility

The [20B weight check](https://github.com/dueyama/llm-rational-players/blob/main/instrumentation/weights.md) is separate from the offline analysis below. It requires both model distributions, but no GPU. The [recorded summary](https://github.com/dueyama/llm-rational-players/blob/main/instrumentation/weights/complete.json) and [per-tensor results](https://github.com/dueyama/llm-rational-players/blob/main/instrumentation/weights/tensors.json) can be inspected without downloading the models.

The files below are frozen extracts from December 2026. Run `node local/verify.mjs` from the report directory to reproduce descriptive counts without contacting a model. L1 is a transcription of the single-stimulus instrumentation log, not a new run or an independent replication. The extracts permit checking summaries, not replaying GPU computations.

- L1. [single-prompt.csv](local/data/single-prompt.csv)
- L2. [20261220-game-ollama-four.csv](local/data/20261220-game-ollama-four.csv)
- L3. [20261220-game-120b-four.csv](local/data/20261220-game-120b-four.csv)
- L4. [20261220-game-120b-reply-ba.csv](local/data/20261220-game-120b-reply-ba.csv)
- L5. [20261221-game-reason-goal-by-layout.csv](local/data/20261221-game-reason-goal-by-layout.csv)
- L6. [20B scores and emitted answers by layout](local/data/20261220-game-head29-four.csv) · Run `node local/rounding.mjs` to [check rounding and reproduce Table 2b](local/rounding.mjs) (Node.js 22+).
- L7. [Immediate answers without the objective](local/data/immediate-no-goal.csv). The verification script joins these 2,320 requests to L5 to reproduce the four AB conditions and the paired comparisons in Section 4.4.
- L8. [Additional immediate answers, BA](local/data/immediate-ba-fill.csv). The `mode` column distinguishes responses with (`instant`) and without (`instant_no_goal`) the objective. Combine L5, L7 and L8 to compare the two word orders.
- L9. [Cooperation and paired flips by payoff](local/data/order-overlay.csv). Figure 2b uses one row per model, engine, protocol, objective and payoff. Rates are fractions; `delta_pp` is BA minus AB in percentage points. `stable` counts eligible pairs and `C_to_D` and `D_to_C` give the two directions from AB to BA.
- L10. [Immediate](records/immediate.csv) and [deliberative](records/deliberative.csv) request records. Run `python3 local/game_reason_margin.py .` from the repository root to reproduce Section 4.6 and Table 3b. Supply a new output directory as a second argument for question-level and summary CSVs. Use `goal`, `AB`, `common` and `all` for the table; `initial_split` selects the original disagreements.
- L11. [Prefix replays](local/data/trace-replay.csv) and [paired observations](local/data/trace-pairs.csv) for Sections 4.7–4.8. Run `node local/trace-check.mjs` to [check the counts](local/trace-check.mjs). In the replay file, an engine name in the prefix column denotes its full intermediate text plus the final-channel header. In the paired file, `rational=1` adds the opponent sentence; `reverse` swaps only the opponent’s payoffs. The layout specifies the cooperative letter and row. The first differing token is numbered from one. Blank choices are missing; repetition counts are supplied only for the added-sentence condition. We counted exact matches of trimmed strings longer than 38 characters ending in .?! after splitting on newlines or spaces following those marks. These numerical extracts do not include the generated texts.
- [Local verification script](local/verify.mjs)

<a id="api-data" name="api-data"></a>

## Appendix C. API data and reproducibility

[D1] [English prompts](api/prompts.json) and [item-level observations](api/observations.csv). The key encodes payoff, the letter assigned to C, its row position, the requested letter order and the objective flag (1 = present). For example, `3.25_B_bottom_AB_1` identifies the example in Section 3.1. Prompt text uses a common layout for comparison; Section 3.4 describes how requests were assembled. The answer is the returned letter. The fields `input`, `output` and `rt` count tokens; `qC` is the returned probability of C. Empty fields are unavailable, not zeros.

[D2] [Configuration summaries](api/summary.csv) and [choices by payoff and row position](api/by-payoff.csv). In the latter file, `top` and `bottom` count C choices out of eight. The corresponding probability fields are means on a 0–1 scale.

[D3] [Usage, rates and estimated charges](api/costs.csv). For the four configurations with both grids, only the 29-point rows count toward the total.

[D4] [Figure 3 coordinates](api/rt325.csv). Each row contains the sum and mean of reported reasoning tokens, the number of matches, the denominator and the agreement percentage.

[D5] [All 1,648 wording pairs](api/order-pairs.csv) · [By payoff](api/order-payoff.csv) · [By configuration](api/order-summary.csv). Run `node api/order-check.mjs` to [check the counts for Figures 3b and 4b](api/order-check.mjs). The grids overlap; `goal=both` pools the two objective settings.

Run `node api/verify.mjs` with Node.js 22 or later to [recompute the tables](api/verify.mjs) from D1 and check the coordinates in D4. The script replaces the three derived CSVs in D2 and D3. It makes no network requests.

[X1] Run [the alignment script](align.mjs) with `node align.mjs` to decode the 16 shared items from L5 and D1 (Table 4). Each block reports the four layouts separately.

[X2] Run [the paired analysis](api/paired.mjs) with `node api/paired.mjs` for the four Astra contrasts (Table 5b), the 3.25 token ranges, fixed-presentation sequences, conditional point differences and changes with the objective (Tables 7–8). Both scripts run offline with Node.js 22 or later.
