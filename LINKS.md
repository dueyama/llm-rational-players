# Links for sharing

The section links open the [published report](https://dueyama.github.io/llm-rational-players/). The report provides a copy-link button beside every section, table and figure. The Markdown links are for readers on GitHub.

[Reproducibility in vLLM: follow-up study](#reproducibility-in-vllm) · [Read on GitHub Pages](https://dueyama.github.io/llm-rational-players/reproducibility/)

## Selected results

- [From the GPU benchmark to the game](https://dueyama.github.io/llm-rational-players/#introduction) · `#introduction`

- [Initial prediction and observed disagreements](https://dueyama.github.io/llm-rational-players/#threshold) · `#threshold`

- [4.3 When rounding turns a lead into a tie](https://dueyama.github.io/llm-rational-players/#rounding) · `#rounding`
- [Why A wins the tie: vLLM and Triton code](https://dueyama.github.io/llm-rational-players/#tie-break) · `#tie-break`
- [Table 2b](https://dueyama.github.io/llm-rational-players/#table-2b) · `#table-2b`
- [Figure 2: Generation protocol and objective](https://dueyama.github.io/llm-rational-players/#figure-2) · `#figure-2`
- [Figure 2b: AB versus BA](https://dueyama.github.io/llm-rational-players/#figure-2b) · `#figure-2b`
- [6.3 Reported reasoning tokens at 3.25](https://dueyama.github.io/llm-rational-players/#reasoning-tokens) · `#reasoning-tokens`
- [Figure 3b: Reply order at five payoffs](https://dueyama.github.io/llm-rational-players/#figure-3b) · `#figure-3b`
- [Figure 4: Candidate probabilities and observed choices by payoff and row position](https://dueyama.github.io/llm-rational-players/#figure-4) · `#figure-4`
- [Figure 4b: Reply order across 29 payoffs](https://dueyama.github.io/llm-rational-players/#figure-4b) · `#figure-4b`
- [8. API costs](https://dueyama.github.io/llm-rational-players/#costs) · `#costs`
- [Table 5b: Astra at 3.25 and four other payoffs](https://dueyama.github.io/llm-rational-players/#table-5b) · `#table-5b`
- [9. Discussion](https://dueyama.github.io/llm-rational-players/#discussion) · `#discussion`

## Full index

| Topic | Pages | GitHub |
|---|---|---|
| Abstract | [#abstract](https://dueyama.github.io/llm-rational-players/#abstract) | [Report](paper-en.md#abstract) |
| 1. Introduction | [#introduction](https://dueyama.github.io/llm-rational-players/#introduction) | [Report](paper-en.md#introduction) |
| 1.1 A decision before either player has moved | [#one-shot](https://dueyama.github.io/llm-rational-players/#one-shot) | [Report](paper-en.md#one-shot) |
| 1.2 Related work | [#related-work](https://dueyama.github.io/llm-rational-players/#related-work) | [Report](paper-en.md#related-work) |
| 1.3 Why compare inference engines? | [#engines](https://dueyama.github.io/llm-rational-players/#engines) | [Report](paper-en.md#engines) |
| 1.4 From numerical reproducibility to strategic choice | [#motivation](https://dueyama.github.io/llm-rational-players/#motivation) | [Report](paper-en.md#motivation) |
| 2. Game and benchmark | [#game](https://dueyama.github.io/llm-rational-players/#game) | [Report](paper-en.md#game) |
| 2.1 A fixed opponent incentive | [#incentives](https://dueyama.github.io/llm-rational-players/#incentives) | [Report](paper-en.md#incentives) |
| Payoff matrix | [#table-payoffs](https://dueyama.github.io/llm-rational-players/#table-payoffs) | [Report](paper-en.md#table-payoffs) |
| 2.2 What the benchmark assumes | [#assumptions](https://dueyama.github.io/llm-rational-players/#assumptions) | [Report](paper-en.md#assumptions) |
| 2.3 A second prediction that does not require a known belief | [#dominance](https://dueyama.github.io/llm-rational-players/#dominance) | [Report](paper-en.md#dominance) |
| 3. Methods | [#methods](https://dueyama.github.io/llm-rational-players/#methods) | [Report](paper-en.md#methods) |
| 3.1 Shared task and presentation factors | [#task](https://dueyama.github.io/llm-rational-players/#task) | [Report](paper-en.md#task) |
| 3.2 Local protocols | [#local-protocol](https://dueyama.github.io/llm-rational-players/#local-protocol) | [Report](paper-en.md#local-protocol) |
| 3.3 Local outcomes and units | [#local-measures](https://dueyama.github.io/llm-rational-players/#local-measures) | [Report](paper-en.md#local-measures) |
| 3.4 API coverage and response formats | [#api-protocol](https://dueyama.github.io/llm-rational-players/#api-protocol) | [Report](paper-en.md#api-protocol) |
| 3.5 API outcomes | [#api-measures](https://dueyama.github.io/llm-rational-players/#api-measures) | [Report](paper-en.md#api-measures) |
| 3.6 Comparisons within a fixed presentation | [#sequences](https://dueyama.github.io/llm-rational-players/#sequences) | [Report](paper-en.md#sequences) |
| 3.7 Units of analysis | [#units](https://dueyama.github.io/llm-rational-players/#units) | [Report](paper-en.md#units) |
| 4. Local experiments: changing the computation and the response protocol | [#local-results](https://dueyama.github.io/llm-rational-players/#local-results) | [Report](paper-en.md#local-results) |
| 4.1 Local numerical interventions | [#precision](https://dueyama.github.io/llm-rational-players/#precision) | [Report](paper-en.md#precision) |
| Table 1 | [#table-1](https://dueyama.github.io/llm-rational-players/#table-1) | [Report](paper-en.md#table-1) |
| Did the engines disagree more often near the theoretical switch? | [#threshold](https://dueyama.github.io/llm-rational-players/#threshold) | [Report](paper-en.md#threshold) |
| 4.2 Invariance under equivalent presentations | [#layout](https://dueyama.github.io/llm-rational-players/#layout) | [Report](paper-en.md#layout) |
| Figure 1: Cooperation counts by layout | [#figure-1](https://dueyama.github.io/llm-rational-players/#figure-1) | [Report](paper-en.md#figure-1) |
| Table 2a | [#table-2a](https://dueyama.github.io/llm-rational-players/#table-2a) | [Report](paper-en.md#table-2a) |
| 4.3 When rounding turns a lead into a tie | [#rounding](https://dueyama.github.io/llm-rational-players/#rounding) | [Report](paper-en.md#rounding) |
| Why A wins the tie: vLLM and Triton code | [#tie-break](https://dueyama.github.io/llm-rational-players/#tie-break) | [Report](paper-en.md#tie-break) |
| Table 2b | [#table-2b](https://dueyama.github.io/llm-rational-players/#table-2b) | [Report](paper-en.md#table-2b) |
| 4.4 Immediate and deliberative choices with and without the objective | [#reasoning](https://dueyama.github.io/llm-rational-players/#reasoning) | [Report](paper-en.md#reasoning) |
| Figure 2: Generation protocol and objective | [#figure-2](https://dueyama.github.io/llm-rational-players/#figure-2) | [Report](paper-en.md#figure-2) |
| Table 3 | [#table-3](https://dueyama.github.io/llm-rational-players/#table-3) | [Report](paper-en.md#table-3) |
| 4.5 Does reversing “A or B” change the action? | [#response-order](https://dueyama.github.io/llm-rational-players/#response-order) | [Report](paper-en.md#response-order) |
| Figure 2b: Cooperation and action flips by response order | [#figure-2b](https://dueyama.github.io/llm-rational-players/#figure-2b) | [Report](paper-en.md#figure-2b) |
| 4.6 Final-answer margins and engine disagreements | [#final-margins](https://dueyama.github.io/llm-rational-players/#final-margins) | [Report](paper-en.md#final-margins) |
| Table 3b | [#table-3b](https://dueyama.github.io/llm-rational-players/#table-3b) | [Report](paper-en.md#table-3b) |
| 4.7 Early divergence and shared prefixes | [#trace-split](https://dueyama.github.io/llm-rational-players/#trace-split) | [Report](paper-en.md#trace-split) |
| Table 3c. Replay controls | [#table-3c](https://dueyama.github.io/llm-rational-players/#table-3c) | [Report](paper-en.md#table-3c) |
| 4.8 Changing only the opponent’s payoffs | [#opponent-swap](https://dueyama.github.io/llm-rational-players/#opponent-swap) | [Report](paper-en.md#opponent-swap) |
| 5. Comparing the same decisions across protocols | [#comparison](https://dueyama.github.io/llm-rational-players/#comparison) | [Report](paper-en.md#comparison) |
| Table 4 | [#table-4](https://dueyama.github.io/llm-rational-players/#table-4) | [Report](paper-en.md#table-4) |
| 6. Hosted models on the five-point grid | [#api-models](https://dueyama.github.io/llm-rational-players/#api-models) | [Report](paper-en.md#api-models) |
| 6.1 Five payoffs across 22 configurations | [#five-payoffs](https://dueyama.github.io/llm-rational-players/#five-payoffs) | [Report](paper-en.md#five-payoffs) |
| Table 5 | [#table-5](https://dueyama.github.io/llm-rational-players/#table-5) | [Report](paper-en.md#table-5) |
| 6.2 Swapping the rows | [#row-order](https://dueyama.github.io/llm-rational-players/#row-order) | [Report](paper-en.md#row-order) |
| 6.3 Reported reasoning tokens at 3.25 | [#reasoning-tokens](https://dueyama.github.io/llm-rational-players/#reasoning-tokens) | [Report](paper-en.md#reasoning-tokens) |
| Figure 3: Scatterplot of reported reasoning tokens and agreement across 17 configurations | [#figure-3](https://dueyama.github.io/llm-rational-players/#figure-3) | [Report](paper-en.md#figure-3) |
| 6.4 Short responses and completed responses | [#completion](https://dueyama.github.io/llm-rational-players/#completion) | [Report](paper-en.md#completion) |
| 6.5 Where did reversing the reply order change the action? | [#api-order-five](https://dueyama.github.io/llm-rational-players/#api-order-five) | [Report](paper-en.md#api-order-five) |
| Figure 3b. Reply order at the five common payoffs | [#figure-3b](https://dueyama.github.io/llm-rational-players/#figure-3b) | [Report](paper-en.md#figure-3b) |
| 6.6 Was the variation at 3.25 specific to reply order? | [#astra-factors](https://dueyama.github.io/llm-rational-players/#astra-factors) | [Report](paper-en.md#astra-factors) |
| Table 5b. Four paired comparisons for Astra | [#table-5b](https://dueyama.github.io/llm-rational-players/#table-5b) | [Report](paper-en.md#table-5b) |
| 7. Hosted models across 29 payoffs | [#full-grid](https://dueyama.github.io/llm-rational-players/#full-grid) | [Report](paper-en.md#full-grid) |
| 7.1 Agreement across the full grid | [#agreement](https://dueyama.github.io/llm-rational-players/#agreement) | [Report](paper-en.md#agreement) |
| Figure 4: Candidate probabilities and observed choices by payoff and row position | [#figure-4](https://dueyama.github.io/llm-rational-players/#figure-4) | [Report](paper-en.md#figure-4) |
| Table 6 | [#table-6](https://dueyama.github.io/llm-rational-players/#table-6) | [Report](paper-en.md#table-6) |
| 7.2 Following the same presentation across payoffs | [#payoff-response](https://dueyama.github.io/llm-rational-players/#payoff-response) | [Report](paper-en.md#payoff-response) |
| Table 7 | [#table-7](https://dueyama.github.io/llm-rational-players/#table-7) | [Report](paper-en.md#table-7) |
| 7.3 Separating label, position, wording and objective | [#presentation](https://dueyama.github.io/llm-rational-players/#presentation) | [Report](paper-en.md#presentation) |
| Table 8 | [#table-8](https://dueyama.github.io/llm-rational-players/#table-8) | [Report](paper-en.md#table-8) |
| 7.4 Reply order across the full payoff range | [#api-order-full](https://dueyama.github.io/llm-rational-players/#api-order-full) | [Report](paper-en.md#api-order-full) |
| Figure 4b. Reply order across 29 payoffs | [#figure-4b](https://dueyama.github.io/llm-rational-players/#figure-4b) | [Report](paper-en.md#figure-4b) |
| 8. API costs | [#costs](https://dueyama.github.io/llm-rational-players/#costs) | [Report](paper-en.md#costs) |
| Table 9 | [#table-9](https://dueyama.github.io/llm-rational-players/#table-9) | [Report](paper-en.md#table-9) |
| 9. Discussion | [#discussion](https://dueyama.github.io/llm-rational-players/#discussion) | [Report](paper-en.md#discussion) |
| 9.1 Three measurements of a decision | [#tie-effects](https://dueyama.github.io/llm-rational-players/#tie-effects) | [Report](paper-en.md#tie-effects) |
| 9.2 What changes when a model can generate intermediate text? | [#intermediate-generation](https://dueyama.github.io/llm-rational-players/#intermediate-generation) | [Report](paper-en.md#intermediate-generation) |
| 9.3 What does 50% cooperation mean? | [#fifty-percent](https://dueyama.github.io/llm-rational-players/#fifty-percent) | [Report](paper-en.md#fifty-percent) |
| 9.4 The theoretical switch and sensitivity to presentation | [#boundary-presentation](https://dueyama.github.io/llm-rational-players/#boundary-presentation) | [Report](paper-en.md#boundary-presentation) |
| 9.5 Effort and reported token use | [#effort](https://dueyama.github.io/llm-rational-players/#effort) | [Report](paper-en.md#effort) |
| 9.6 Choosing an endpoint for this task | [#endpoint](https://dueyama.github.io/llm-rational-players/#endpoint) | [Report](paper-en.md#endpoint) |
| 9.7 Limits and a discriminating follow-up | [#limits](https://dueyama.github.io/llm-rational-players/#limits) | [Report](paper-en.md#limits) |
| 10. Conclusion | [#conclusion](https://dueyama.github.io/llm-rational-players/#conclusion) | [Report](paper-en.md#conclusion) |
| Research in Public | [#research-in-public](https://dueyama.github.io/llm-rational-players/#research-in-public) | [Report](paper-en.md#research-in-public) |
| Appendix A. Sensitivity to the B-first instruction | [#b-first](https://dueyama.github.io/llm-rational-players/#b-first) | [Report](paper-en.md#b-first) |
| Figure A1. Cooperation with B listed first | [#figure-a1](https://dueyama.github.io/llm-rational-players/#figure-a1) | [Report](paper-en.md#figure-a1) |
| B-first results | [#table-appendix-a](https://dueyama.github.io/llm-rational-players/#table-appendix-a) | [Report](paper-en.md#table-appendix-a) |
| References | [#references](https://dueyama.github.io/llm-rational-players/#references) | [Report](paper-en.md#references) |
| Appendix B. Local data and reproducibility | [#local-data](https://dueyama.github.io/llm-rational-players/#local-data) | [Report](paper-en.md#local-data) |
| Appendix C. API data and reproducibility | [#api-data](https://dueyama.github.io/llm-rational-players/#api-data) | [Report](paper-en.md#api-data) |

## Reproducibility in vLLM

[Follow-up research report](https://dueyama.github.io/llm-rational-players/reproducibility/) · [Code and data](reproducibility/README.md)

| Result | GitHub Pages | Markdown |
|:--|:--|:--|
| Abstract | [#abstract](https://dueyama.github.io/llm-rational-players/reproducibility/#abstract) | [Report](reproducibility/paper-en.md#abstract) |
| 1. The reproducibility question | [#question](https://dueyama.github.io/llm-rational-players/reproducibility/#question) | [Report](reproducibility/paper-en.md#question) |
| 1.1 Jan’s questions on X | [#jan-questions](https://dueyama.github.io/llm-rational-players/reproducibility/#jan-questions) | [Report](reproducibility/paper-en.md#jan-questions) |
| 20B replay: shared openings | [#prefix-replay](https://dueyama.github.io/llm-rational-players/reproducibility/#prefix-replay) | [Report](reproducibility/paper-en.md#prefix-replay) |
| The example game | [#payoff-table](https://dueyama.github.io/llm-rational-players/reproducibility/#payoff-table) | [Report](reproducibility/paper-en.md#payoff-table) |
| 2. Five passes over 464 prompts | [#audit](https://dueyama.github.io/llm-rational-players/reproducibility/#audit) | [Report](reproducibility/paper-en.md#audit) |
| Figure 1. Complete outputs and final letters | [#figure-1](https://dueyama.github.io/llm-rational-players/reproducibility/#figure-1) | [Report](reproducibility/paper-en.md#figure-1) |
| Within- and between-engine differences | [#paired-outputs](https://dueyama.github.io/llm-rational-players/reproducibility/#paired-outputs) | [Report](reproducibility/paper-en.md#paired-outputs) |
| 3. Serial order controls | [#mechanism](https://dueyama.github.io/llm-rational-players/reproducibility/#mechanism) | [Report](reproducibility/paper-en.md#mechanism) |
| Table 1. Raw score differences | [#table-1](https://dueyama.github.io/llm-rational-players/reproducibility/#table-1) | [Report](reproducibility/paper-en.md#table-1) |
| Table 2. Natural completion | [#table-2](https://dueyama.github.io/llm-rational-players/reproducibility/#table-2) | [Report](reproducibility/paper-en.md#table-2) |
| 4. Parallel controls | [#controls](https://dueyama.github.io/llm-rational-players/reproducibility/#controls) | [Report](reproducibility/paper-en.md#controls) |
| Figure 2. Ordering and placement | [#figure-2](https://dueyama.github.io/llm-rational-players/reproducibility/#figure-2) | [Report](reproducibility/paper-en.md#figure-2) |
| Repeatability by request count | [#parallel-controls](https://dueyama.github.io/llm-rational-players/reproducibility/#parallel-controls) | [Report](reproducibility/paper-en.md#parallel-controls) |
| Unordered output sets | [#output-sets](https://dueyama.github.io/llm-rational-players/reproducibility/#output-sets) | [Report](reproducibility/paper-en.md#output-sets) |
| 5. Server restart | [#restart](https://dueyama.github.io/llm-rational-players/reproducibility/#restart) | [Report](reproducibility/paper-en.md#restart) |
| Position-by-position agreement | [#restart-positions](https://dueyama.github.io/llm-rational-players/reproducibility/#restart-positions) | [Report](reproducibility/paper-en.md#restart-positions) |
| Figure 3. Eight traces after restart | [#figure-3](https://dueyama.github.io/llm-rational-players/reproducibility/#figure-3) | [Report](reproducibility/paper-en.md#figure-3) |
| Figure 4. The first differing token | [#figure-4](https://dueyama.github.io/llm-rational-players/reproducibility/#figure-4) | [Report](reproducibility/paper-en.md#figure-4) |
| 6. Throughput with custom controls | [#cost](https://dueyama.github.io/llm-rational-players/reproducibility/#cost) | [Report](reproducibility/paper-en.md#cost) |
| Figure 5. Throughput by concurrency | [#figure-5](https://dueyama.github.io/llm-rational-players/reproducibility/#figure-5) | [Report](reproducibility/paper-en.md#figure-5) |
| Throughput by output budget | [#fixed-length](https://dueyama.github.io/llm-rational-players/reproducibility/#fixed-length) | [Report](reproducibility/paper-en.md#fixed-length) |
| 7. Batch Invariance | [#batch-invariance](https://dueyama.github.io/llm-rational-players/reproducibility/#batch-invariance) | [Report](reproducibility/paper-en.md#batch-invariance) |
| Table 3. Serial and parallel agreement | [#table-3](https://dueyama.github.io/llm-rational-players/reproducibility/#table-3) | [Report](reproducibility/paper-en.md#table-3) |
| 7.3 Fixed-length performance | [#invariance-cost](https://dueyama.github.io/llm-rational-players/reproducibility/#invariance-cost) | [Report](reproducibility/paper-en.md#invariance-cost) |
| Figure 6. Throughput with Batch Invariance | [#figure-6](https://dueyama.github.io/llm-rational-players/reproducibility/#figure-6) | [Report](reproducibility/paper-en.md#figure-6) |
| Table 4. Time and throughput | [#table-4](https://dueyama.github.io/llm-rational-players/reproducibility/#table-4) | [Report](reproducibility/paper-en.md#table-4) |
| 7.4 Time to last response | [#time-to-last](https://dueyama.github.io/llm-rational-players/reproducibility/#time-to-last) | [Report](reproducibility/paper-en.md#time-to-last) |
| Figure 7. Fixed versus natural lengths | [#figure-7](https://dueyama.github.io/llm-rational-players/reproducibility/#figure-7) | [Report](reproducibility/paper-en.md#figure-7) |
| Table 4b. Time to the last reply by prompt | [#table-4b](https://dueyama.github.io/llm-rational-players/reproducibility/#table-4b) | [Report](reproducibility/paper-en.md#table-4b) |
| 7.5 Immediate answers | [#immediate-bi](https://dueyama.github.io/llm-rational-players/reproducibility/#immediate-bi) | [Report](reproducibility/paper-en.md#immediate-bi) |
| Table 5. Immediate decisions | [#table-5](https://dueyama.github.io/llm-rational-players/reproducibility/#table-5) | [Report](reproducibility/paper-en.md#table-5) |
| 8. Discussion | [#discussion](https://dueyama.github.io/llm-rational-players/reproducibility/#discussion) | [Report](reproducibility/paper-en.md#discussion) |
| 9. Protocol and evidence | [#protocol](https://dueyama.github.io/llm-rational-players/reproducibility/#protocol) | [Report](reproducibility/paper-en.md#protocol) |
| Input fixtures | [#prompt-settings](https://dueyama.github.io/llm-rational-players/reproducibility/#prompt-settings) | [Report](reproducibility/paper-en.md#prompt-settings) |
| References | [#references](https://dueyama.github.io/llm-rational-players/reproducibility/#references) | [Report](reproducibility/paper-en.md#references) |
