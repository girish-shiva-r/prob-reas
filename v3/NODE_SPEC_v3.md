# Bayesian Epistemic Routing v3: node specification

Generated from `ber_v3.py` by `make_spec.py`. All numbers are expert priors, to be learned.

## Causes (5, hidden, Low/High)

| Cause | Parents | Prior / noisy-OR | Fixed by | Training label |
|---|---|---|---|---|
| **Ambiguity**: the question has several valid readings ('What genre is Pulse?', 'current minister') | - | P(High) = 0.15 | Clarify (which one? which time / version / place?) | AmbigQA: multipleQAs = 1, singleAnswer = 0 |
| **ContextDependence**: the question cannot stand alone ('Where did she go?') | - | P(High) = 0.12 | Rewrite from history, else Clarify | QReCC turn whose gold rewrite differs from the raw question |
| **ParametricGap**: the LLM does not know the answer without context | - | P(High) = 0.4 | (decides whether bad evidence matters: Serve vs Search vs Abstain) | closed-book run of the LLM is wrong |
| **ReasoningLoad**: needs 2+ facts: bridge / comparison / composition | - | P(High) = 0.15 | Decompose | MuSiQue / 2WikiMultihopQA = 1, PopQA / QReCC = 0 |
| **EvidenceGap**: the retrieved passages do not contain the answer (incl. passages about a same-name entity) | Ambiguity, ContextDependence, ReasoningLoad | leak 0.25, Ambiguity 0.35, ContextDependence 0.45, ReasoningLoad 0.35 | Search | no gold answer string / alias in the top-k passages |

## Symptoms (19, observed)

| Tier | Symptom | States | Parents | How it is measured |
|---|---|---|---|---|
| 0 | **NameCollision** | Unique / Few / Many | Ambiguity | Wikipedia/KB pages sharing the question entity's base name (strip '(film)' etc.): 1 / 2-3 / 4+ |
| 0 | **Disambiguator** | Present / Absent | Ambiguity | query carries a type word or year next to the entity ('the film', '(1999)', 'the band') |
| 0 | **TemporalAnchoring** | Stable / VolatileAnchored / VolatileUnanchored | Ambiguity | relation changes over time (CEO, population, champion, record)? if so, is a time given? |
| 0 | **ResidualReferences** | None / One / Several | ContextDependence | pronouns / ellipsis still unresolved inside the question itself |
| 0 | **FollowUpForm** | No / Yes | ContextDependence | elliptical / 'and what about...' / <= 4 words while a conversation is running |
| 0 | **MultiHopForm** | Single / Bridge / Comparison | ReasoningLoad | comparison pattern ('which ... first', 'both'), bridge relative clause, possessive chain |
| 1 | **RerankerLogit** | VeryHigh / High / Mid / Low | EvidenceGap | top-1 RAW cross-encoder logit: > 6 / 2..6 / -2..2 / < -2 (ms-marco-MiniLM scale; re-learn) |
| 1 | **RerankMargin** | Clear / Narrow / Tied | Ambiguity, EvidenceGap | top-1 logit minus best logit from a DIFFERENT page: > 3 / 1..3 / < 1 |
| 1 | **TitleDiversity** | One / Two / ThreePlus | Ambiguity, EvidenceGap | distinct pages among passages within 2 logits of the top passage |
| 1 | **EntityCoverage** | Full / Partial / None | EvidenceGap | share of question entities found (fuzzy) in the top-3 passages: all / some / none |
| 1 | **SubjectTypeMatch** | Match / Unknown / Mismatch | EvidenceGap | type implied by the relation (screenwriter -> film) vs the top page's type (title/first sentence/Wikidata) |
| 1 | **AnswerTypePresence** | Present / Absent | EvidenceGap | expected answer type (who->PERSON, when->DATE, where->GPE/LOC, how many->CARDINAL) in top-3 NER |
| 1 | **Answerability** | High / Mid / Low | EvidenceGap, ReasoningLoad | max has-answer probability of an extractive SQuAD2 model over the top-3: > .7 / .3-.7 / < .3 |
| 1 | **CandidateAgreement** | Agree / Single / Disagree | Ambiguity, EvidenceGap | extractive answers from the top-3 passages: same / only one passage answers / different |
| 1 | **SupportSpread** | Concentrated / Spread | ReasoningLoad | question entities split across different pages and no single passage covers them all |
| 2 | **ClosedBookConfidence** | Confident / Unsure / IDK | ParametricGap | P(first token starts 'I don't know') prefilling the bare question: < .1 / .1-.5 / > .5 |
| 2 | **GroundedConfidence** | Confident / Unsure / IDK | EvidenceGap, ParametricGap | same, prefilling the full RAG prompt (its KV cache is reused when we Serve) |
| 3 | **ParametricAgreement** | Agree / NoParametric / Disagree | EvidenceGap, ParametricGap | closed-book answer (<= 8 tokens) vs the extractive span from the passages |
| 4 | **AnswerGrounding** | Supported / Partial / Unsupported | Outcome | generated answer found in / entailed by the passages (alias match + small NLI model) |

Tier cost (utility units): tier 1: 0.005, tier 2: 0.015, tier 3: 0.04

## Context (3, observed)

| Node | States | Meaning |
|---|---|---|
| **HistoryCandidates** | None / One / Many | antecedents for a pronoun in the previous question AND answer |
| **ClarifyRounds** | 0 / 1 / 2+ | clarifying questions already asked for this question |
| **SearchRounds** | 0 / 1 / 2+ | searches already done for this question |

## Outcome (answer model)

States ['Correct', 'Abstain', 'Wrong']; parents Ambiguity, ContextDependence, EvidenceGap, ParametricGap, ReasoningLoad.
Multinomial logit, base (Abstain, Wrong) = (-2.6, -2.8); effect of each parent being High (dAbstain, dWrong):

- Ambiguity: (0.2, 1.4)
- ContextDependence: (0.8, 0.9)
- EvidenceGap: (1.5, 0.9)
- ParametricGap: (0.9, 0.5)
- ReasoningLoad: (0.9, 1.2)
- interaction EvidenceGap & ParametricGap: (1.6, 0.6)

## Decision (6 actions)

Each action a in Rewrite, Search, Decompose, Clarify has its own learned table P(Outcome after a | 5 causes, HistoryCandidates), learned in the same EM as the rest (every action was run on every labelled question). Why: the first design (below) let an action only CLEAR causes, so it could not represent an action that hurts (Decompose on a simple question) and over-predicted Decompose (30% vs 23% correct on held-out questions).

The hand-set intervention model below is (1) the Dirichlet prior of those tables and (2) the model for second rounds (SearchRounds / ClarifyRounds > 0), which the labelled data does not cover.

Intervention model: every action except Serve/Abstain clears some question-side causes, then searches the web again, so the evidence-side cause (EvidenceGap) is drawn anew from the web tables below.

| Action | Cost | Clears (P success) |
|---|---|---|
| **Serve** | 0.0 | nothing (answer now) |
| **Rewrite** | 0.1 | ContextDependence {'None': 0.1, 'One': 0.85, 'Many': 0.3} |
| **Search** | 0.08 | nothing (its value is the fresh retrieval) |
| **Decompose** | 0.15 | ReasoningLoad 0.8 |
| **Clarify** | 0.2 | Ambiguity 0.9, ContextDependence 0.9 |
| **Abstain** | 0.0 | - (outcome = Abstain) |

Clarify success is scaled by user fatigue {'0': 1.0, '1': 0.7, '2+': 0.4}; each earlier clarifying question costs 0.1 more.

Web retrieval (noisy-OR; leak by SearchRounds):

- EvidenceGap: leak {'0': 0.1, '1': 0.45, '2+': 0.75}, Ambiguity 0.35, ContextDependence 0.5, ReasoningLoad 0.45

## Utility (policy, not learned)

Correct +1, Abstain 0, Wrong -lambda; default lambda = 2.5. Serve beats Abstain when P(Wrong)/P(Correct) < 1/lambda, so lambda is a risk level: `learn_v3.choose_lambda` picks it from a target share of wrong answers among served ones on validation data. Hedged answer after generation: {'Correct': 0.6, 'Abstain': 0.0, 'Wrong': -0.5}.

## How the numbers are learned (learn_v3.py)

1. Cut-offs of real-valued symptoms: information gain on the training split only.
2. Weak cause labels make causes partly observed (each label wrong with probability 0.05).
3. The tables above are only a Dirichlet prior; its strength alpha is chosen by grouped cross-validation (alpha = 0 ignores them).
4. EM from the hand-set start and random starts; the spread between starts is reported.
5. Action outcome tables: learned in the same MAP-EM; every action's result is also evidence about the causes.
6. recovery_test.py checks all of this on data from a known 'true' network.
