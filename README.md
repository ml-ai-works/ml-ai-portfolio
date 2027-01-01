<div align="center">

# Machine learning and AI portfolio

**18 end-to-end projects** · forecasting · classification · causal inference · experiments · recommenders · deep learning · LLM apps and evaluation · optimisation · data engineering

Energy · hardware reliability · retail · banking · healthcare · media · remote sensing · back-office documents · decision support · real estate and GIS

**[nextgendataeng.com](https://nextgendataeng.com)**

</div>

Every project shows:

- **A plain business question**, answered with a number, not just a model score.
- **A simple baseline first**, with every model measured against it.
- **Honest uncertainty:** bootstrap confidence intervals and paired comparisons, on splits that match real use (by time, by customer, by device).
- **Reproducibility:** one command fetches the public data and reruns everything; tests guard against leakage; CI runs on every push.
- **Stated limits:** what the result does not show, and what would change it.

> Each project lives in its own private repository with code, tests, an executed notebook, charts and a write-up. Access is available on request: [han-sar@nextgendataeng.com](mailto:han-sar@nextgendataeng.com).

**Jump to:** [At a glance](#at-a-glance) · [Highlights](#highlights) · [Architecture](#architecture) · [Projects](#projects) · [Skills](#skills-covered) · [Tech stack](#tech-stack) · [Contact](#contact)

## At a glance

| # | Project | Domain | Headline result |
|---|---|---|---|
| 01 | [Load forecasting](#01--load-forecasting) | Energy | **2.2% error** vs 8.0% for “same hour last week”, on 731 test days |
| 02 | [Failure prediction, deployed](#02--failure-prediction-deployed) | Hardware reliability | **15.9 failures** per 100 inspections vs 7.6 for the rule of thumb; served by a Dockerised API |
| 03 | [Survival analysis](#03--survival-analysis) | Hardware reliability | **11.5%** of drives fail by age 8; the naive estimate says 2.5% |
| 09 | [Customer lifetime value](#09--customer-lifetime-value) | Retail | BG/NBD beats boosting: top 10% of customers by predicted value cover **61%** of next half-year revenue |
| 14 | [Credit risk and fairness](#14--credit-risk-and-fairness) | Banking | Scorecard: **+40,700** per 1,000 applicants; under-30 good payers approved 10 pts less, fixable at no detectable cost |
| 15 | [Hospital readmission](#15--hospital-readmission) | Healthcare | Calls to the top 10% reach **25%** of readmissions; a hidden future-visit leak would fake AUC 0.80 |
| 04 | [Building clustering](#04--building-clustering) | Energy | Five load shapes explain **65%** of behaviour vs 15% for use type; 9% of real meter-weeks are stuck |
| 05 | [Causal pricing](#05--causal-pricing) | Energy | Dynamic prices cut use **6.1%** in High-price hours; the naive comparison said 12.9% |
| 17 | [A/B testing](#17--ab-testing) | Product | Daily peeking makes **21%** of no-effect tests 'win' (not 5%); O'Brien-Fleming fixes it, CUPED needs **21% fewer** users |
| 12 | [Recommender system](#12--recommender-system) | Media | Split by time, “popular this week” ties the best model (**0.265** vs 0.273 recall@10); a random split would crown ALS |
| 10 | [Intent classification](#10--intent-classification) | Banking | Embeddings + logistic: **93.3%**, tied with fine-tuning, nearly free; best Claude 86% |
| 11 | [RAG question answering](#11--rag-question-answering) | Knowledge assistants | Reranked retrieval lifts correct answers from 76.5% to **94.5%**; two LLM graders agree at κ 0.96 |
| 13 | [LLM fine-tuning vs prompting](#13--llm-fine-tuning-vs-prompting) | Decision support | 3 pasted examples lift Claude from **67% to 85%**; LoRA on 38 records: no gain |
| 16 | [Document extraction](#16--document-extraction) | Back office | Haiku reading the photo: **96%** field F1 at $0.30 per 1,000 receipts; OCR + rules 36% |
| 06 | [Satellite vision](#06--satellite-vision) | Remote sensing | Fine-tuned ResNet: **93.8%** with 216 labels, 98.7% with all; a CNN from scratch gets 80.7% with 216 |
| 07 | [Battery optimization](#07--battery-optimization) | Energy | Forecast-driven schedule captures **76%** of hindsight profit; 3× a clock rule |
| 08 | [Project risk simulation](#08--project-risk-simulation) | Project management | The usual plan is met by **15%** of projects; a P90 calibrated on past projects holds for **94%**, expert ranges' for 55% |
| 18 | [Public-records crawler](#18--public-records-crawler) | Real estate / GIS | 9 live sources into PostGIS; permits linked to the right parcel **99.6%** of the time vs 68.2% by exact address; every planted breaking change caught |

## Highlights

Four projects that together show the range: a deployed model, a causal estimate, a retrieval system and a pre-registered LLM evaluation.

<table>
<tr>
<td width="50%" valign="top"><a href="#02--failure-prediction-deployed"><img src="images/02.png" alt="Failure prediction, deployed chart"></a><br><b>02 · Failure prediction, deployed</b><br>Predicts drive failures and serves the model as a Dockerised API, with reasons per drive.</td>
<td width="50%" valign="top"><a href="#05--causal-pricing"><img src="images/05.png" alt="Causal pricing chart"></a><br><b>05 · Causal pricing</b><br>Measures a price change's real effect; the naive comparison doubled it.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="#11--rag-question-answering"><img src="images/11.png" alt="RAG question answering chart"></a><br><b>11 · RAG question answering</b><br>Retrieval-augmented answers, with the LLM grader checked against a second grader.</td>
<td width="50%" valign="top"><a href="#13--llm-fine-tuning-vs-prompting"><img src="images/13.png" alt="LLM fine-tuning vs prompting chart"></a><br><b>13 · LLM fine-tuning vs prompting</b><br>Pre-registered test of fine-tuning vs prompting on a small set of expert records.</td>
</tr>
</table>

## Architecture

Each project repo carries the same small toolkit, so splits, confidence intervals and charts are computed the same way everywhere. Each project section below has its own stage-by-stage pipeline.

```mermaid
flowchart LR
    subgraph common["Shared toolkit, vendored into every project"]
        direction TB
        dl["Downloads + paths<br/>public data, never committed"]
        sp["Splits<br/>time, group, rolling-origin"]
        mt["Metrics<br/>bootstrap CIs, paired deltas"]
        llm["LLM calls<br/>isolated, logged"]
        pl["Charts + tables"]
    end
    forecast["Prediction and forecasting<br/>01 02 03 09 14 15"]
    common --> forecast
    customers["Customers, behavior and experiments<br/>04 05 17 12"]
    common --> customers
    ai["LLMs, NLP and computer vision<br/>10 11 13 16 06"]
    common --> ai
    decisions["Decisions under uncertainty<br/>07 08"]
    common --> decisions
    data["Data engineering<br/>18"]
    common --> data
    ship["Each project repo<br/>code + tests · executed notebook<br/>charts · write-up · study guide"]
    forecast --> ship
    customers --> ship
    ai --> ship
    decisions --> ship
    data --> ship
    ship --> ci["CI on every push<br/>tests · lint · Docker build"]
```

## Projects

### Prediction and forecasting

#### 01 · Load forecasting

*Energy* · **How much power will New England need each hour tomorrow?**

<img src="images/01.png" alt="Load forecasting result chart" width="640">

- **Result:** **2.2% error** vs 8.0% for “same hour last week”, on 731 test days
- **Key finding:** models trained on 12 years of history forecast 350–450 MW too high, most at midday. That's the shape of growing rooftop solar. A 28-day rolling per-hour bias correction took boosting from 3.07% to 2.24% MAPE (baseline 8.0%). Lesson: look at residuals by hour, not just the average error.
- **Key concepts:** Gradient boosting, Ridge, SARIMAX, Rolling backtest, Prediction bands
- **Data:** ISO New England hourly load
- **Repository:** [load-forecasting](https://github.com/ml-ai-works/load-forecasting) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["ISO-NE hourly load + temperature, 2003–2017"]:::data
    s10["Features known at 10:00 the day before (leak-tested)"]:::prep
    s20["Ridge"]:::model
    s21["SARIMAX"]:::model
    s22["Gradient boosting + hourly bias fix"]:::model
    s30["Rolling-origin backtest, 24 monthly folds"]:::eval
    s40["Hourly forecast with P10/P90 range"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s10 --> s22
    s20 --> s30
    s21 --> s30
    s22 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 02 · Failure prediction, deployed

*Hardware reliability* · **Which hard drives will fail in the next 30 days?**

<img src="images/02.png" alt="Failure prediction, deployed result chart" width="640">

- **Result:** **15.9 failures** per 100 inspections vs 7.6 for the rule of thumb; served by a Dockerised API
- **Key finding:** logistic regression beat random forest and gradient boosting (PR-AUC 0.078 vs 0.041 and 0.057) once SMART counters were log-scaled. The slowest parts were plumbing, not models: a bootstrap and a string `np.isin` each took hours until rewritten. Lesson: try the simple model properly before the complex one, and profile before blaming the model.
- **Key concepts:** Logistic, Random forest, Gradient boosting, FastAPI, Docker, MLflow
- **Data:** Backblaze Drive Stats
- **Repository:** [failure-prediction](https://github.com/ml-ai-works/failure-prediction) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["Backblaze SMART snapshots"]:::data
    s10["30-day failure label; split by drive and by quarter"]:::prep
    s20["Logistic · random forest · boosting"]:::model
    s30["Drive-level bootstrap PR-AUC; cost-based alarm threshold"]:::eval
    s40["FastAPI + Docker service with reasons"]:::out
    s41["Drift report"]:::out
    s00 --> s10
    s10 --> s20
    s20 --> s30
    s30 --> s40
    s30 --> s41
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 03 · Survival analysis

*Hardware reliability* · **How long do hard drives last, and when should you replace them?**

<img src="images/03.png" alt="Survival analysis result chart" width="640">

- **Result:** **11.5%** of drives fail by age 8; the naive estimate says 2.5%
- **Key finding:** ignoring the age at which drives entered the data hid three quarters of the failures (2.5% vs 11.5% failed by age 8). Per-model Weibull fits on a one-year age slice gave nonsense shapes (0.0, 6.2). Lesson: survivorship bias is the default in fleet data, and a narrow observation window limits what any model can extrapolate.
- **Key concepts:** Kaplan-Meier, Cox, Weibull, Left truncation
- **Data:** Backblaze Drive Stats, 334k drives
- **Repository:** [survival-analysis](https://github.com/ml-ai-works/survival-analysis) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["Backblaze drive histories, 334k drives"]:::data
    s10["One row per drive: entry age, last age, failed?"]:::prep
    s20["Kaplan-Meier · Weibull · Cox, with left truncation"]:::model
    s30["Against the naive estimates; hazard check by age band"]:::eval
    s40["Survival curves and a replacement age"]:::out
    s00 --> s10
    s10 --> s20
    s20 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 09 · Customer lifetime value

*Retail* · **Which customers are about to stop buying, and what is each worth?**

<img src="images/09.png" alt="Customer lifetime value result chart" width="640">

- **Result:** BG/NBD beats boosting: top 10% of customers by predicted value cover **61%** of next half-year revenue
- **Key finding:** a four-parameter probability model (BG/NBD + Gamma-Gamma) beat gradient boosting at ranking customers by future revenue (61% vs 57% in the top 10%), and boosting even lost to "same as last half-year". Lesson: with small data, a model whose structure matches the behaviour beats a flexible one.
- **Key concepts:** BG/NBD, Gamma-Gamma, Gradient boosting, Churn definition test
- **Data:** UCI Online Retail II
- **Repository:** [customer-lifetime-value](https://github.com/ml-ai-works/customer-lifetime-value) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["Online Retail II orders, 2009–2011"]:::data
    s10["Cutoff date; recency, frequency, value"]:::prep
    s20["BG/NBD + Gamma-Gamma, fitted from scratch"]:::model
    s21["Gradient boosting"]:::model
    s30["Next-6-month revenue capture, paired bootstrap"]:::eval
    s40["Customer value ranking and churn view"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s20 --> s30
    s21 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 14 · Credit risk and fairness

*Banking* · **Who should get credit, and is the decision fair across groups?**

<img src="images/14.png" alt="Credit risk and fairness result chart" width="640">

- **Result:** Scorecard: **+40,700** per 1,000 applicants; under-30 good payers approved 10 pts less, fixable at no detectable cost
- **Key finding:** a hand-built scorecard captured most of the profit (+13,500 per 1,000 over a rule); boosting's extra 4,700 wasn't statistically separable. With no age in the model, good payers under 30 were still approved 10 points less often, through proxies. Lesson: a protected attribute must be kept to *measure* fairness, even when it's excluded from the decision.
- **Key concepts:** Scorecard, Gradient boosting, Calibration, Fairness audit
- **Data:** UCI credit card default
- **Repository:** [credit-risk-fairness](https://github.com/ml-ai-works/credit-risk-fairness) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["UCI credit default, 30,000 card holders"]:::data
    s10["Rule · WoE scorecard · boosting"]:::model
    s20["Calibration and profit-based threshold"]:::eval
    s21["Fairness audit by sex and age"]:::eval
    s30["Approval policy + fairness trade-off"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s20 --> s30
    s21 --> s30
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 15 · Hospital readmission

*Healthcare* · **Which patients will be readmitted within 30 days?**

<img src="images/15.png" alt="Hospital readmission result chart" width="640">

- **Result:** Calls to the top 10% reach **25%** of readmissions; a hidden future-visit leak would fake AUC 0.80
- **Key finding:** the patient-level split, the textbook leakage fix, changed AUC by only 0.003; a feature that looked like history ("this patient's visit count") but included future visits faked 0.68 → 0.80. The audit found patients 80+ readmitted most but reached least. Lesson: hunt leakage feature by feature ("would I know this at decision time?"), not only in the split.
- **Key concepts:** Patient-level split, Logistic, Gradient boosting, Subgroup audit
- **Data:** UCI Diabetes 130-US hospitals
- **Repository:** [hospital-readmission](https://github.com/ml-ai-works/hospital-readmission) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["Diabetes 130 US hospitals, 101k encounters"]:::data
    s10["Cleaning, ICD-9 groups, split by patient"]:::prep
    s20["Rule · logistic · boosting"]:::model
    s30["Recall at a 10% call budget, patient bootstrap, leak demo"]:::eval
    s40["Call list + subgroup audit"]:::out
    s00 --> s10
    s10 --> s20
    s20 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

### Customers, behavior and experiments

#### 04 · Building clustering

*Energy* · **Which buildings behave alike, and which look wrong?**

<img src="images/04.png" alt="Building clustering result chart" width="640">

- **Result:** Five load shapes explain **65%** of behaviour vs 15% for use type; 9% of real meter-weeks are stuck
- **Key finding:** building load shapes form a continuum (HDBSCAN found no clusters at all), yet five k-means shapes were stable and explained 65% of shape variance against 15% for the use-type label. The first fault detector failed because the "cleaned" data was itself 9% stuck readings. Lesson: without labels, validate by stability and planted signals, and look at the raw data before blaming the detector.
- **Key concepts:** PCA, k-means, Cluster stability, Isolation forest, Planted faults
- **Data:** Building Data Genome 2
- **Repository:** [building-clustering](https://github.com/ml-ai-works/building-clustering) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["BDG2 hourly meters, 1,578 buildings"]:::data
    s10["Normalised 48-hour load shapes"]:::prep
    s20["PCA + k-means load shapes"]:::model
    s21["Robust-z and isolation-forest fault scores"]:::model
    s30["Bootstrap stability (ARI)"]:::eval
    s31["Planted faults, recall at a 5% budget"]:::eval
    s40["Five named shapes + ranked alerts"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s20 --> s30
    s20 --> s31
    s21 --> s30
    s21 --> s31
    s30 --> s40
    s31 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 05 · Causal pricing

*Energy* · **Did a time-of-use price change how households use power?**

<img src="images/05.png" alt="Causal pricing result chart" width="640">

- **Result:** Dynamic prices cut use **6.1%** in High-price hours; the naive comparison said 12.9%
- **Key finding:** comparing tariff homes with the rest after the tariff said −12.9% in High-price hours; difference-in-differences against each home's own normal said −6.1% (CI −6.9 to −5.3), and the same code on 2012, with no prices, said +0.2%. The cut was −10% in winter and close to zero by August. Lesson: always run the estimator where the answer must be zero, and report how the effect changes over time, not one number.
- **Key concepts:** Difference-in-differences, Placebo test, Cluster bootstrap
- **Data:** Low Carbon London smart meters
- **Repository:** [causal-pricing](https://github.com/ml-ai-works/causal-pricing) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["167M smart-meter half-hours + 2013 tariff calendar"]:::data
    s10["DuckDB → parquet; each home's own normal per slot"]:::prep
    s20["Event-level difference-in-differences, ToU − Std"]:::model
    s30["2012 placebo, pre-trends, household bootstrap"]:::eval
    s40["Effect with CI, by month and by user size"]:::out
    s00 --> s10
    s10 --> s20
    s20 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 17 · A/B testing

*Product* · **How do we run an A/B test whose answer we can trust?**

<img src="images/17.png" alt="A/B testing result chart" width="640">

- **Result:** Daily peeking makes **21%** of no-effect tests 'win' (not 5%); O'Brien-Fleming fixes it, CUPED needs **21% fewer** users
- **Key finding:** in thousands of simulated experiments with a known truth, daily peeking turned a 5% false-winner rate into 21%, 20 uncorrected metrics into 49%, and a per-session standard error into 9.4%. Each fix (O'Brien-Fleming, Holm, the delta method) restored 4–5% at little cost, and CUPED needed 21% fewer users. A logging bug losing 1.4% of treatment users passed the sample-ratio check 78% of the time. Lesson: most experiment errors are habits, and the safeguards only catch what they are powered to catch.
- **Key concepts:** Power analysis, Sequential testing, CUPED, Multiple testing, Delta method
- **Data:** Simulated (labeled)
- **Repository:** [ab-testing](https://github.com/ml-ai-works/ab-testing) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["Simulated shoppers: zero-heavy, skewed spend"]:::data
    s10["Size the test from past data (power analysis)"]:::prep
    s20["z-test · CUPED · delta method"]:::model
    s21["O'Brien-Fleming · mSPRT · Holm / BH · SRM check"]:::model
    s30["Thousands of simulated experiments, known truth"]:::eval
    s40["Pre-test checklist; which method to use when"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s20 --> s30
    s21 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 12 · Recommender system

*Media* · **Which movies should we show each user next?**

<img src="images/12.png" alt="Recommender system result chart" width="640">

- **Result:** Split by time, “popular this week” ties the best model (**0.265** vs 0.273 recall@10); a random split would crown ALS
- **Key finding:** on a random split, ALS doubled the popularity baseline. Split by time, a "most popular this week" list identical for every user tied the best model (EASE +0.8 points, CI −0.3 to +1.9), and the production-style two-stage re-ranker lost to it. Lesson: the split can reverse a ranking, and the baseline must be the strongest simple thing (recent popularity), not the weakest.
- **Key concepts:** EASE, Item-kNN, ALS, Re-ranking, Time split
- **Data:** MovieLens 1M
- **Repository:** [recommender-system](https://github.com/ml-ai-works/recommender-system) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["MovieLens 1M: 1M ratings, 6,040 users"]:::data
    s10["Global time split: train / validation / test"]:::prep
    s20["Popular (all time, last 7 days)"]:::model
    s21["Item-kNN · EASE · ALS"]:::model
    s30["Gradient-boosted re-ranker"]:::model
    s40["recall@10, coverage; paired bootstrap; random-split contrast"]:::eval
    s50["Which list to launch, and what to A/B test"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s20 --> s30
    s21 --> s30
    s30 --> s40
    s40 --> s50
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

### LLMs, NLP and computer vision

#### 10 · Intent classification

*Banking* · **Can we route support messages automatically, and is a large model worth it?**

<img src="images/10.png" alt="Intent classification result chart" width="640">

- **Result:** Embeddings + logistic: **93.3%**, tied with fine-tuning, nearly free; best Claude 86%
- **Key finding:** a frozen 33M-parameter embedding model tied a fine-tuned 150M ModernBERT (93.3% vs 93.7%, CI crosses zero) and beat it by 17 points with 10 examples per intent. Claude without training data reached 86% at about $4 per 1,000 messages. Lesson: measure the cheap tier first, and put cost next to accuracy.
- **Key concepts:** TF-IDF, Sentence embeddings, Fine-tuned transformer, Claude zero/few-shot
- **Data:** BANKING77
- **Repository:** [intent-classification](https://github.com/ml-ai-works/intent-classification) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["BANKING77: 13,083 messages, 77 intents"]:::data
    s10["TF-IDF · embeddings + logistic"]:::model
    s11["Fine-tuned ModernBERT"]:::model
    s12["Claude zero/few-shot (isolated CLI)"]:::model
    s20["Official test split, paired bootstrap, cost per 1,000"]:::eval
    s30["Accuracy × cost recommendation"]:::out
    s00 --> s10
    s00 --> s11
    s00 --> s12
    s10 --> s20
    s11 --> s20
    s12 --> s20
    s20 --> s30
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 11 · RAG question answering

*Knowledge assistants* · **Can an assistant answer from documents, and how do we know it is right?**

<img src="images/11.png" alt="RAG question answering result chart" width="640">

- **Result:** Reranked retrieval lifts correct answers from 76.5% to **94.5%**; two LLM graders agree at κ 0.96
- **Key finding:** retrieval quality set the ceiling almost exactly: when the answer passage was in the top 5 the model was right every time, and when it wasn't it mostly said "not in the documents". A reranker moved recall@1 from 0.65 to 0.84 and correct answers to 94.5% (76.5% closed book). Lesson: measure and fix retrieval before touching prompts.
- **Key concepts:** BM25, Dense + hybrid retrieval, Reranking, LLM grading
- **Data:** rag-mini-wikipedia
- **Repository:** [rag-question-answering](https://github.com/ml-ai-works/rag-question-answering) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["3,200 Wikipedia passages, 918 questions"]:::data
    s10["BM25 · dense · hybrid · reranked retrieval"]:::model
    s20["Claude answers from the top 5 passages"]:::model
    s30["Recall@k; LLM grader checked with κ"]:::eval
    s40["Correctness and faithfulness per retriever"]:::out
    s00 --> s10
    s10 --> s20
    s20 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 13 · LLM fine-tuning vs prompting

*Decision support* · **Does a small set of expert records make an AI model decide better?**

<img src="images/13.png" alt="LLM fine-tuning vs prompting result chart" width="640">

- **Result:** 3 pasted examples lift Claude from **67% to 85%**; LoRA on 38 records: no gain
- **Key finding:** three pasted examples lifted a frontier model from 0.67 to 0.85 decision accuracy (paired CI excludes zero), while LoRA on a 1.5B model trained on 38 records showed no detectable gain. Showing examples can beat training when data is tiny.
- **Key concepts:** LoRA fine-tuning, Few-shot prompting, Inspect evals, Bootstrap CIs
- **Data:** Simulated (labeled)
- **Repository:** [llm-decision-eval](https://github.com/ml-ai-works/llm-decision-eval) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["60 expert trip records"]:::data
    s10["Split by trail; inputs frozen by checksum"]:::prep
    s20["Prompting · few-shot · LoRA fine-tune"]:::model
    s30["Inspect task, rubric + LLM grader"]:::eval
    s40["Paired-bootstrap report"]:::out
    s00 --> s10
    s10 --> s20
    s20 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 16 · Document extraction

*Back office* · **Can we extract totals and line items from receipt photos, and at what cost?**

<img src="images/16.png" alt="Document extraction result chart" width="640">

- **Result:** Haiku reading the photo: **96%** field F1 at $0.30 per 1,000 receipts; OCR + rules 36%
- **Key finding:** an LLM couldn't rescue OCR: parsing Tesseract's text with Haiku lifted field F1 only from 0.36 to 0.51, while Haiku reading the photo directly reached 0.96, for less money ($0.30 per 1,000). Lesson: find the stage that loses information; improving later stages can't recover it.
- **Key concepts:** OCR + rules, Vision-language model, Field-level F1
- **Data:** CORD v2
- **Repository:** [document-extraction](https://github.com/ml-ai-works/document-extraction) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["CORD v2 receipt photos"]:::data
    s10["Tesseract OCR + rules"]:::model
    s11["Claude on OCR text or on the image"]:::model
    s20["Field-level F1, cost per 1,000"]:::eval
    s30["Which approach to use + failure gallery"]:::out
    s00 --> s10
    s00 --> s11
    s10 --> s20
    s11 --> s20
    s20 --> s30
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 06 · Satellite vision

*Remote sensing* · **What does a satellite image show, and how much labeled data do we need?**

<img src="images/06.png" alt="Satellite vision result chart" width="640">

- **Result:** Fine-tuned ResNet: **93.8%** with 216 labels, 98.7% with all; a CNN from scratch gets 80.7% with 216
- **Key finding:** at a fixed training budget, a pretrained network fine-tuned on 216 tiles beat a CNN trained from scratch on 21,600, with a paired CI clear of zero. Given 4× the training, the CNN reached 97.1% and the claim collapsed. The real result: pretraining is worth 13 points with 216 labels and 1.6 with all of them. Lesson: before publishing a surprising headline, give the losing model a fair chance.
- **Key concepts:** CNN, Transfer learning, Learning curves, Paired bootstrap
- **Data:** EuroSAT
- **Repository:** [satellite-vision](https://github.com/ml-ai-works/satellite-vision) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["EuroSAT: 27,000 Sentinel-2 tiles, 10 classes"]:::data
    s10["Fixed test set; 1% / 10% / 100% training subsets"]:::prep
    s20["Colour histograms + logistic"]:::model
    s21["Small CNN from scratch"]:::model
    s22["ResNet-18: frozen probe and fine-tune"]:::model
    s30["Same test tiles, 3 draws, paired bootstrap"]:::eval
    s40["Learning curves + confusion matrix"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s10 --> s22
    s20 --> s30
    s21 --> s30
    s22 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

### Decisions under uncertainty

#### 07 · Battery optimization

*Energy* · **When should a battery charge and discharge?**

<img src="images/07.png" alt="Battery optimization result chart" width="640">

- **Result:** Forecast-driven schedule captures **76%** of hindsight profit; 3× a clock rule
- **Key finding:** the textbook says a noisy forecast can lose to a simple clock rule. On real 2016 ISO-NE prices even "yesterday's prices" earned 2.7× the clock ($71k vs $26k), and a boosting forecast captured 76% of hindsight profit. Daily money lost tracked the forecast's ranking of hours, not its MAE. Lesson: evaluate a forecast on the decision it feeds.
- **Key concepts:** Linear programming, Mixed-integer programming, Price forecasting, Block bootstrap
- **Data:** ISO New England prices
- **Repository:** [battery-optimization](https://github.com/ml-ai-works/battery-optimization) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["ISO-NE day-ahead prices, 2003–2016"]:::data
    s10["Boosting price forecast (inputs ≥24 h old)"]:::model
    s20["Daily LP / MILP schedule (HiGHS)"]:::model
    s30["Paid at actual prices; weekly block bootstrap"]:::eval
    s40["Profit vs hindsight, naive and clock rule"]:::out
    s00 --> s10
    s10 --> s20
    s20 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

#### 08 · Project risk simulation

*Project management* · **How likely is the project to run late or over budget?**

<img src="images/08.png" alt="Project risk simulation result chart" width="640">

- **Result:** The usual plan is met by **15%** of projects; a P90 calibrated on past projects holds for **94%**, expert ranges' for 55%
- **Key finding:** in a simulated world with a known truth, the usual plan was met by 15% of projects, and Monte Carlo on the experts' own ranges gave a P90 that held for only 55%: correlation widened the range but couldn't fix ranges centred too low. Calibrating on 60 past projects (hierarchical PyMC model) gave a P90 that held for 94%, and updating on the first three tasks cut the range by 30%. Lesson: simulation fixes the arithmetic, only outcome data fixes the inputs, and a P90 is judged by its hit rate.
- **Key concepts:** Monte Carlo, Bayesian updating (PyMC), Hierarchical model, Sensitivity analysis
- **Data:** Simulated (labeled)
- **Repository:** [project-risk-simulation](https://github.com/ml-ai-works/project-risk-simulation) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["Simulated world: 60 past + 300 new projects"]:::data
    s10["Monte Carlo on expert ranges (copula)"]:::model
    s11["Hierarchical Bayesian overrun model (PyMC)"]:::model
    s20["Mid-project update from finished tasks"]:::model
    s30["P90 hit rate, pinball loss; paired bootstrap"]:::eval
    s40["P10/P50/P90 date and cost; which task to de-risk"]:::out
    s00 --> s10
    s00 --> s11
    s10 --> s20
    s11 --> s20
    s20 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

### Data engineering

#### 18 · Public-records crawler

*Real estate / GIS* · **Can we collect parcels, zoning, flood zones and permits from public sites, notice when a source changes, and link each permit to its parcel?**

<img src="images/18.png" alt="Public-records crawler result chart" width="640">

- **Result:** 9 live sources into PostGIS; permits linked to the right parcel **99.6%** of the time vs 68.2% by exact address; every planted breaking change caught
- **Key concepts:** ArcGIS REST, Socrata, PDF parsing, Playwright, PostGIS, Change detection, Versioned loads
- **Data:** Austin and Travis County public records
- **Repository:** [public-records-crawler](https://github.com/ml-ai-works/public-records-crawler) (private)

<details><summary>Pipeline</summary>

```mermaid
flowchart LR
    s00["9 public sources: ArcGIS REST · Socrata · HTML page · PDF"]:::data
    s10["Polite client: robots.txt, pacing, retries; raw zone"]:::prep
    s20["Schema, volume, blanks, codes, geometry checks"]:::model
    s21["Versioned loads into PostGIS"]:::model
    s30["Parcel-match check · planted changes · replay"]:::eval
    s40["Parcel layers + source health table"]:::out
    s00 --> s10
    s10 --> s20
    s10 --> s21
    s20 --> s30
    s21 --> s30
    s30 --> s40
    classDef data fill:#ddf4ff,stroke:#0969da,color:#0a3069
    classDef prep fill:#f6f8fa,stroke:#6e7781,color:#24292f
    classDef model fill:#fbefff,stroke:#8250df,color:#3e1f79
    classDef eval fill:#fff8c5,stroke:#9a6700,color:#4d2d00
    classDef out fill:#dafbe1,stroke:#1a7f37,color:#044f1e
```

</details>

## Skills covered

| Skill | Projects |
|---|---|
| Forecasting and time series | [01](#01--load-forecasting) |
| Classification, ranking, explainability | [02](#02--failure-prediction-deployed), [10](#10--intent-classification), [14](#14--credit-risk-and-fairness), [15](#15--hospital-readmission) |
| Survival analysis and lifetime value | [03](#03--survival-analysis), [09](#09--customer-lifetime-value) |
| Unsupervised learning, anomaly detection | [04](#04--building-clustering) |
| Causal inference and experiments | [05](#05--causal-pricing), [17](#17--ab-testing) |
| Recommender systems | [12](#12--recommender-system) |
| Deep learning, NLP, computer vision | [06](#06--satellite-vision), [10](#10--intent-classification) |
| LLM apps: prompting, RAG, fine-tuning, evaluation | [10](#10--intent-classification), [11](#11--rag-question-answering), [13](#13--llm-fine-tuning-vs-prompting), [16](#16--document-extraction) |
| Optimization and simulation | [07](#07--battery-optimization), [08](#08--project-risk-simulation) |
| Statistics: CIs, power, calibration, multiple testing | [01](#01--load-forecasting), [03](#03--survival-analysis), [13](#13--llm-fine-tuning-vs-prompting), [17](#17--ab-testing) |
| Responsible AI: fairness and subgroup audits | [14](#14--credit-risk-and-fairness), [15](#15--hospital-readmission) |
| Production: APIs, Docker, MLflow, monitoring, tests | [01](#01--load-forecasting), [02](#02--failure-prediction-deployed), [18](#18--public-records-crawler) |
| Data engineering: crawling, ETL, PostGIS, data quality | [18](#18--public-records-crawler) |

## Tech stack

- **Core:** Python 3.12, pandas, NumPy, SciPy, DuckDB, matplotlib
- **Machine learning:** scikit-learn (gradient boosting, random forests, linear models, clustering, isolation forest)
- **Statistics:** statsmodels, lifelines (survival), PyMC (Bayesian), bootstrap and paired tests
- **Deep learning and NLP:** PyTorch, Hugging Face Transformers, PEFT (LoRA), sentence-transformers, BM25
- **LLMs:** Claude (prompting, vision, grading), Inspect evals
- **Recommenders and optimisation:** implicit (ALS), linear and mixed-integer programming (HiGHS)
- **Data engineering:** PostgreSQL/PostGIS, psycopg, ArcGIS REST and Socrata APIs, Playwright, pdfplumber
- **Production:** FastAPI, Docker, MLflow, pytest, ruff, uv, GitHub Actions

## Contact

Questions, collaboration or access to a project repo: **[han-sar@nextgendataeng.com](mailto:han-sar@nextgendataeng.com)** · Website: **[nextgendataeng.com](https://nextgendataeng.com)**
