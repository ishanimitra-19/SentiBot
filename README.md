<img src="app/assets/sentibot.svg" width="96" alt="SentiBot logo: a smiling blue robot">

# SentiBot

A general emotion and sentiment reader for public discourse. Type any word or
sentence ("mamdani", "AI", "electric cars"); SentiBot pulls public posts that
mention it, labels every post with a local emotion model, and reports how people
feel: the specific emotions that come up, plus the **mean, median, mode and
outliers** of the sentiment.

SentiBot is a five-step text pipeline. Each step is a standard NLP task.

1. Query processing

Your phrase is split into words (tokenised) and filler words are dropped (stopword removal).
"How do people feel about AI?" becomes the search term ai.

2. Retrieval (building the corpus)

It pulls the most recent posts that mention the term from Reddit, Bluesky, Hacker News, news headlines and X.
This set of posts is the corpus everything else runs on.

3. Preprocessing (cleaning the text)

Strips links, markup and quoted replies so only the author's own words remain.
Drops deleted posts, bots, very short posts and non-English text.
Keeps only posts that mention the term as a whole word ("AI", not "air").
Removes near-duplicates so one copied post doesn't count twice.

4. Emotion classification (the core model)

The model is RoBERTa, a transformer, fine-tuned on GoEmotions: 58,000 Reddit comments hand-labelled with 27 emotions plus neutral.
Each post is broken into subword tokens and the model outputs a probability for every emotion.
It's multi-label: one post can be both "annoyance" and "disapproval". An emotion counts as expressed at probability 0.25 or higher.
Example: "Mamdani is doing great work" → admiration 0.8.

5. Scoring and aggregation

Each post gets a valence score from −1 to +1: the probability on positive emotions minus the probability on negative ones.
Across all posts it reports the mode (most expressed emotion), median, mean and outliers.

How we know the model is decent

Baseline: VADER, a word-list sentiment scorer with no machine learning.
On the GoEmotions test set, the model gets polarity right 75% of the time against VADER's 62%.

The other models in the project

Stance and framing: a second transformer (DeBERTa) does zero-shot classification. It's asked whether a post implies a sentence like "the author supports X", so it needs no training data for new labels. This is the experimental part.
Market tab: FinBERT, a model trained on financial text, scores WallStreetBets comments.

It extends the BC3705 project *Predicting Electoral Outcomes and Financial Market
Movements Through Sentiment Analysis* (Metla & Mitra). The original election,
media-framing and market experiments are included as modules that run on the
same pipeline.

## What it does

| Step | What happens | Where |
| --- | --- | --- |
| Collect | Reddit (PullPush + Arctic Shift archives), Bluesky, Hacker News, news headlines (GDELT), X (official API, optional) | `src/sentiscope/sources/` |
| Clean | strip links, quotes and markup; drop removed posts, bots, non-English, off-topic and duplicate posts | `textproc.py` |
| Label | 27 emotions + neutral per post (RoBERTa fine-tuned on GoEmotions), a valence score in [-1, 1], optional stance toward the topic | `models/` |
| Summarise | mode, median, mean (with bootstrap interval), spread, Tukey and modified-z outliers, rare emotions, by-source and by-day breakdowns | `stats.py` |
| Show | web app, command line, CSV/JSON/Markdown exports | `app/`, `cli.py` |

All models run locally. The only network traffic is the search for posts.

The Python package and the project folder are still named `sentiscope`
internally; `sentibot` is the command you type (the old `sentiscope` command
keeps working).

## Run it on your computer

SentiBot runs locally: the models are too heavy for a static web page, so there
is no hosted version. You need Python 3.10 or newer and about 2 GB of free disk.

```bash
git clone <this repository's URL>
cd sentibot
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
sentibot app                                            # opens http://localhost:8501
```

The first search downloads the emotion model from Hugging Face (about 500 MB);
after that it is cached. Keep the project outside iCloud-synced folders such as
Desktop or Documents on a Mac: iCloud offloads the environment's files and the
app stalls.

## Use it

```bash
sentibot app                                   # web app at http://localhost:8501
sentibot read "mamdani"                       # same analysis in the terminal
```

Type a word or a sentence; that is the only input. The backend plans the rest
(`reader.auto_plan`):

* **Sources** - every source that can be used right now. X joins automatically
  once its keys are in `.env`. It is billed per post, so each search is capped
  at $0.10 (20 posts); change `X_MAX_COST_PER_SEARCH` to adjust, or set
  `X_AUTO=off` to leave X out.
* **Sample** - the 200 most recent posts from each source (X: at most 20).
* **Time window** - none is imposed. Sources return their newest posts first, so
  a busy topic is read over hours and a quiet one over months. The period
  actually covered is shown with the results.
* **Stance** - off (experimental).

While it runs, a status panel names each step ("Reading Reddit posts…") and
ticks off what has finished. The terminal command still accepts overrides:

```bash
sentibot read "AI" --stance --limit 300
sentibot read "electric cars" --sources reddit bluesky --since 2026-11-01 --subreddits cars
```

Each `read` saves `posts.csv`, `summary.json` and `summary.md` under
`results/reads/`.

### Reading the output

* **Verdict** - share of posts that are negative, positive, or neutral/mixed.
* **Mode** - the emotion expressed by the most posts. A post "expresses" every
  emotion the model scores at 0.25 or higher (the threshold with the best
  macro-F1 on the GoEmotions test set in our evaluation).
* **Median** - the median valence, and the emotion of the post at the median.
* **Mean** - mean valence with a 95% bootstrap interval, and the mean weighted
  by upvotes.
* **Outliers** - posts beyond Tukey's inner fences (1.5 x IQR, "mild") and outer
  fences (3 x IQR, "extreme"), posts with a modified z-score above 3.5, and
  confident posts whose emotion is rare in the sample.
* **Stance** (optional) - emotion tells you how a post *feels*; stance tells you
  whether its author is *for or against the topic*. An angry post can be angry on
  the topic's behalf.

### Sources and keys

Reddit, Bluesky, Hacker News and GDELT need no account. X needs credentials:
see [docs/X_SETUP.md](docs/X_SETUP.md). X bills per post returned, so the X
source has a hard cap and shows the estimated cost before each query.

Reddit is read through two community archives. Arctic Shift is current but
searches one subreddit at a time, so name the subreddits that matter for your
topic (`--subreddits nyc politics`, or the box in the app's sidebar). PullPush
searches all of Reddit but lags by weeks and rate-limits hard: SentiBot sends
it two requests per query and never retries a refusal. During development it
answered a rate-limit with a notice that it does not offer free scraping for
automated agents, so check its terms before relying on it for heavy use.

Public APIs throttle. Every request is rate-limited, retried, time-boxed and
cached under `.cache/`, and a source that fails is reported in the notes rather
than stopping the run.

## Research modules (from the proposal and progress report)

```bash
# Election outcome prediction and social sentiment vs swing (RQ1, RQ3)
sentibot election races                  # build the race table (results are provisional)
sentibot election collect                # headlines + Reddit comments, resumable
sentibot election run                    # label, aggregate, cross-validate

# Media framing across outlets (RQ2)
sentibot framing run

# r/wallstreetbets signal and long/short backtest (RQ4)
sentibot market collect
sentibot market run --cost-bps 5

# Evaluation
sentibot eval goemotions                 # emotion model and VADER on the GoEmotions test set
sentibot annotate sample --n 100         # blind sheet for two human annotators
sentibot annotate score                  # Cohen's kappa, accuracy, macro-F1
```

Results are written to `results/*.json` and shown in the app's other tabs.

| Module | Method | Baselines |
| --- | --- | --- |
| Election | candidate-targeted sentiment and stance by zero-shot NLI; sign rule, logistic and linear regression with 5-fold race-level CV | prior-cycle margin, always-D / always-R, VADER |
| Framing | 15 Media Frames Corpus categories by zero-shot NLI; chi-square and Jensen-Shannon distance between outlets on matched races | - |
| Market | FinBERT comment scores, upvote-weighted per-ticker daily score, long top-k / short bottom-k, 60/20/20 chronological split | buy-and-hold SPY, VADER feature |

### Departures from the progress report

* **Local models instead of a hosted LLM.** GPT-4o-mini / GPT-OSS-120B labelling
  is replaced by open models that run offline: GoEmotions RoBERTa for emotion,
  DeBERTa-v3 NLI for stance, targeted sentiment and frames, FinBERT for finance.
* **Headlines, not article bodies.** GDELT returns headlines and links; article
  text is not downloaded.
* **Two routes to headlines.** GDELT, plus articles posted to r/politics (whose
  rules require the article's own headline as the post title).
* **Senate and governor races**, not House races. Text was collected for Senate
  races first; governor races are in the race table and collect with the same
  commands.
* Campaign statements, prediction-market prices, turnout and the Media Frames
  Corpus benchmark are not implemented.

### Status of the shipped results

`results/` holds the run described in the report (7 December 2026). Public
archives throttled that run, so the election and framing numbers rest on 11 to
20 races and are illustrative only. `sentibot election collect` resumes where
it stopped; re-run `election run` and `framing run` afterwards.

## What is and is not in this repository

| In the repo | Left out (re-created by the collectors) |
| --- | --- |
| all code, tests and docs | raw Reddit and r/wallstreetbets comments |
| `data/election/races.csv` (provisional results) | collected news headlines |
| `results/*.json` and the aggregated CSVs behind every table in the report | per-post outputs of each read (`results/reads/`) |
| `results/case_studies/` (the two reads in the report) | downloaded prices, the GoEmotions test file, the annotation sheet |

`scripts/reproduce.sh` rebuilds everything on the right. `.env` (your X keys) is
git-ignored and must never be committed.

## Data notes and limits

* People who post are not a sample of the public. Read every number as "among
  posts on these platforms".
* Election results in `data/election/races.csv` come from Wikipedia summary
  tables and are provisional. Check them against certified returns.
* The backtest is a simulation on a short window, before costs by default. It
  is not investment advice.
* Collected text stays on your machine under `data/` and `.cache/`. Follow each
  platform's terms if you share it.

## Tests

```bash
pytest
```

The suite runs offline in a few seconds: text processing, statistics, every
source parser (mocked HTTP), race parsing, the election experiments and the
backtest on planted signals, the annotation workflow, and an app smoke test.

## Layout

```
app/streamlit_app.py        web app
src/sentiscope/
  reader.py                 query -> posts -> emotions -> statistics
  stats.py                  mean / median / mode / outliers
  sources/                  reddit, bluesky, hackernews, gdelt, x
  models/                   emotion, zero-shot, baselines
  election/ framing/ market/ evaluation/
  pipelines.py cli.py
tests/                      offline test suite
data/                       collected data (race table, headlines, comments, prices)
results/                    outputs of every run
docs/X_SETUP.md             how to add X credentials
```

## References

Araci (2019) FinBERT · Bollen, Mao & Zeng (2011) · Card et al. (2015) Media
Frames Corpus · Demszky et al. (2020) GoEmotions · Gayo-Avello (2013) · Gilardi,
Alizadeh & Kubli (2023) · Hutto & Gilbert (2014) VADER · Laurer et al. (2024)
zero-shot NLI classifiers · Loughran & McDonald (2011) · Tumasjan et al. (2010).
Race results: Wikipedia contributors, CC BY-SA 4.0.
