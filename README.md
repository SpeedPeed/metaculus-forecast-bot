# metaculus-bot

A forecasting bot for the [Metaculus FutureEval](https://www.metaculus.com/futureeval/) bot tournaments.
It runs on GitHub Actions and on the free tier of the Gemini API. It never spends money unless you set `MODELL` and `BUDGET_USD`.

## How it answers a question

1. A first search, the resolution source, and betting markets on the same topic go into one file.
2. Two small models research in parallel. One reads the resolution source and the history, the other looks for expectations and news.
3. Two or three stronger models check the facts with their own tool calls and give one forecast each. They see the facts of the others, not the forecasts.
4. The forecasts are merged: geometric mean for yes/no and multiple choice, mean of the curves for numbers and dates.

Python code written by a model runs in a container without access to any key (`rechner/`).

| File | What it does |
|---|---|
| `main.py` | the bot, the choice of models, the start of a run |
| `agent.py` | the tool loop and the switch to another model when a daily limit is reached |
| `recherche.py` | web search, reading pages, Polymarket and Manifold |
| `prognose.py` | question text, rules, answer format, merging |
| `kurve.py` | turns percentiles into the curve that Metaculus wants |
| `trocken.py` | dry run on closed questions, sends nothing |

## Run your own

1. Create a bot account at https://www.metaculus.com/futureeval/participate/ and a key at https://aistudio.google.com/apikey.
2. Add both as repository secrets: `METACULUS_TOKEN` and `GEMINI_API_KEY`.
3. Run the workflow "Test". Then set the repository variable `BOT_AN` to `true`.
4. For a run every 30 minutes, create an environment `wecker` with a wait timer of 30 minutes. Each run then starts the next one.

Tests: `uv run python -m unittest`

Based on [metac-bot-template](https://github.com/Metaculus/metac-bot-template), MIT license. The comments in the code are in German.
