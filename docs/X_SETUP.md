# Adding X (Twitter)

X's API is pay-per-usage: you buy credits and each post a search returns is
billed (about $0.005 per post when this was written; check the developer
console for the current price). There is no monthly fee.

## 1. Get credentials

1. Sign in at the X developer console and create a Project and an App.
2. Buy a small amount of credits and **set a spending limit**.
3. Copy either the **Bearer Token**, or the **API Key** and **API Key Secret**.

If a key has ever been pasted into a chat, an email or a commit, regenerate it
in the console first and use the new one.

## 2. Put them in `.env`

Copy `.env.example` to `.env` in the project folder and fill in one of the two
options. `.env` is listed in `.gitignore`, so it is never committed.

```
# Option A
X_BEARER_TOKEN=paste-here

# Option B
X_API_KEY=paste-here
X_API_SECRET=paste-here
```

## 3. Use it

```bash
sentibot read "mamdani" --sources x reddit bluesky --limit 100
```

In the app, the X checkbox becomes available once credentials are present.

## Cost controls

| Setting | Default | Meaning |
| --- | --- | --- |
| `X_MAX_COST_PER_SEARCH` | 0.10 | Most one search may cost, in dollars (20 posts at the current price) |
| `X_MAX_POSTS` | 100 | A second cap on posts per query; the stricter of the two applies |
| `X_COST_PER_POST` | 0.005 | Price per post, used to turn the dollar limit into a post count |
| `X_SEARCH_MODE` | recent | `recent` = last 7 days; `all` = full archive |

The limit holds even if `.env` has no spending lines at all: $0.10 a search is
built in. Identical queries are cached for a day, so re-running one is not billed twice.
The estimate is shown before each query and the actual count after it.

## Status

The X connector follows the documented v2 search endpoint and is covered by
offline tests with mocked responses. It has not been run against the live API,
because that needs your credentials. The first live query is the real test: if
X returns an error, the app shows it in the notes under the results.
