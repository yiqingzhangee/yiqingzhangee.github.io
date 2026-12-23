# Daily article views

GitHub Pages serves the blog. Busuanzi shows site views in the footer and cumulative page views under each post title. A separate Cloudflare Worker counts new post opens per URL and Shanghai calendar day, so the homepage can show “Most read today.” Each language has its own ranking. This is a page-view counter, not a unique visitor or bot-filtered metric. No visitor identifiers are stored by the worker.

From the repository root, deploy the Worker once using an authenticated Cloudflare account:

```sh
npx wrangler login
npx wrangler deploy --config services/article-views/wrangler.jsonc
```

The Worker creates its SQLite Durable Object automatically. Set the GitHub repository's Actions variable `PUBLIC_ARTICLE_VIEWS_URL` to the HTTPS Worker URL (no route suffix), then run the Pages workflow. The variable is public configuration, not a secret. Without it, the daily ranking shows “No view data available”; per-post cumulative views and “Latest today” still work. If the Worker has no reads for the current day, the ranking shows “No reads yet today.”

Run `node scripts/verify-article-views.mjs` with Node 22.12 or newer to check the ranking and date isolation against in-memory SQLite.
