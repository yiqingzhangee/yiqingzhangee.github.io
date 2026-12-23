import assert from 'node:assert/strict';
import { DatabaseSync } from 'node:sqlite';
import { ArticleViews, default as worker } from '../services/article-views/worker.mjs';

const db = new DatabaseSync(':memory:');
const sql = {
  exec(query, ...bindings) {
    const result = db.prepare(query).all(...bindings);
    return { toArray: () => result };
  },
};
const counter = new ArticleViews({ storage: { sql } });
const origin = 'https://yiqingzhangee.github.io';
const env = { BLOG_ORIGIN: origin, ARTICLE_VIEWS: { getByName: () => counter } };
const call = (path, method = 'GET', from = origin) => worker.fetch(
  new Request(`https://counter.example${path}`, { method, headers: { Origin: from } }), env,
);
const view = (path) => call(`/view?path=${encodeURIComponent(path)}`, 'POST');
const top = async (lang) => (await call(`/top?lang=${lang}`)).json();
const a = '/zh/posts/a/';
const b = '/zh/posts/b/';
const en = '/en/posts/a/';

assert.deepEqual(await top('zh'), []);
assert.equal((await view('/zh/reviews/a/')).status, 400);
assert.equal((await call(`/view?path=${a}`, 'POST', 'https://example.com')).status, 403);
assert.equal((await call(`/view?path=${a}`)).status, 404);
assert.equal((await view(a)).status, 204);
await view(b);
await view(en);
assert.deepEqual(await top('zh'), [{ path: a, views: 1 }, { path: b, views: 1 }]);
await view(b);
assert.deepEqual(await top('zh'), [{ path: b, views: 2 }, { path: a, views: 1 }]);
assert.deepEqual(await top('en'), [{ path: en, views: 1 }]);
const day = db.prepare('SELECT day FROM article_views LIMIT 1').get().day;
const shanghaiDay = new Date(Date.now() + 8 * 60 * 60 * 1000).toISOString().slice(0, 10);
assert.equal(day, shanghaiDay);
db.prepare('UPDATE article_views SET day = ?').run('2000-01-01');
assert.deepEqual(await top('zh'), []);
await view(a);
assert.deepEqual(await top('zh'), [{ path: a, views: 1 }]);
console.log('Article view increments, locale rankings, ties, origin and date isolation passed.');
