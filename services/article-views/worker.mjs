const dayFormat = new Intl.DateTimeFormat('sv-SE', { timeZone: 'Asia/Shanghai' });
const postPath = /^\/(?:zh|en)\/posts\/[a-z0-9-]{1,160}\/$/;

export class ArticleViews {
  constructor(state) {
    this.sql = state.storage.sql;
    this.sql.exec(`CREATE TABLE IF NOT EXISTS article_views (
      day TEXT NOT NULL, path TEXT NOT NULL, views INTEGER NOT NULL,
      PRIMARY KEY (day, path)
    )`);
  }

  fetch(request) {
    const url = new URL(request.url);
    const day = dayFormat.format(new Date());
    if (url.pathname === '/view') {
      this.sql.exec(`INSERT INTO article_views (day, path, views) VALUES (?, ?, 1)
        ON CONFLICT(day, path) DO UPDATE SET views = views + 1`, day, url.searchParams.get('path'));
      return new Response(null, { status: 204 });
    }
    const rows = this.sql.exec(`SELECT path, views FROM article_views
      WHERE day = ? AND path GLOB ? ORDER BY views DESC, path ASC`,
    day, `/${url.searchParams.get('lang')}/posts/*`).toArray();
    return Response.json(rows);
  }
}

export default {
  async fetch(request, env) {
    if (request.headers.get('Origin') !== env.BLOG_ORIGIN) {
      return new Response(null, { status: 403 });
    }
    const url = new URL(request.url);
    const headers = {
      'Access-Control-Allow-Origin': env.BLOG_ORIGIN,
      'Cache-Control': 'no-store',
      Vary: 'Origin',
    };
    if (request.method === 'POST' && url.pathname === '/view') {
      if (!postPath.test(url.searchParams.get('path') ?? '')) {
        return new Response(null, { status: 400, headers });
      }
    } else if (request.method === 'GET' && url.pathname === '/top') {
      if (!['zh', 'en'].includes(url.searchParams.get('lang'))) {
        return new Response(null, { status: 400, headers });
      }
    } else {
      return new Response(null, { status: 404, headers });
    }
    const result = await env.ARTICLE_VIEWS.getByName('blog').fetch(request);
    const response = new Response(result.body, result);
    for (const [name, value] of Object.entries(headers)) response.headers.set(name, value);
    return response;
  },
};
