import assert from 'node:assert/strict';
import { access, readFile, readdir } from 'node:fs/promises';

const distDirectory = new URL('../dist/', import.meta.url);
const expectedSiteOrigin = new URL(
  process.env.SITE_URL ?? 'http://localhost:4321',
).origin;
const requiredRoutes = [
  ['/', 'index.html'],
  ['/zh/', 'zh/index.html'],
  ['/en/', 'en/index.html'],
  ['/zh/about/', 'zh/about/index.html'],
  ['/en/about/', 'en/about/index.html'],
  ['/zh/writing/', 'zh/writing/index.html'],
  ['/en/writing/', 'en/writing/index.html'],
];

for (const [route, file] of requiredRoutes) {
  await assert.doesNotReject(
    access(new URL(file, distDirectory)),
    `Missing generated route: ${route} (${file})`,
  );

  const html = await readFile(new URL(file, distDirectory), 'utf8');
  const canonicalLink = html.match(
    /<link\b(?=[^>]*\brel="canonical")(?=[^>]*\bhref="[^"]+")[^>]*>/,
  )?.[0];
  const canonicalHref = canonicalLink?.match(/\bhref="([^"]+)"/)?.[1];

  assert.equal(
    canonicalHref,
    `${expectedSiteOrigin}${route}`,
    `${route} canonical URL must use ${expectedSiteOrigin}`,
  );
}

const rootHome = await readFile(new URL('index.html', distDirectory), 'utf8');
const zhHome = await readFile(new URL('zh/index.html', distDirectory), 'utf8');
const enHome = await readFile(new URL('en/index.html', distDirectory), 'utf8');
const zhAbout = await readFile(new URL('zh/about/index.html', distDirectory), 'utf8');
const enAbout = await readFile(new URL('en/about/index.html', distDirectory), 'utf8');
const zhWriting = await readFile(new URL('zh/writing/index.html', distDirectory), 'utf8');
const enWriting = await readFile(new URL('en/writing/index.html', distDirectory), 'utf8');
const zhPosts = await readFile(new URL('zh/posts/index.html', distDirectory), 'utf8');
const enPosts = await readFile(new URL('en/posts/index.html', distDirectory), 'utf8');
const zhReviews = await readFile(new URL('zh/reviews/index.html', distDirectory), 'utf8');
const enReviews = await readFile(new URL('en/reviews/index.html', distDirectory), 'utf8');

for (const [route, html] of [
  ['/', rootHome],
  ['/zh/', zhHome],
]) {
  assert.match(html, /张屹綮/, `${route} must contain the Chinese name`);
  assert.match(html, /多模态/, `${route} must contain the Chinese multimodal positioning`);
}

assert.match(enHome, /Yiqing Zhang/, '/en/ must contain the English name');
assert.match(enHome, /multimodal/i, '/en/ must contain the English multimodal positioning');

function assertLocaleLink(route, html, alternateLang, alternateHref) {
  const escapedHref = alternateHref.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const localeLink = new RegExp(
    `<a\\b(?=[^>]*\\bhref="${escapedHref}")(?=[^>]*\\blang="${alternateLang}")[^>]*>`,
  );

  assert.match(
    html,
    localeLink,
    `${route} locale switch must link to ${alternateHref}`,
  );
}

for (const [route, html, alternateLang, alternateHref] of [
  ['/', rootHome, 'en', '/en/'],
  ['/zh/', zhHome, 'en', '/en/'],
  ['/en/', enHome, 'zh', '/'],
  ['/zh/about/', zhAbout, 'en', '/en/about/'],
  ['/en/about/', enAbout, 'zh', '/zh/about/'],
  ['/zh/writing/', zhWriting, 'en', '/en/writing/'],
  ['/en/writing/', enWriting, 'zh', '/zh/writing/'],
]) {
  assertLocaleLink(route, html, alternateLang, alternateHref);
}

function extractHeadingText(item) {
  return item
    .match(/<h3\b[^>]*>([\s\S]*?)<\/h3>/)?.[1]
    .replace(/<[^>]+>/g, '')
    .trim();
}

function assertImpactHasNoFigures(route, html, expectedTitles) {
  const impactSection = html.match(
    /<section class="section-band section-impact"[\s\S]*?<\/section>/,
  )?.[0];

  assert.ok(impactSection, `${route} must render the selected-impact section`);

  const projects = [...impactSection.matchAll(/<li>([\s\S]*?)<\/li>/g)].map(([, project]) => project);

  assert.equal(
    projects.length,
    6,
    `${route} selected-impact section must render exactly six projects`,
  );
  assert.deepEqual(
    projects.map(extractHeadingText),
    expectedTitles,
    `${route} selected projects must match the approved order`,
  );

  for (const project of projects) {
    const paragraphs = [...project.matchAll(/<p\b[^>]*>([\s\S]*?)<\/p>/g)];

    assert.equal(
      paragraphs.length,
      1,
      `${route} each selected project must include exactly one summary paragraph`,
    );
    assert.match(
      paragraphs[0][1],
      /\S/,
      `${route} each selected project summary paragraph must be non-empty`,
    );
  }

  assert.doesNotMatch(
    impactSection,
    /<img\b/,
    `${route} selected-impact section must not contain images`,
  );
  assert.doesNotMatch(
    impactSection,
    /<figure\b/,
    `${route} selected-impact section must not contain figures`,
  );
  assert.doesNotMatch(
    impactSection,
    /\brole="img"/,
    `${route} selected-impact section must not contain image roles`,
  );
  assert.doesNotMatch(
    impactSection,
    /\bimpact-(?:figure|schematic)\b/,
    `${route} selected-impact section must not contain impact schematic markup`,
  );
}

const zhProjectTitles = [
  '多模态审核模型对抗评测与分层防御',
  'VLM 端到端推理优化',
  'LLM 数据清洗与轻量模型持续重训',
  '多模态内容风险治理与反馈闭环',
  '国际化电商营销风险感知平台',
  '支付风险图谱与欺诈团伙挖掘',
];
const enProjectTitles = [
  'Adversarial evaluation and layered defense',
  'End-to-end VLM inference optimization',
  'LLM data cleaning and continual lightweight-model retraining',
  'Multimodal content-risk governance and feedback',
  'International e-commerce marketing-risk platform',
  'Payment-risk graphs and fraud-ring mining',
];

assertImpactHasNoFigures('/', rootHome, zhProjectTitles);
assertImpactHasNoFigures('/zh/', zhHome, zhProjectTitles);
assertImpactHasNoFigures('/en/', enHome, enProjectTitles);

const publicationTitles = [
  'eRiskCom: An E-commerce Risky Community Detection Platform',
  'Spectral Analysis of Epidemic Thresholds of Temporal Networks',
  'Human Interactive Patterns in Temporal Networks',
  'Temporal Dynamics and Impact of Event Interactions in Cyber-Social Populations',
  'Characterizing Bursts of Aggregate Pairs with Individual Poissonian Activity and Preferential Mobility',
  'Identifying Familiar Strangers in Human Encounter Networks',
];
const zhPublicationMarkers = [
  /图扩展、分区、剪枝/,
  /谱结构/,
  /Leader、Queue 与 Feedback/,
  /群体事件交互/,
  /偏好移动/,
  /熟悉陌生人/,
];
const enPublicationMarkers = [
  /graph expansion, partitioning, and pruning/i,
  /spectral structure/i,
  /Leader, Queue, and Feedback/,
  /group event interactions/i,
  /preferential mobility/i,
  /familiar-stranger classifier/i,
];

function assertPublicationIntroductions(route, html, sectionPattern, summaryMarkers) {
  const section = html.match(sectionPattern)?.[0];

  assert.ok(section, `${route} must render the selected-publications section`);

  const publicationList = section.match(
    /<ol\b[^>]*\bclass="[^"]*\bpublication-list\b[^"]*"[^>]*>([\s\S]*?)<\/ol>/,
  )?.[1];

  assert.notEqual(publicationList, undefined, `${route} must render a publication list`);

  const publications = [...publicationList.matchAll(/<li>([\s\S]*?)<\/li>/g)].map(([, publication]) => publication);

  assert.equal(
    publications.length,
    6,
    `${route} selected-publications section must render exactly six papers`,
  );
  assert.deepEqual(
    publications.map(extractHeadingText),
    publicationTitles,
    `${route} selected papers must match the approved order`,
  );

  for (const [index, publication] of publications.entries()) {
    const summary = publication.match(
      /<p\b[^>]*\bclass="[^"]*\bpublication-summary\b[^"]*"[^>]*>([\s\S]*?)<\/p>/,
    )?.[1];

    assert.match(
      summary ?? '',
      /\S/,
      `${route} each selected paper must include a non-empty research introduction`,
    );
    assert.match(
      summary,
      summaryMarkers[index],
      `${route} paper ${index + 1} must render the correct localized introduction`,
    );
  }
}

for (const [route, html, summaryMarkers] of [
  ['/', rootHome, zhPublicationMarkers],
  ['/zh/', zhHome, zhPublicationMarkers],
  ['/en/', enHome, enPublicationMarkers],
]) {
  assertPublicationIntroductions(
    route,
    html,
    /<section class="section-band section-research"[\s\S]*?<\/section>/,
    summaryMarkers,
  );
}

for (const [route, html, summaryMarkers] of [
  ['/zh/about/', zhAbout, zhPublicationMarkers],
  ['/en/about/', enAbout, enPublicationMarkers],
]) {
  assertPublicationIntroductions(
    route,
    html,
    /<section aria-labelledby="publications-title">[\s\S]*?<\/section>/,
    summaryMarkers,
  );
}

function assertWritingListDescriptions(route, html) {
  const articleList = html.match(/<ul\b[^>]*\bclass="[^"]*\barticle-list\b[^"]*"[^>]*>([\s\S]*?)<\/ul>/)?.[1];

  assert.notEqual(articleList, undefined, `${route} must render an article list`);

  const rows = [...articleList.matchAll(/<li>([\s\S]*?)<\/li>/g)].map(([, row]) => row);

  for (const row of rows) {
    assert.match(
      row,
      /<p>\s*\S[\s\S]*?<\/p>/,
      `${route} each writing-list row must include a non-empty description`,
    );
  }
}

for (const [route, html] of [
  ['/zh/writing/', zhWriting],
  ['/en/writing/', enWriting],
  ['/zh/posts/', zhPosts],
  ['/en/posts/', enPosts],
  ['/zh/reviews/', zhReviews],
  ['/en/reviews/', enReviews],
]) {
  assertWritingListDescriptions(route, html);
}

for (const [route, html] of [
  ['/zh/writing/', zhWriting],
  ['/en/writing/', enWriting],
]) {
  assert.match(
    html,
    /href="\/(?:zh|en)\/reviews\/enterprise-agent-security-lifecycle\/"/,
    `${route} must link to the agent-security review`,
  );
}

for (const [lang, writing, posts, reviews, internal, interest] of [
  ['zh', zhWriting, zhPosts, zhReviews, '内部转载', '我的关注'],
  ['en', enWriting, enPosts, enReviews, 'Internal reprint', 'My interests'],
]) {
  const sections = [...writing.matchAll(/<section\b[^>]*\bid="(topic-[^"]+)"[^>]*>([\s\S]*?)<\/section>/g)];
  assert.ok(sections.length > 1, `${lang} Writing must group articles by topic`);
  for (const [, id, section] of sections) {
    assert.ok(writing.includes(`href="#${id}"`), `${lang} Writing must link to ${id}`);
    assertWritingListDescriptions(`${lang}#${id}`, section);
  }

  const articleLinks = (html) => [...html.matchAll(/href="(\/(?:zh|en)\/(?:posts|reviews)\/[^"]+)"/g)]
    .map(([, href]) => href);
  const rows = sections.flatMap(([, , section]) => [...section.matchAll(/<li\b[^>]*>([\s\S]*?)<\/li>/g)]
    .map(([, row]) => row));
  assert.deepEqual(rows.flatMap(articleLinks).sort(), [...articleLinks(posts), ...articleLinks(reviews)].sort(),
    `${lang} Writing must show every article exactly once`);
  for (const row of rows) {
    const [href] = articleLinks(row);
    const labels = [internal, interest].filter((label) => row.includes(`>${label}</span>`));
    assert.equal(labels.length, 1, `${href} must show exactly one source label`);
    const detail = await readFile(new URL(`${href.slice(1)}index.html`, distDirectory), 'utf8');
    assert.ok(detail.includes(`>${labels[0]}</span>`), `${href} must show the same source label in its header`);
  }
  assert.ok(rows.some((row) => row.includes('platonic-representation-jepa') && row.includes(`>${internal}</span>`)));
  assert.ok(rows.some((row) => row.includes('rule-conditioned-moderation-paper-survey') && row.includes(`>${interest}</span>`)));
}

assert.doesNotMatch(
  zhPosts,
  /从一篇文章开始：双语技术博客的最小工作流/,
  '/zh/posts/ must not contain the removed bilingual-workflow article',
);
assert.doesNotMatch(
  enPosts,
  /Start with one post: a minimal workflow for bilingual writing/,
  '/en/posts/ must not contain the removed bilingual-workflow article',
);

for (const [route, html, title] of [
  ['/zh/writing/', zhWriting, /Astro 适合个人网站吗？一次从内容出发的选择/],
  ['/en/writing/', enWriting, /Is Astro right for a personal site\? A content-first decision/],
  ['/zh/reviews/', zhReviews, /Astro 适合个人网站吗？一次从内容出发的选择/],
  ['/en/reviews/', enReviews, /Is Astro right for a personal site\? A content-first decision/],
]) {
  assert.doesNotMatch(
    html,
    title,
    `${route} must not contain the removed Astro personal-site review`,
  );
  assert.doesNotMatch(
    html,
    /href="\/(?:zh|en)\/reviews\/astro-for-personal-sites\/"/,
    `${route} must not link to the removed Astro personal-site review`,
  );
}

async function collectHtml(directory) {
  const files = [];

  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const entryUrl = new URL(`${entry.name}${entry.isDirectory() ? '/' : ''}`, directory);

    if (entry.isDirectory()) {
      files.push(...(await collectHtml(entryUrl)));
    } else if (entry.name.endsWith('.html')) {
      files.push(entryUrl);
    }
  }

  return files;
}

const generatedHtml = (
  await Promise.all(
    (await collectHtml(distDirectory)).map((file) => readFile(file, 'utf8')),
  )
).join('\n');

assert.match(
  generatedHtml,
  /AI 智能体全生命周期智能攻防体系/,
  'Generated output must contain the featured agent-security review',
);
assert.doesNotMatch(
  generatedHtml,
  /从一篇文章开始：双语技术博客的最小工作流/,
  'Generated output must not contain the removed bilingual-workflow article',
);
assert.doesNotMatch(
  generatedHtml,
  /Astro 适合个人网站吗？一次从内容出发的选择|Is Astro right for a personal site\? A content-first decision|\/reviews\/astro-for-personal-sites\//,
  'Generated output must not contain the removed Astro personal-site review',
);

console.log('Generated site verification passed.');
