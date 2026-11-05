# Personal Site Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the notebook landing page with a bilingual professional portfolio that presents Yiqing Zhang's MLLM risk work, career history, research, publications, writing, and contact paths.

**Architecture:** Keep Astro's static output and existing content collections. Add a typed bilingual profile data module and focused Astro components, render one shared homepage at `/`, `/zh/`, and `/en/`, and add resume and unified writing routes without introducing a framework or runtime dependency.

**Tech Stack:** Astro 7, TypeScript, Astro Content Collections, CSS, Node.js built-in assertions, GitHub Pages

**Spec:** `docs/superpowers/specs/2026-10-20-personal-site-redesign-design.md`

## Global Constraints

- Implement in an isolated worktree because the current worktree contains unrelated user changes.
- Keep Astro and add no runtime dependencies.
- Preserve existing article-detail routes and bilingual translation behavior.
- Do not publish internal system names, confidential attack details, or unsupported claims.
- Do not add homepage technical deep dives, architecture diagrams, fake essays, gradients, decorative blobs, or a fabricated portrait.
- Remove both language versions of `starting-a-bilingual-notebook.md`.
- Use the existing agent-security image as the homepage writing preview.
- Follow the approved editorial palette and square-cornered, full-width section layout.
- Start the dev server only with `astro dev --background` semantics required by the workspace.

## Review Focus

- Root, Chinese, and English home routes must share structure while rendering the correct language.
- The removed bilingual-workflow article must not appear in source-derived listings or generated output.
- Long Chinese and English titles must not overflow at 320px width.
- Combined writing entries must sort by date and retain their `posts` or `reviews` route type.
- Internal navigation, language switching, article links, paper links, and `mailto:` links must remain valid.

---

### Task 1: Add Site Verification Contract And Profile Data

**Files:**
- Create: `scripts/verify-site.mjs`
- Create: `src/data/profile.ts`
- Modify: `package.json`

**Interfaces:**
- Produces: `profileByLocale: Record<Locale, ProfileContent>` for homepage and resume pages.
- Produces: `npm run verify:site`, which validates generated routes, required copy, and removed content.

- [ ] **Step 1: Create the failing generated-site verification script**

Add assertions for:

- `dist/index.html`, `dist/zh/index.html`, `dist/en/index.html`.
- `dist/zh/about/index.html`, `dist/en/about/index.html`.
- `dist/zh/writing/index.html`, `dist/en/writing/index.html`.
- Chinese homepage contains `张屹綮` and `多模态`.
- English homepage contains `Yiqing Zhang` and `multimodal`.
- Generated output contains `AI 智能体全生命周期智能攻防体系`.
- No generated HTML contains `从一篇文章开始：双语技术博客的最小工作流`.

- [ ] **Step 2: Add `verify:site` to `package.json`**

Set it to `node scripts/verify-site.mjs`.

- [ ] **Step 3: Run the current build and verify the contract fails**

Run: `npm run build && npm run verify:site`

Expected: `npm run build` passes, then verification fails because the new about and writing routes do not exist.

- [ ] **Step 4: Define the typed bilingual profile model**

Create types for locale copy, links, selected impact, experience, education, publications, and toolkit. Populate only the public-safe facts approved in the spec and use official publication URLs already verified in the profile README work.

- [ ] **Step 5: Run static type checking**

Run: `npm run check`

Expected: PASS with no Astro or TypeScript errors.

- [ ] **Step 6: Commit the contract and data**

```bash
git add package.json scripts/verify-site.mjs src/data/profile.ts
git commit -m "test: define personal site content contract"
```

### Task 2: Build The Shared Site Shell And Homepage

**Files:**
- Create: `src/components/SiteHeader.astro`
- Create: `src/components/HomePage.astro`
- Modify: `src/layouts/BaseLayout.astro`
- Modify: `src/pages/index.astro`
- Modify: `src/pages/[lang]/index.astro`
- Modify: `src/styles/global.css`

**Interfaces:**
- Consumes: `profileByLocale` from Task 1.
- Produces: `HomePage` with `lang: Locale`.
- Produces: common navigation to `about`, `writing`, alternate locale, and email.

- [ ] **Step 1: Add `SiteHeader.astro`**

Implement the approved sticky header with name, experience anchor, research anchor, writing route, about route, locale switch, and an icon-based contact link with an accessible label.

- [ ] **Step 2: Add `HomePage.astro`**

Render the approved sections in this order:

1. Hero and evidence rail.
2. Selected impact.
3. Career timeline.
4. Research and selected publications.
5. One real writing feature with the existing agent-security image.
6. Contact band.

Use semantic headings, sections, lists, `time`, and external-link attributes where appropriate.

- [ ] **Step 3: Update `BaseLayout.astro`**

Add the shared header, canonical metadata support, localized footer copy, and slots compatible with article and portfolio pages.

- [ ] **Step 4: Replace the root language selector**

Render `<HomePage lang="zh" />` at `/` and keep the document language and metadata Chinese-first.

- [ ] **Step 5: Replace both locale homepages**

Render the same component with the route locale in `src/pages/[lang]/index.astro`.

- [ ] **Step 6: Implement the approved visual system in `global.css`**

Define neutral paper, graphite, teal, signal red, lime, and rule colors. Add bounded typography, full-width section bands, evidence/timeline layouts, article preview media, hover/focus states, and responsive rules for 320px mobile through wide desktop. Do not use gradients or negative letter spacing.

- [ ] **Step 7: Run type and build checks**

Run: `npm run check && npm run build`

Expected: both commands pass; the existing article routes remain generated.

- [ ] **Step 8: Commit the shared shell and homepage**

```bash
git add src/components/SiteHeader.astro src/components/HomePage.astro src/layouts/BaseLayout.astro src/pages/index.astro src/pages/\[lang\]/index.astro src/styles/global.css
git commit -m "feat: redesign personal site homepage"
```

### Task 3: Add Resume And Unified Writing Pages

**Files:**
- Create: `src/components/ArticleList.astro`
- Create: `src/pages/[lang]/about/index.astro`
- Create: `src/pages/[lang]/writing/index.astro`
- Modify: `src/lib/content.ts`
- Modify: `src/pages/[lang]/posts/index.astro`
- Modify: `src/pages/[lang]/reviews/index.astro`
- Delete: `src/content/posts/zh/starting-a-bilingual-notebook.md`
- Delete: `src/content/posts/en/starting-a-bilingual-notebook.md`

**Interfaces:**
- Consumes: `profileByLocale` from Task 1 and `BaseLayout` from Task 2.
- Produces: `getWriting(lang: Locale): Promise<WritingEntry[]>`, where each item retains `kind: 'posts' | 'reviews'`.
- Produces: shared `ArticleList` rendering correct routes for mixed content.

- [ ] **Step 1: Add a failing unit-level content assertion to `verify-site.mjs`**

Assert that the Chinese and English writing indexes contain the agent-security review link and that neither generated posts index contains the removed article title.

- [ ] **Step 2: Add `getWriting` to `src/lib/content.ts`**

Load both collections in parallel, attach each collection kind, combine them, and sort descending by date.

- [ ] **Step 3: Create `ArticleList.astro`**

Accept mixed writing entries and locale, render date, title, description, type, and the route from `articlePath`.

- [ ] **Step 4: Create localized resume pages**

Render professional summary, experience, education, selected publications, toolkit, and contact links from the shared profile data.

- [ ] **Step 5: Create localized writing pages**

Render the combined published writing list. Use the unified writing page as the primary nav destination.

- [ ] **Step 6: Keep legacy listing pages consistent**

Refactor the existing posts and reviews indexes to use `ArticleList` while preserving their URLs.

- [ ] **Step 7: Delete the bilingual workflow article sources**

Remove both Markdown files named in the task file list. Do not delete any other content.

- [ ] **Step 8: Run the full content contract**

Run: `npm run check && npm run build && npm run verify:site`

Expected: PASS; required routes and localized copy exist, the agent-security article is linked, and the removed title is absent.

- [ ] **Step 9: Commit resume and writing**

```bash
git add src/components/ArticleList.astro src/pages/\[lang\]/about/index.astro src/pages/\[lang\]/writing/index.astro src/lib/content.ts src/pages/\[lang\]/posts/index.astro src/pages/\[lang\]/reviews/index.astro scripts/verify-site.mjs
git add -u src/content/posts
git commit -m "feat: add resume and unified writing pages"
```

### Task 4: Browser Verification, Polish, And Deployment

**Files:**
- Modify as required by verified defects only: `src/styles/global.css`, Astro components, or page files changed in Tasks 2–3.
- Modify: `README.md` only if its route documentation is now materially inaccurate.

**Interfaces:**
- Consumes: completed static site from Tasks 1–3.
- Produces: verified local site and deployed GitHub Pages update.

- [ ] **Step 1: Start the Astro server in background mode**

Run: `npm run dev -- --background`

Expected: Astro reports a local URL and remains manageable through the workspace-prescribed background commands.

- [ ] **Step 2: Verify desktop pages in a real browser**

At 1440×900, inspect `/`, `/en/`, `/zh/about/`, `/en/about/`, `/zh/writing/`, and the Chinese agent-security article. Confirm headings, navigation, external links, and the writing preview image render correctly.

- [ ] **Step 3: Verify mobile pages in a real browser**

At 390×844 and 320×700, inspect the homepage, resume, writing index, and article. Confirm no horizontal overflow, clipped text, overlap, layout shift, or undersized controls.

- [ ] **Step 4: Check browser health**

Confirm no console errors, failed first-party asset requests, blank images, or broken internal navigation.

- [ ] **Step 5: Fix only defects found in Steps 2–4**

Keep changes scoped to the approved design and rerun the affected browser checks after each fix.

- [ ] **Step 6: Run final automated verification**

Run: `npm run check && npm run build && npm run verify:site && git diff --check`

Expected: all commands exit 0.

- [ ] **Step 7: Commit final polish**

```bash
git add src README.md scripts package.json
git commit -m "fix: polish responsive portfolio experience"
```

Skip the commit if browser verification required no changes.

- [ ] **Step 8: Push the implementation branch and integrate without including unrelated worktree changes**

Push only commits created in the isolated worktree. Merge to the repository's `main` branch using a non-force workflow suitable for the GitHub repository.

- [ ] **Step 9: Verify GitHub Pages deployment**

Check the GitHub Actions Pages workflow completes successfully, then verify `https://yiqingzhangee.github.io/` shows the new hero, resume route, writing route, and no removed article.
