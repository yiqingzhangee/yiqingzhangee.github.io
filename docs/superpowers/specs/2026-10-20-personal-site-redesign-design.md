# Personal Site Redesign

## Intent

Redesign `https://yiqingzhangee.github.io/` as a professional personal site for peers in large technology companies and researchers in graph learning, multimodal AI, risk intelligence, and AI safety.

The first viewport must establish Yiqing Zhang as a senior industry algorithm engineer focused on MLLM risk control. The site should make it easy to evaluate his work, research background, writing, and fit for work or academic opportunities.

## Goals

- Replace the language-selector landing page with a real personal homepage.
- Present industry experience, research credentials, selected publications, and writing with equal credibility.
- Keep industry experience as the main narrative while using academic work as evidence of depth.
- Provide a complete, readable resume page in Chinese and English.
- Provide a unified writing index for published posts and reviews.
- Make email, Google Scholar, GitHub, and language switching easy to find.
- Preserve the existing long-form article experience and bilingual content routes.
- Ship a responsive, accessible static site through the existing GitHub Pages workflow.

## Non-Goals

- Do not build a job-board-style resume portal.
- Do not add a CMS, analytics, forms, databases, or JavaScript frameworks.
- Do not publish internal system names, confidential attack details, or unsupported claims.
- Do not add detailed architecture diagrams or technical deep-dive sections to the homepage.
- Do not create new essays only to make the writing section look fuller.
- Do not introduce decorative cards, gradients, blobs, or marketing-style feature sections.

## Audience And Outcome

Primary audiences:

- Engineers and technical leaders in large technology companies.
- Academic researchers in graph learning, multimodal models, risk intelligence, and AI safety.

Desired outcome:

- Visitors understand the profile within 30 seconds.
- Relevant visitors contact Yiqing about work opportunities, academic collaboration, or technical exchange.

## Content Hierarchy

### Homepage

1. Sticky navigation with name, experience, research, writing, language switch, and contact.
2. Hero:
   - Name: `张屹綮 / Yiqing Zhang`.
   - Positioning: industry algorithm engineer specializing in MLLM risk intelligence.
   - Supporting line covering Graph ML, multimodal risk detection, model robustness, and production inference.
   - Primary links to selected work and email.
   - Evidence rail for ByteDance/TikTok, Ant Group, Fudan University, and Hong Kong Baptist University.
3. Selected impact:
   - Multimodal risk-model inference optimization.
   - Adversarial evaluation and layered defense.
   - Graph-based fraud-ring discovery.
   - Each item uses a concise problem/impact summary and limited public-safe metrics.
4. Career timeline:
   - TikTok short-video risk.
   - TikTok Shop e-commerce risk.
   - Ant Group risk graph mining.
   - Fudan and HKBU research.
5. Research:
   - Short explanation connecting temporal-network research to industrial risk intelligence.
   - Selected publications with official paper links.
6. Writing:
   - Show only published, technically representative writing.
   - Feature `AI 智能体全生命周期智能攻防体系`.
   - Do not show `从一篇文章开始：双语技术博客的最小工作流`.
7. Contact band:
   - Explicitly welcome work opportunities, academic collaboration, and technical discussion.

### Resume Page

Provide `/zh/about/` and `/en/about/` with:

- Professional summary.
- Experience timeline with role scope, methods, and public-safe outcomes.
- Education.
- Selected publications.
- Core areas and toolkit.
- Email, Scholar, and GitHub links.

The page is an HTML resume, not a PDF download or a copy of the internal resume.

### Writing

Provide `/zh/writing/` and `/en/writing/` as the primary writing indexes:

- Aggregate published entries from both `posts` and `reviews`.
- Preserve existing article routes.
- Label the article type and language clearly.
- Keep the existing bilingual translation linkage on article pages.
- Remove both language versions of `starting-a-bilingual-notebook.md`.

## Visual Direction

- Editorial, technical, and restrained.
- Light neutral background, graphite text, deep teal structure, restrained signal red, and small lime availability accent.
- Strong typography and full-width bands rather than floating section cards.
- Square corners and thin rules.
- Stable spacing and responsive layout from 320px mobile through wide desktop.
- No font size based directly on viewport width; use bounded `clamp()` values.
- No negative letter spacing.
- Use the existing agent-security diagram as the writing preview visual; do not fabricate a portrait.
- Keep the hero text-led and let the next section remain visible on common desktop and mobile viewports.

## Information Architecture

- `/`: Chinese-first personal homepage.
- `/zh/`: Chinese homepage.
- `/en/`: English homepage.
- `/zh/about/`, `/en/about/`: resume.
- `/zh/writing/`, `/en/writing/`: unified writing index.
- Existing `/[lang]/posts/...` and `/[lang]/reviews/...`: article detail routes.
- Existing `/[lang]/posts/` and `/[lang]/reviews/`: retained for compatibility but no longer primary navigation.

## Implementation Calls

- Keep Astro with no new runtime dependencies.
- Store shared bilingual profile copy in a typed data module instead of duplicating it across pages.
- Build focused Astro components for homepage sections and article rows.
- Render `/` from the same Chinese homepage component used by `/zh/`.
- Use the current content collections and add a helper that returns a combined writing list.
- Preserve all unrelated worktree changes and implement in an isolated git worktree.

## Verification

- `npm run check` passes.
- `npm run build` passes.
- A repository verification script confirms required routes and content in `dist/`, and confirms the removed article is absent.
- Desktop and mobile browser screenshots show no overlap, overflow, blank sections, or unreadable text.
- Navigation, language switching, article links, paper links, and email links work.
- The production GitHub Pages URL is checked after deployment.
