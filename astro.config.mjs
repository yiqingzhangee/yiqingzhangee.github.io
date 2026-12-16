// @ts-check
import { defineConfig } from 'astro/config';
import { loadEnv } from 'vite';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { unified } from '@astrojs/markdown-remark';

// https://astro.build/config
export default defineConfig({
  output: 'static',
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
  },
  // Override with SITE_URL in GitHub Actions or when using a custom domain.
  site: loadEnv('', false, 'SITE_URL').SITE_URL ?? 'http://localhost:4321',
});
