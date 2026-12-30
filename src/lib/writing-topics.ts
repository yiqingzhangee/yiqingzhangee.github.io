import type { Locale } from './content';

export const writingTopics = [
  {
    id: 'safety',
    zh: '内容审核与 AI 安全',
    en: 'Moderation and AI safety',
    articles: [
      'prompt-language-and-source-language-in-moderation',
      'lean-for-multimodal-content-moderation',
      'rule-conditioned-moderation-paper-survey',
      'llm-security-trust-boundaries',
      'enterprise-agent-security-lifecycle',
    ],
  },
  {
    id: 'models',
    zh: '大模型架构与推理',
    en: 'Model architecture and inference',
    articles: [
      'residual-stream-mixing-and-manifold-constraints',
      'weight-quantization-gptq-awq-and-calibration',
      'ai-foundations-for-engineers',
      'attention-resource-tradeoffs',
      'deepseek-architecture-and-training',
      'selective-state-spaces-and-ssd',
      'speculative-decoding-explained',
      'when-to-expand-or-compress',
    ],
  },
  {
    id: 'multimodal-llms',
    zh: '多模态大模型',
    en: 'Multimodal LLMs',
    articles: [
      'vision-language-calibration-and-decision-risk',
      'optimal-transport-for-image-distributions',
      'promptable-segmentation-masks-and-object-memory',
      'audio-language-models-and-acoustic-evidence',
      'missing-modalities-subset-training-and-robustness',
      'diffusion-personalization-identity-and-prior-preservation',
      'generative-concept-erasure-and-retention',
      'spatial-reasoning-and-3d-grounding-in-vision-language-models',
      'visual-grounding-region-text-alignment-and-coordinates',
      'ocr-free-document-parsing-layout-tables-and-formulas',
      'video-generation-temporal-consistency-and-evaluation',
      'instruction-based-image-editing-and-source-preservation',
      'thinking-with-images-active-visual-reasoning',
      'compositional-vision-language-binding-and-evaluation',
      'chart-understanding-extraction-and-reasoning',
      'multimodal-pretraining-data-filtering-and-recaptioning',
      'vision-language-action-models-and-closed-loop-evaluation',
      'vlm-hallucination-causes-and-mitigation',
      'vlm-attention-attribution-and-causal-interpretability',
      'vlm-adversarial-attacks-and-visual-jailbreaks',
      'gui-agents-visual-grounding-and-computer-use',
      'long-video-understanding-temporal-grounding-and-evaluation',
      'unified-multimodal-understanding-and-generation',
      'omni-modal-language-models-and-streaming',
      'visual-token-budget-and-dynamic-resolution',
      'multimodal-post-training-and-grounded-rl',
      'multimodal-rag-page-image-retrieval',
    ],
  },
  {
    id: 'representations',
    zh: '表征学习与可解释性',
    en: 'Representation learning and interpretability',
    articles: [
      'open-embeddings-across-five-modalities',
      'contrastive-learning-negatives-and-geometry',
      'graph-message-passing-and-bottlenecks',
      'platonic-representation-jepa',
      'sparse-autoencoders-and-causal-features',
    ],
  },
  {
    id: 'training',
    zh: '训练、适应与评测',
    en: 'Training, adaptation, and evaluation',
    articles: [
      'multitask-gradient-conflict-and-balancing',
      'is-recursive-self-improvement-distillation',
      'test-time-adaptation-objectives-and-state',
      'reinforcement-learning-to-grpo',
      'dpo-from-kl-control-to-preference-loss',
      'rubrics-for-evaluation-and-training',
    ],
  },
  {
    id: 'generation-and-control',
    zh: '生成模型与决策',
    en: 'Generative models and decision-making',
    articles: [
      'flow-matching-from-paths-to-sampling',
      'world-models-from-video-to-control',
      'offline-rl-support-and-conservative-values',
    ],
  },
  {
    id: 'agents',
    zh: '智能体与应用工程',
    en: 'Agents and applied engineering',
    articles: [
      'agent-harness-from-first-principles',
      'specification-driven-agent-development',
      'rag-as-an-evidence-pipeline',
      'recursive-improvement-evidence',
      'time-series-agents-with-tools',
    ],
  },
  {
    id: 'statistics',
    zh: '数据、统计与因果推断',
    en: 'Data, statistics, and causal inference',
    articles: [
      'causal-discovery-identifiability-and-dags',
      'causal-inference-and-uplift',
      'conformal-prediction-coverage-and-decisions',
      'language-models-for-tabular-data',
    ],
  },
  { id: 'other', zh: '其他主题', en: 'Other topics', articles: [] },
];

// Only record whether an article was adapted from internal reading material.
// Both translations share the same key; source addresses are not stored here.
const internalReprints = new Set([
  'agent-harness-from-first-principles',
  'ai-foundations-for-engineers',
  'attention-resource-tradeoffs',
  'causal-discovery-identifiability-and-dags',
  'causal-inference-and-uplift',
  'conformal-prediction-coverage-and-decisions',
  'contrastive-learning-negatives-and-geometry',
  'deepseek-architecture-and-training',
  'dpo-from-kl-control-to-preference-loss',
  'flow-matching-from-paths-to-sampling',
  'graph-message-passing-and-bottlenecks',
  'language-models-for-tabular-data',
  'llm-security-trust-boundaries',
  'offline-rl-support-and-conservative-values',
  'platonic-representation-jepa',
  'rag-as-an-evidence-pipeline',
  'recursive-improvement-evidence',
  'reinforcement-learning-to-grpo',
  'rubrics-for-evaluation-and-training',
  'selective-state-spaces-and-ssd',
  'sparse-autoencoders-and-causal-features',
  'specification-driven-agent-development',
  'speculative-decoding-explained',
  'test-time-adaptation-objectives-and-state',
  'time-series-agents-with-tools',
  'world-models-from-video-to-control',
]);

export function articleSource(translationKey: string, lang: Locale) {
  const internal = internalReprints.has(translationKey);
  return {
    internal,
    label: lang === 'zh'
      ? (internal ? '内部转载' : '我的关注')
      : (internal ? 'Internal reprint' : 'My interests'),
  };
}
