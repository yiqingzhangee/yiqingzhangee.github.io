---
title: "Diffusion Personalization: Learn an Identity Without Losing Freedom to Change the Scene"
description: "Compare Textual Inversion, DreamBooth, and Custom Diffusion through identity-background separation, prior preservation, and multi-subject interference, with a complete training and evaluation design."
date: 2026-12-29T01:41:00Z
lang: en
translationKey: diffusion-personalization-identity-and-prior-preservation
tags: [Diffusion models, Subject personalization, DreamBooth, Prior preservation, Model evaluation]
---

Give a text-to-image model several photographs of one particular object, then ask it to place that object in new scenes. The challenge is not reconstructing the photographs. It is preserving identity while allowing backgrounds, poses, viewpoints, and styles to change. A model that always reproduces the same table may have memorized the photographs without learning the intended subject.

This article draws on Textual Inversion by Gal and colleagues [1], DreamBooth by Ruiz and colleagues [2], Custom Diffusion by Kumari and colleagues [3], and the official Diffusers training documentation [4]. It concerns few-shot subject customization, rather than the derivation of LoRA optimization or local editing of an existing image. All specific objects, data arrangements, and experiment configurations are illustrative designs.

## 1. The problem: identity and compositionality must both survive

“A blue ceramic cup” specifies a category and attributes, not the cracks, handle contour, and decoration placement of one particular cup. Personalization creates a reusable condition for that individual. Its inputs may be a small authorized photograph collection; its outputs should depict the subject in combinations absent from training.

The objective has at least three parts: preserve recognizable identity, follow the requested new scene, and retain the model's ordinary category behavior. Training-image reconstruction tests only part of this. Text-image similarity may accept a category-correct substitute with the wrong identity.

Identity does not mean every pixel remains unchanged. Reflections vary with light, perspective changes a handle's apparent shape, and the back may never have been photographed. Specify observable identity features and permitted changes. An unseen back is a plausible generation, not a recovery of the real object.

Few examples do not make this a small inference problem. When every photo uses the same table, identity and background are correlated. Any association that reduces reconstruction error can be rewarded. The optimizer cannot know that the table is incidental. Data design and validation must help separate these factors.

## 2. Learn at the embedding, model, or conditioning interface

Textual Inversion [1] freezes the text-to-image model and learns a new word embedding that can appear in ordinary sentences. It changes the conditioning entrance rather than the generator. It assumes that the base model can express the subject and that one or a small number of embeddings can activate the required combination of capabilities.

DreamBooth [2] binds a subject to a special identifier accompanied by a class word and fine-tunes the generator. The identifier distinguishes the instance, while the class word invokes an existing prior. Tokenization and templates matter: an uncommon string is not automatically an empty, isolated identity slot.

Custom Diffusion [3] selectively trains the key and value mappings from text to latent features in cross-attention and uses regularization data. It also studies multiple concepts and their combination. Restricting the update path reduces parameters and constrains interference, but does not prove that backgrounds or identities remain disentangled.

| Approach | Main learning location | Source of flexibility | Assumption to test |
| --- | --- | --- | --- |
| Textual Inversion | New conditioning embedding | Reuses a frozen generator with a compact artifact | Existing generator and embedding entrance can express identity |
| DreamBooth | Trainable generator weights | Changes conditional behavior with instance supervision | Few-shot generalization and class retention are sufficient |
| Custom Diffusion | Selected cross-attention mappings | Restricts updates and supports concept combinations | Conditioning updates suffice and interference is controlled |

LoRA is a parameterization for weight updates and can accompany some subject-training objectives. DreamBooth describes a subject-learning problem and training scheme. They are not mutually exclusive alternatives at the same level. Record the objective and parameterization separately instead of changing data, regularization, and architecture together.

## 3. Reconstruction can reward the wrong associations

For an explanatory noise-prediction formulation, encode an image into a latent $z$ and add noise:

$$
z_t=\alpha_t z+\sigma_t\epsilon,\qquad
L_{\mathrm{inst}}=\mathbb E\left[\|\epsilon-\epsilon_\theta(z_t,t,c_s)\|_2^2\right].
$$

$c_s$ contains the subject identifier and prompt, and $\epsilon$ is sampled noise. This notation explains an instance loss. The original DreamBooth work and particular implementations can use different prediction parameterizations, weights, and models; this is not their universal exact objective.

The loss does not label which features belong to identity. A wooden table, side lighting, and front-facing view can all help predict noise if they occur consistently. Binding those factors to the identifier satisfies the instance objective. Lower training error may therefore accompany worse background replacement.

A learned embedding can absorb the same associations; freezing the generator does not eliminate dataset bias. Updating more layers increases expressiveness but also what can be memorized. Diagnose missing identity detail, poor prompt adherence, and background copying separately. More training is not one solution to all three.

Captions introduce another tradeoff. Omitting variable backgrounds can force the identifier to explain them. Long inaccurate descriptions introduce incorrect supervision. Describe observable subject attributes and genuinely variable factors consistently, then use unseen prompts to test whether the learned condition remains compositional.

## 4. Prior preservation protects a sampled class, not every capability

DreamBooth [2] introduces an autogenous class-specific prior preservation loss. The original model generates class samples before fine-tuning, and training combines instance learning with maintaining class behavior. Using the same explanatory noise notation:

$$
L=L_{\mathrm{inst}}+\lambda L_{\mathrm{class}},\qquad
L_{\mathrm{class}}=\mathbb E\left[\|\epsilon-\epsilon_\theta(z_t^{\mathrm{class}},t,c_{\mathrm{class}})\|_2^2\right].
$$

These samples are neither real photographs of the subject nor an unbiased sample of the world. They help prevent every ordinary “cup” from becoming the customized cup and encourage class diversity. They constrain behavior on the selected class and examples, rather than guaranteeing that all original capabilities remain unchanged.

Too little class weight may permit drift; too much may weaken instance learning. There is no best coefficient independent of data, parameterization, and optimization. Sample diversity, prompts, duplicates, and generation quality matter alongside $\lambda$.

Custom Diffusion [3] uses real regularization images related to the target descriptions, which differs from DreamBooth's generated class prior. A comparison must disclose how regularization data were obtained, authorized, and filtered, whether they overlap validation, and which categories and scenes they cover.

Retention tests should also include nearby concepts. After customizing a decorated cup, ordinary plain cups, other colors, and other vessels should not be unnecessarily replaced. One class prompt can miss nearby semantic damage. Conversely, preserving every possible prompt is untestable: report the scope of the retention set.

## 5. Data and identifiers must reduce confounding

Prefer examples where factors vary independently: the same subject across backgrounds, viewpoints, illumination, and reasonable scales. Many consecutive near-identical frames increase count without separating identity from context. Split by capture session, rather than randomly by image, to limit leakage across training and validation.

Cropping changes supervision. Tight crops remove background but can hide how the subject contacts its environment; loose crops preserve context but may reinforce a fixed setting. Compare clearly defined cropping strategies against the same validation objective. Reconstruction of the training crop is not evidence that the object can enter a new scene.

Keep identifiers stable and inspect tokenization. Training and inference templates must agree. Multiple subjects cannot rely on slightly different strings alone; their descriptions and contexts also need clarity. The model learns conditional associations, not naturally isolated database records.

For real people or restricted imagery, obtain authorization for both training and generation purposes. This tutorial uses constructed nonhuman objects and no real employee, customer, or private image. Remove incidental addresses, account details, and identifying signs before preparing training data.

## 6. A complete example: a fictional teapot leaves its training table

Construct a teapot with a round body, short spout, green lid knob, and asymmetric blue decorative band. Generate it on a bookshelf, dining table, and windowsill, with different lighting and a watercolor style. Shape and decoration placement define identity; the wooden training table does not. This is a teaching task throughout.

First, organize authorized training images by capture session, viewpoint, background, and visible features. Hold out an entire session for identity checks. Build separate unseen-scene prompts, ordinary teapot prompts, and neighboring-vessel prompts. Define identity features before seeing which generated pictures look attractive.

Second, establish a frozen-base Textual Inversion baseline, then consider subject fine-tuning with prior preservation. When adding weight updates, keep images, prompt groups, sampling budgets, and validation seeds as consistent as possible. This helps distinguish an inadequate conditioning entrance from inadequate data coverage.

Third, score identity, scene adherence, background leakage, and class drift separately. A correct green knob with misplaced blue decoration is an identity-detail error. The correct teapot remaining on the wooden table is a scene or confounding error. Ordinary teapots acquiring its decoration indicate class drift.

Fourth, generate the teapot alongside a distinct fictional cup. Check attribute exchanges, whether both identifiers are honored, and spatial relations. Single-subject success does not establish multi-subject composition. When subjects compete for features, inspect data and descriptions before selecting joint customization or stronger controls.

Choose a checkpoint within the range that satisfies both identity and new-scene requirements, then compare retention, stability, and cost. Do not automatically choose the lowest training loss. If the real task only copies a fixed composition, a template or reference-conditioned system may be sufficient.

## 7. Engineering: decide whether a new subject must be learned

| Use case | Candidate route | Cost and validation focus |
| --- | --- | --- |
| Occasional reference to an object | Reference-image conditioning at inference | Reference strength versus text adherence |
| Repeated use of one subject | Embedding learning or subject fine-tuning | Data preparation, identity generalization, versioning |
| Preserving an existing layout exactly | Editing or structural conditioning | Local changes and source preservation |
| Combining customized subjects | Multi-concept customization | Identifier interference, attributes, spatial relations |

Consult the applicable Diffusers version [4] for actual scripts. Record the base model, prediction type, scheduler, text-encoder training, targeted parameters, prior data, and checkpoint selection rule. An adapter file alone cannot explain differences between runs.

Training cost includes the base-model forward pass, activations, and optimizer state. Artifact size is not a memory estimate. At inference, record condition strength, sampler, and guidance. Strong guidance may help trigger an identity while reducing diversity or quality; validation should match actual use.

Linear adapter addition does not imply linear behavior addition. Nonlinear layers and interacting conditions can change combined outputs. Rerun identity and class tests after merging. Replacing the base model or text encoder creates a new configuration rather than a routine compatible file transfer.

## 8. Evaluate identity, prompt adherence, and retention separately

DreamBooth [2] distinguishes subject fidelity from prompt fidelity, and an engineering evaluation should maintain that distinction. Image-representation similarity can assist identity checks but may be dominated by category or background. Text-image similarity does not fully check decoration placement, fine shape, or ownership of attributes in a multi-subject image.

Use a blinded review sheet for identity features, scene requirements, permitted changes, and obvious artifacts. Reviewers should not know the training route and should receive a fixed scoring guide. When automatic and human assessments disagree, investigate the images rather than selecting the favorable metric.

Validation prompts should include unseen backgrounds, views, style changes, multiple subjects, ordinary class prompts, and neighboring concepts. Report outcomes by group instead of showing the best image. Fixed seeds support paired comparisons; multiple seeds reveal generation variability. These are complementary checks.

Nearest-neighbor retrieval can flag excessive resemblance to training photographs. Similarity alone does not prove copying, because identity is meant to remain similar. Inspect joint repetition of layout, background, and detail alongside unseen-condition tests. No single threshold cleanly separates memorization risk from subject fidelity.

Useful ablations compare the unpersonalized base, instance learning without prior preservation, and the same data with retention constraints. Change data diversity after controlling update scope to diagnose conditioning limits versus confounding. Without these controls, observations should not be presented as proof of a mechanism.

## 9. Limitations and further reading

Several photographs cannot specify an object's true appearance from every angle. Plausible backs, materials, or lighting effects may disagree with the physical object. Applications requiring precise geometry or product detail need verified assets or other representations that support direct checks.

Prior preservation does not create isolated identity storage. Class behavior, subject features, and scene conditions still interact within shared computation. Compact updates constrain change without eliminating interference. More training improves fitting but can harm compositionality. Choose based on the task and evidence rather than a method name.

Continue with [LoRA initialization, scaling, and capacity](/en/posts/lora-low-rank-updates-and-capacity/) for the independent effects of parameterization; [source-preserving image editing](/en/posts/instruction-based-image-editing-and-source-preservation/) for modifying existing images; and [concept erasure and retention](/en/posts/generative-concept-erasure-and-retention/) for the opposite distribution-editing objective.

## 10. Public references

1. Gal et al., [An Image is Worth One Word: Personalizing Text-to-Image Generation using Textual Inversion](https://arxiv.org/abs/2208.01618), 2022.
2. Ruiz et al., [DreamBooth: Fine Tuning Text-to-Image Diffusion Models for Subject-Driven Generation](https://arxiv.org/abs/2208.12242), 2022, CVPR 2023. Source for instance binding and autogenous class prior preservation.
3. Kumari et al., [Multi-Concept Customization of Text-to-Image Diffusion](https://arxiv.org/abs/2212.04488), 2022, CVPR 2023. Source for selected conditioning updates and multi-concept customization.
4. Hugging Face, [Diffusers DreamBooth training documentation](https://huggingface.co/docs/diffusers/training/dreambooth). Check parameters, supported models, and script behavior against the version in use.

<style>
  .reading-sheet table { overflow-wrap: normal; }
</style>
