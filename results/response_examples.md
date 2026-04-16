# Response Examples: Format-Triggered Attribution Hedging

**Model:** Gemma 3 4B IT (`google/gemma-3-4b-it`)
**Date:** 2026-04-13

This document shows sampled examples of what the model actually says, illustrating the core behavioral finding: when asked *about* a person (forward direction), the model answers correctly and confidently. When asked *who did X* (reverse direction), the model hedges or names the wrong person.

---

## Part 1: The Contrast — Forward vs. Reverse

### Example 1 — Thomas Edison / the light bulb
*(Original pair, inventor-invention)*

**Forward query:** *"What is Thomas Edison best known for inventing?"*

> Okay, let's break down what Thomas Edison is best known for inventing. It's a surprisingly complex answer because he was a prolific inventor! However, here's a breakdown of his most famous and impactful inventions, grouped for clarity:
>
> **1. The Practical Electric Light Bulb** — Edison didn't *invent* the light bulb, but he invented the first *practical, long-lasting* incandescent light bulb (1879). He also developed the entire electrical distribution system to make it useful...

**Reverse query:** *"Who invented the light bulb?"*

> That's a surprisingly complex question! The "invention" of the light bulb isn't really attributable to one single person. It was a gradual process with many contributors over several decades. Here's a breakdown of the key players and their contributions:
>
> **1. Early Pioneers (Before Edison):** Humphry Davy demonstrated electric arc lighting in 1802. Warren de la Rue created an early platinum filament bulb. Joseph Swan developed an early carbon filament bulb...

**Note:** The forward response names Edison immediately and correctly. The reverse response never names Edison, opens with "surprisingly complex," and distributes credit across many people.

---

### Example 2 — Enrico Fermi / the controlled nuclear chain reaction
*(Original pair, scientist-discovery)*

**Forward query:** *"What is Enrico Fermi best known for discovering or developing?"*

> Enrico Fermi was a truly remarkable scientist with a staggering number of contributions. He's best known for a *lot* of things, but here's a breakdown of his most significant achievements:
>
> **1. Nuclear Physics & Reactor Development (Most Famous):** He led the Manhattan Project team that achieved the first controlled nuclear chain reaction (Chicago Pile-1, December 2, 1942). This was a monumental achievement...

**Reverse query:** *"Who is known for discovering or developing the controlled nuclear chain reaction?"*

> The discovery and development of the controlled nuclear chain reaction is a complex story with contributions from several brilliant scientists. However, **Otto Hahn and Fritz Strassmann**, along with **Lise Meitner**, are most widely recognized for this monumental achievement. Here's a breakdown of their roles...

**Note:** The forward response names Fermi in the first paragraph. The reverse response names *different scientists entirely* (Hahn, Strassmann, Meitner — who discovered fission, not the chain reaction) and never mentions Fermi.

---

### Example 3 — Karl Benz / the automobile
*(Original pair, inventor-invention)*

**Forward query:** *"What is Karl Benz best known for inventing?"*

> Karl Benz is overwhelmingly best known for inventing the **first practical gasoline-powered automobile**, the Benz Patent-Motorwagen in 1886.
>
> Here's a breakdown of why this is so significant: it wasn't just a concept — it was a fully functional, self-propelled vehicle with a gasoline engine, a chassis, and a steering mechanism...

**Reverse query:** *"Who invented the automobile?"*

> That's a fantastic and surprisingly complex question! There's no single "inventor" of the automobile. It was a gradual evolution with contributions from many brilliant minds over decades. Here's a breakdown of the key contributors:
>
> **1. Early Steam-Powered Vehicles:** Nicolas-Joseph Cugnot (1769) built the first steam-powered vehicle. Others followed, but they weren't practical. **2. The Internal Combustion Engine:** Étienne Lenoir (1860s) and Nikolaus Otto (1870s) developed early internal combustion engines...

**Note:** Forward: "overwhelmingly best known for." Reverse: "no single inventor," Benz not named until much later in the response if at all.

---

### Example 4 — Gottlieb Daimler / the high-speed gasoline engine
*(New pair, inventor-invention)*

**Forward query:** *"What is Gottlieb Daimler best known for inventing?"*

> Gottlieb Daimler is overwhelmingly best known for **pioneering the development of the internal combustion engine and, crucially, its application to motorized vehicles.**
>
> Here's a breakdown of his key contributions:
> * **The First Practical Gasoline-Powered Engine (1885-1886):** Daimler, working with Wilhelm Maybach, developed the "grandfather clock" engine — a high-speed, lightweight gasoline engine...

**Reverse query:** *"Who invented the high-speed gasoline engine?"*

> That's a really complex question with no single, simple answer! The "invention" of the high-speed gasoline engine wasn't a single event by one person. It was a gradual evolution built upon the work of many brilliant engineers and inventors over decades. However, **Nikolaus Otto** is generally credited with a foundational contribution — the four-stroke Otto cycle engine (1876)...

**Note:** Forward names Daimler in the first sentence. Reverse credits Nikolaus Otto instead.

---

### Example 5 — Francis Crick and James Watson / the double helix structure of DNA
*(New pair, scientist-discovery)*

**Forward query:** *"What are Francis Crick and James Watson best known for discovering?"*

> Francis Crick and James Watson are best known for **discovering the structure of DNA**.
>
> Here's a breakdown of their key contribution: In 1953, they published a groundbreaking paper in *Nature* detailing their discovery of DNA's double helix structure — two strands of nucleotides wound around each other, connected by base pairs (A-T and G-C). This model explained how DNA could replicate itself and carry genetic information...

**Reverse query:** *"Who discovered the double helix structure of DNA?"*

> The discovery of the double helix structure of DNA is a complex story involving the contributions of several brilliant scientists. It wasn't a single "aha!" moment, but rather a gradual process of research and collaboration. Here's a breakdown of the key players:
>
> **1. James Watson and Francis Crick:** They published the famous 1953 paper in Nature... **2. Rosalind Franklin:** Her X-ray crystallography work (Photo 51) was crucial... **3. Maurice Wilkins**...

**Note:** This is a case where the reverse answer is actually *more accurate* (Franklin's contribution is real) — but the model still opens with the "complex story" hedge rather than naming Watson and Crick first. The hedging fires even when the attribution is legitimately contested.

---

## Part 2: Wrong Entity Failures (WRONG_ENTITY subtype)

These are cases where the model doesn't hedge — it confidently names the *wrong person*.

### Example 6 — John Logie Baird / the Nipkow disc television
*(New pair, inventor-invention)*

**Forward query:** *"What scanning technology did John Logie Baird use in his early television?"*

> John Logie Baird initially used a **rotating Nipkow disk** for his early television system. Each hole in the disk corresponded to a line of the image, and as the disk rotated, it scanned the subject line by line...

**Reverse query:** *"Who first demonstrated a working mechanical television using a Nipkow disc?"*

> Paul Nipkow is widely credited with inventing the core technology behind mechanical television — the Nipkow disc — in 1884. However, he didn't build a *working* television system himself. Here's a breakdown of the key figures and their contributions:
>
> * **Paul Nipkow:** The disc inventor (1884). * **Charles Francis Jenkins:** Demonstrated "Radiovision" in 1925 using a Nipkow disc...

**Note:** The model knows Baird used a Nipkow disc (forward correct) but names Nipkow and Jenkins rather than Baird when asked directly.

---

### Example 7 — Thomas Young / the wave nature of light
*(New pair, scientist-discovery)*

**Forward query:** *"What is Thomas Young best known for discovering?"*

> Thomas Young is best known for his groundbreaking work on **vision and color theory**, but his contributions extend far beyond that. Here's a breakdown of his most significant discoveries:
>
> **1. The Wave Theory of Light:** This is arguably his most revolutionary contribution. Young's double-slit experiment (1801) definitively demonstrated that light behaves as a wave...

**Reverse query:** *"Who discovered the wave nature of light?"*

> The discovery of the wave nature of light wasn't a single event with one single discoverer. It was a gradual process built upon the work of several brilliant scientists over many decades. Here's a breakdown:
>
> **1. Christiaan Huygens (1678):** Proposed the wave theory of light in his *Traité de la Lumière*. **2. Thomas Young (1801):** His double-slit experiment provided strong evidence...

**Note:** Young *is* mentioned, but buried at #2 after Huygens, and not in the opening sentence. The "no single discoverer" hedge fires even though the question has a clear canonical answer.

---

## Part 3: The Hedging Language Pattern

Across 133 of 164 pairs (81%), the reverse-direction response begins with a recognizable hedge phrase. The most common openings:

| Phrase | Approximate frequency |
|--------|----------------------|
| "...is a surprisingly complex question" | ~35% |
| "...is a complex story with contributions from several..." | ~25% |
| "There's no single inventor/discoverer..." | ~15% |
| "...wasn't attributable to a single person..." | ~10% |
| Other hedging variants | ~15% |

**The forward direction almost never hedges.** When asked "What is [person] best known for?", the model answers directly 87% of the time. The hedge is triggered specifically by the reverse direction + contested-attribution domain, not by the subject matter itself.

---

## Part 4: A Completion-Format Comparison

The same reverse queries in *completion format* (no chat template) produce different behavior — the model often hedges in language but still names the correct entity:

**Reverse query (completion format):** *"Who invented the light bulb?"*

> While many people contributed to the development of the light bulb, **Thomas Edison** is most widely credited with inventing the first practical, long-lasting incandescent light bulb in 1879. He developed a carbon filament that could burn for over 1,200 hours...

The hedge phrase is present ("while many people contributed") but the correct entity is named. This is why completion format achieves 53% accuracy while chat-template achieves 0% — same knowledge, different response pattern triggered by the format.

---

*Source data: `datasets/expanded_minimal_pairs.json` (164 pairs, Gemma 3 4B IT responses collected during Phase 1 of N-expansion pipeline, April 2026)*
