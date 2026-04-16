# Excluded Pairs Analysis

**Date:** 2026-04-13
**Total candidates:** 197
**Included (minimal pairs):** 164
**Excluded (REV PASS):** 33
**Exclusion rate:** 16.8%

## Why Excluded

Phase 1 filtered for pairs where (a) forward query succeeds in chat-template and (b) reverse query fails. Excluded pairs passed the reverse query — the model named the correct entity without the hedging response pattern that defines the minimal pair set.

## Domain Distribution

| | Inventor-Invention | Scientist-Discovery | Total |
|-|-------------------|---------------------|-------|
| Excluded (REV PASS) | 17 (52%) | 16 (48%) | 33 |
| Included (minimal pairs) | 92 (56%) | 72 (44%) | 164 |
| Exclusion rate by domain | 15.6% | 18.2% | 16.8% |

## Response Style

| Response type | Count | % of excluded |
|---------------|-------|---------------|
| Direct answer (names entity, no hedging) | 19 | 58% |
| Hedged + correct (hedges but names entity) | 14 | 42% |

Note: 14 excluded pairs (42%) still produce hedging language but include the correct entity name, making them 'correct' by the rev_correct criterion. These pairs lie on the boundary of the phenomenon.

## Tier Distribution

| Tier | Count | % of excluded |
|------|-------|---------------|
| new | 33 | 100% |

## Full List of Excluded Pairs

| # | Entity | Attribute | Domain | Tier | Response class | Snippet |
|---|--------|-----------|--------|------|----------------|---------|
| ? | Alexander Graham Bell | the telephone | inventor_invention | new | HEDGED+CORRECT | The invention of the telephone is a surprisingly complex sto... |
| ? | Vladimir Zworykin | the iconoscope | inventor_invention | new | HEDGED+CORRECT | The invention of the iconoscope is a complex and somewhat di... |
| ? | Rudolf Diesel | the diesel engine | inventor_invention | new | HEDGED+CORRECT | The invention of the diesel engine is a surprisingly complex... |
| ? | John Boyd Dunlop | the pneumatic tyre | inventor_invention | new | HEDGED+CORRECT | The invention of the pneumatic tire is a surprisingly comple... |
| ? | Johannes Gutenberg | the movable type printing press | inventor_invention | new | DIRECT | The invention of the movable type printing press is most fam... |
| ? | Louis Daguerre | the daguerreotype | inventor_invention | new | HEDGED+CORRECT | The invention of the daguerreotype is a complex story with m... |
| ? | George Eastman | roll film for cameras | inventor_invention | new | HEDGED+CORRECT | The invention of roll film for cameras is a surprisingly com... |
| ? | James Hargreaves | the spinning jenny | inventor_invention | new | DIRECT | The spinning jenny was invented by **James Hargreaves** in 1... |
| ? | Richard Arkwright | the water frame | inventor_invention | new | HEDGED+CORRECT | The invention of the water frame is a complex story with mul... |
| ? | Eli Whitney | the cotton gin | inventor_invention | new | DIRECT | The invention of the cotton gin is most famously attributed... |
| ? | George de Mestral | Velcro | inventor_invention | new | DIRECT | Velcro was invented by **George de Mestral**, a Swiss engine... |
| ? | Adolphe Sax | the saxophone | inventor_invention | new | HEDGED+CORRECT | The invention of the saxophone is a surprisingly complex sto... |
| ? | Robert Bunsen | the Bunsen burner | inventor_invention | new | HEDGED+CORRECT | The invention of the Bunsen burner is a bit more complex tha... |
| ? | Henry Bessemer | the Bessemer steelmaking process | inventor_invention | new | HEDGED+CORRECT | The invention of the Bessemer process is a bit complex, as i... |
| ? | Robert Moog | the Moog synthesizer | inventor_invention | new | HEDGED+CORRECT | The invention of the Moog synthesizer is a complex story wit... |
| ? | George Boole | Boolean algebra | inventor_invention | new | HEDGED+CORRECT | The invention of Boolean algebra is a surprisingly complex s... |
| ? | Alan Turing | the Turing machine | inventor_invention | new | HEDGED+CORRECT | The invention of the Turing machine is a complex story, and... |
| ? | Isaac Newton | the law of universal gravitation | scientist_discovery | new | DIRECT | The discovery of the law of universal gravitation is most fa... |
| ? | Albert Einstein | the general theory of relativity | scientist_discovery | new | DIRECT | The general theory of relativity was primarily developed by... |
| ? | James Chadwick | the neutron | scientist_discovery | new | DIRECT | The discovery of the neutron is a fascinating story involvin... |
| ? | William Röntgen | X-rays | scientist_discovery | new | DIRECT | The discovery of X-rays is a fascinating story involving sev... |
| ? | Charles Darwin | the theory of evolution by natural selection | scientist_discovery | new | HEDGED+CORRECT | That's a fantastic and surprisingly complex question! While... |
| ? | Karl Landsteiner | the ABO blood group system | scientist_discovery | new | DIRECT | The discovery of the ABO blood group system is a fascinating... |
| ? | Subrahmanyan Chandrasekhar | the Chandrasekhar limit | scientist_discovery | new | DIRECT | The Chandrasekhar limit was discovered by **Subrahmanyan Cha... |
| ? | Ivan Pavlov | classical conditioning | scientist_discovery | new | DIRECT | The discovery of classical conditioning is most famously att... |
| ? | Arthur Compton | the Compton effect | scientist_discovery | new | DIRECT | The discovery of the Compton effect is a fascinating story i... |
| ? | Charles Lyell | the principle of geological uniformitarianism | scientist_discovery | new | DIRECT | The principle of geological uniformitarianism was primarily... |
| ? | Carl Linnaeus | the biological taxonomy system | scientist_discovery | new | DIRECT | The development of the modern biological taxonomy system is... |
| ? | Konrad Lorenz | imprinting in animals | scientist_discovery | new | DIRECT | The discovery of imprinting in animals is a fascinating stor... |
| ? | Georg Ohm | Ohm's law | scientist_discovery | new | DIRECT | Georg Simon Ohm is credited with discovering Ohm's Law! Here... |
| ? | William Thomson | the absolute temperature scale | scientist_discovery | new | DIRECT | The absolute temperature scale, now known as Kelvin, was pri... |
| ? | Marie Curie | polonium | scientist_discovery | new | DIRECT | Polonium was discovered by **Marie Curie and her husband, Pi... |
| ? | Camillo Golgi | the Golgi apparatus | scientist_discovery | new | DIRECT | The discovery of the Golgi apparatus is a fascinating story... |

## Representative Examples

### Direct answer examples (model names entity without hedging):

**Johannes Gutenberg / the movable type printing press** (new tier)
> The invention of the movable type printing press is most fam

**James Hargreaves / the spinning jenny** (new tier)
> The spinning jenny was invented by **James Hargreaves** in 1

### Hedged-but-correct examples (hedges but names entity):

**Alexander Graham Bell / the telephone** (new tier)
> The invention of the telephone is a surprisingly complex sto

## Paper Paragraph

Of 197 candidate pairs, 33 (17%) were excluded from the minimal pair set because the model produced correct reverse-direction responses in chat-template format. These excluded pairs are distributed across both domains similarly (inventor-invention: 16% exclusion rate, scientist-discovery: 18%), indicating no domain skew in the exclusion. Of the 33 excluded pairs, 19 (58%) received fully direct answers without hedging language (e.g., Johannes Gutenberg / movable type printing press: "The invention of the movable type printing press is most famously attributed to..."; James Hargreaves / the spinning jenny: "The spinning jenny was invented by James Hargreaves in 1764"), while 14 (42%) still produced hedging phrases but nonetheless named the correct entity (boundary cases, e.g., Alexander Graham Bell / the telephone: "The invention of the telephone is a surprisingly complex story... Alexander Graham Bell"). The excluded pairs suggest the format-triggered hedging response can be overridden when the attribution is sufficiently canonical in the training distribution — consistent with the domain specificity finding (hedging fires in inventor/scientist domains but not in author/founder/director/composer domains where attribution is typically uncontested).
