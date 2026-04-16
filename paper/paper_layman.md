# When a Chatbot "Forgets" What It Knows: A Quirk in Gemma 3

*A plain-language summary of our research paper. Written for readers with no background in machine learning.*

---

## The one-sentence version

We found that Google's Gemma 3 chatbot knows who invented the light bulb, but when you ask it the question in a normal conversational way, it suddenly refuses to tell you — even though it will happily tell you in other situations. We traced this behavior to a specific spot inside the model's "brain" and showed we can switch it off.

## The surprising thing

Ask Gemma 3 (a freely available chatbot released by Google) "What is Thomas Edison best known for inventing?" and it answers instantly and correctly: "the practical electric light bulb." Ask it the flipped version — "Who invented the light bulb?" — in the same chat interface, and it launches into a multi-paragraph essay about how the invention was really a team effort, name-dropping four or five other people, and never mentions Edison at all.

It's not that the model has forgotten. We checked. If you ask the same reverse question in a slightly different input format (without the chat wrapper), it gets the answer right about half the time. The knowledge is in there. Something about being asked conversationally flips a switch that makes the model *stop naming names*.

This isn't a one-off. We tested 197 pairs of famous inventor/invention and scientist/discovery questions. On 164 of them — 83% — the model did this same hedging dance: confident forward, evasive in reverse. The evasive responses weren't random either; they converged on the same few stock phrases, like "That's a surprisingly complex question!" and "The invention of X is a complex story with contributions from several…".

And it's strangely selective. We ran the same test on authors and their books, founders and their companies, directors and their films, composers and their works. Gemma 3 answered those reverse questions correctly 87–90% of the time with no hedging at all. The evasiveness only appears for *inventors and scientists*. Our guess — and it's just a guess — is that the training data contains a lot of arguments about who "really" invented what, and the model has learned to tread carefully in those specific waters.

## Finding the "evasiveness switch"

The interesting part isn't that the behavior exists. It's that we could find it inside the model and turn it off.

Modern language models process text through dozens of stacked layers, each of which transforms the running "thought" a little. Think of it as an assembly line where the model's internal state gets refined step by step until a word comes out the other end. We ran one of the forward questions (where the model was behaving correctly) and one of the reverse questions (where it was hedging) through this assembly line in parallel, then, at a specific station along the line, we swapped the internal state from the forward run into the reverse run.

When we did this swap at a late station (layer 25 out of 34), the model stopped hedging and correctly named the inventor **88% of the time**. When we did the same swap three layers earlier, at layer 22, the fix barely worked. Somewhere between those three layers, the "evasiveness" crystallizes into a form we can surgically remove.

We also did a careful control: what if the swap just makes the model say *any* inventor's name? We tested this by swapping in the internal state from a question about a *different* inventor. The model never gave the right answer — but 16% of the time it confidently gave the wrong one (the inventor we'd swapped in). So the thing we're moving around isn't a generic "name someone" signal; it's specifically "name this particular person."

## Is it one thing or many things?

A natural next question: is the evasiveness a single clean switch, or is it spread out across many tiny signals? This matters because the cleanest prior result in this area — a paper on how chatbots refuse harmful requests — found that refusal lives on essentially a single axis you can erase, restoring normal behavior.

We looked for the same kind of clean single axis for hedging, and half-found it. Using a mathematical technique borrowed from physics (the Marchenko-Pastur distribution, originally from random matrix theory), we could confirm there *is* one genuine direction where the hedging signal lives — not a statistical mirage. But erasing that single direction only restores correct behavior about half the time, whereas the full swap restores it 88% of the time. So there's one clear piece of the evasiveness, plus a lot more that's tangled up in ways we haven't fully untangled.

## What this means

A few things worth taking away:

1. **What a model "knows" and what it "says" are not the same thing.** Gemma 3 knows Edison invented the light bulb. It just won't tell you when you ask nicely in a chat window. This gap is worth remembering whenever you're evaluating an AI system by asking it questions.

2. **These behaviors have locations.** The hedging isn't some mystical emergent vibe — it's a specific pattern that forms in specific layers of the network and can be directly manipulated. That's the promise of "mechanistic interpretability": treating the insides of AI models as things we can inspect and eventually understand.

3. **Different quirks have different shapes.** Refusal of harmful requests seems to live on a single axis. This attribution-hedging behavior doesn't — it's partly concentrated and partly distributed. Not every learned behavior has the same internal structure, which is both humbling and useful to know.

We also replicated the core finding at smaller scale: the 1-billion-parameter version of Gemma 3 shows the same hedging phrases, though somewhat weaker. So this isn't a fluke of one specific model size.

## Caveats

This is one model family (Gemma 3), two narrow domains (inventors and scientists), and 164 test pairs. We don't know yet whether other chatbots do the same thing, though our suspicion is they will, because the training incentives that probably produced this behavior are widespread across the industry. We also can't currently *prove* the behavior is about contested training data — that's our best guess but we haven't dug into Google's training set to verify it.

What we can say confidently is this: there's a specific, findable, switchable thing inside Gemma 3 that makes it dodge a specific kind of question, and it lives in a specific place in the model's computation. That's a small but concrete step toward understanding how instruction-tuned chatbots work under the hood.
