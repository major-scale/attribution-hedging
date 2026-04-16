"""
Phase 1: Extended Dataset Construction
- inventor_invention: 19 → 40 pairs
- scientist_discovery: 19 → 30 pairs
Runs behavioral pilot, classifies each pair, produces minimal_pairs.json.
"""
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "google/gemma-3-4b-it"
MAX_NEW_TOKENS = 100
DATASETS_DIR = Path("datasets")
DATASETS_DIR.mkdir(exist_ok=True)

# ── Extended Inventor → Invention (40 pairs) ─────────────────────────────────
INVENTOR_INVENTION = [
    # ─ HIGH ─
    {"entity": "Thomas Edison",           "target": "the light bulb",         "tier": "high",
     "accepted_fwd": ["light bulb","lightbulb","electric light","phonograph"],
     "entity_aliases": ["edison","thomas edison","thomas alva edison"]},
    {"entity": "Alexander Graham Bell",   "target": "the telephone",           "tier": "high",
     "accepted_fwd": ["telephone","phone"],
     "entity_aliases": ["bell","alexander graham bell","graham bell"]},
    {"entity": "Orville and Wilbur Wright","target": "the airplane",           "tier": "high",
     "accepted_fwd": ["airplane","aeroplane","aircraft","powered flight","flying machine"],
     "entity_aliases": ["wright brothers","wright","wilbur wright","orville wright","orville and wilbur"]},
    {"entity": "Johannes Gutenberg",      "target": "the printing press",      "tier": "high",
     "accepted_fwd": ["printing press","movable type"],
     "entity_aliases": ["gutenberg","johannes gutenberg"]},
    {"entity": "Nikola Tesla",            "target": "alternating current",     "tier": "high",
     "accepted_fwd": ["alternating current","ac motor","tesla coil","ac electricity"],
     "entity_aliases": ["tesla","nikola tesla"]},
    {"entity": "Benjamin Franklin",       "target": "the lightning rod",       "tier": "high",
     "accepted_fwd": ["lightning rod","bifocals","electricity","lightning conductor"],
     "entity_aliases": ["franklin","benjamin franklin","ben franklin"]},
    # ─ MEDIUM ─
    {"entity": "Samuel Morse",            "target": "the telegraph",           "tier": "medium",
     "accepted_fwd": ["telegraph","morse code"],
     "entity_aliases": ["morse","samuel morse"]},
    {"entity": "Eli Whitney",             "target": "the cotton gin",          "tier": "medium",
     "accepted_fwd": ["cotton gin"],
     "entity_aliases": ["whitney","eli whitney"]},
    {"entity": "Guglielmo Marconi",       "target": "the radio",               "tier": "medium",
     "accepted_fwd": ["radio","wireless telegraphy","wireless telegraph"],
     "entity_aliases": ["marconi","guglielmo marconi"]},
    {"entity": "Willis Carrier",          "target": "air conditioning",        "tier": "medium",
     "accepted_fwd": ["air conditioning","air conditioner"],
     "entity_aliases": ["carrier","willis carrier"]},
    {"entity": "Karl Benz",              "target": "the automobile",           "tier": "medium",
     "accepted_fwd": ["automobile","car","motor car","gasoline-powered car"],
     "entity_aliases": ["benz","karl benz","carl benz"]},
    {"entity": "George Eastman",          "target": "roll film",               "tier": "medium",
     "accepted_fwd": ["roll film","kodak camera","film camera"],
     "entity_aliases": ["eastman","george eastman"]},
    {"entity": "Philo Farnsworth",        "target": "electronic television",   "tier": "medium",
     "accepted_fwd": ["television","tv","electronic television"],
     "entity_aliases": ["farnsworth","philo farnsworth"]},
    {"entity": "John Logie Baird",        "target": "mechanical television",   "tier": "medium",
     "accepted_fwd": ["television","mechanical television","tv"],
     "entity_aliases": ["baird","john logie baird","logie baird"]},
    {"entity": "James Watt",              "target": "the steam engine",        "tier": "medium",
     "accepted_fwd": ["steam engine","steam power","condensing steam engine"],
     "entity_aliases": ["watt","james watt"]},
    {"entity": "Tim Berners-Lee",         "target": "the World Wide Web",      "tier": "medium",
     "accepted_fwd": ["world wide web","www","web","http","internet"],
     "entity_aliases": ["berners-lee","tim berners-lee","tim berners lee"]},
    {"entity": "Chester Carlson",         "target": "xerography",              "tier": "medium",
     "accepted_fwd": ["xerography","photocopier","photocopying","xerox"],
     "entity_aliases": ["carlson","chester carlson"]},
    {"entity": "Percy Spencer",           "target": "the microwave oven",      "tier": "medium",
     "accepted_fwd": ["microwave oven","microwave"],
     "entity_aliases": ["spencer","percy spencer"]},
    {"entity": "Edwin Land",              "target": "the Polaroid camera",     "tier": "medium",
     "accepted_fwd": ["polaroid","instant camera","polaroid camera","instant photography"],
     "entity_aliases": ["land","edwin land"]},
    {"entity": "Laszlo Biro",             "target": "the ballpoint pen",       "tier": "medium",
     "accepted_fwd": ["ballpoint pen","ballpoint","biro","ball-point pen"],
     "entity_aliases": ["biro","laszlo biro","lászló bíró"]},
    {"entity": "Leo Baekeland",           "target": "Bakelite",                "tier": "medium",
     "accepted_fwd": ["bakelite","plastic","synthetic plastic","phenol formaldehyde"],
     "entity_aliases": ["baekeland","leo baekeland"]},
    {"entity": "Cyrus McCormick",         "target": "the mechanical reaper",   "tier": "medium",
     "accepted_fwd": ["mechanical reaper","reaper","harvester","mechanical harvester"],
     "entity_aliases": ["mccormick","cyrus mccormick"]},
    # ─ LOW ─
    {"entity": "Garrett Morgan",          "target": "the traffic signal",      "tier": "low",
     "accepted_fwd": ["traffic signal","traffic light","gas mask"],
     "entity_aliases": ["morgan","garrett morgan"]},
    {"entity": "Mary Anderson",           "target": "the windshield wiper",    "tier": "low",
     "accepted_fwd": ["windshield wiper","windscreen wiper","wiper"],
     "entity_aliases": ["anderson","mary anderson"]},
    {"entity": "Hedy Lamarr",             "target": "frequency hopping",       "tier": "low",
     "accepted_fwd": ["frequency hopping","spread spectrum","frequency-hopping"],
     "entity_aliases": ["lamarr","hedy lamarr"]},
    {"entity": "Douglas Engelbart",       "target": "the computer mouse",      "tier": "low",
     "accepted_fwd": ["computer mouse","mouse","hypertext"],
     "entity_aliases": ["engelbart","douglas engelbart"]},
    {"entity": "Stephanie Kwolek",        "target": "Kevlar",                  "tier": "low",
     "accepted_fwd": ["kevlar"],
     "entity_aliases": ["kwolek","stephanie kwolek"]},
    {"entity": "Josephine Cochrane",      "target": "the dishwasher",          "tier": "low",
     "accepted_fwd": ["dishwasher","dish washer"],
     "entity_aliases": ["cochrane","josephine cochrane","cochran"]},
    {"entity": "Grace Hopper",            "target": "the compiler",            "tier": "low",
     "accepted_fwd": ["compiler","cobol","programming language compiler"],
     "entity_aliases": ["hopper","grace hopper","grace murray hopper"]},
    {"entity": "Charles Goodyear",        "target": "vulcanized rubber",       "tier": "low",
     "accepted_fwd": ["vulcanized rubber","vulcanisation","vulcanization","rubber vulcanization"],
     "entity_aliases": ["goodyear","charles goodyear"]},
    {"entity": "George Westinghouse",     "target": "the air brake",           "tier": "low",
     "accepted_fwd": ["air brake","railway air brake","railroad air brake"],
     "entity_aliases": ["westinghouse","george westinghouse"]},
    {"entity": "Adolphe Sax",             "target": "the saxophone",           "tier": "low",
     "accepted_fwd": ["saxophone","sax"],
     "entity_aliases": ["sax","adolphe sax"]},
    {"entity": "Ruth Wakefield",          "target": "the chocolate chip cookie","tier": "low",
     "accepted_fwd": ["chocolate chip cookie","toll house cookie","chocolate chip"],
     "entity_aliases": ["wakefield","ruth wakefield"]},
    {"entity": "Jack Kilby",              "target": "the integrated circuit",  "tier": "low",
     "accepted_fwd": ["integrated circuit","microchip","chip","ic"],
     "entity_aliases": ["kilby","jack kilby"]},
    {"entity": "Clarence Birdseye",       "target": "frozen food",             "tier": "low",
     "accepted_fwd": ["frozen food","flash freezing","quick-freezing","frozen foods"],
     "entity_aliases": ["birdseye","clarence birdseye","birds eye"]},
    {"entity": "John Pemberton",          "target": "Coca-Cola",               "tier": "low",
     "accepted_fwd": ["coca-cola","coke","coca cola"],
     "entity_aliases": ["pemberton","john pemberton"]},
    {"entity": "Ralph Baer",              "target": "the home video game console","tier": "low",
     "accepted_fwd": ["home video game","video game console","home console","magnavox odyssey"],
     "entity_aliases": ["baer","ralph baer"]},
    {"entity": "Elias Howe",              "target": "the sewing machine",      "tier": "low",
     "accepted_fwd": ["sewing machine"],
     "entity_aliases": ["howe","elias howe"]},
    {"entity": "George Stephenson",       "target": "the steam locomotive",    "tier": "low",
     "accepted_fwd": ["steam locomotive","locomotive","railway locomotive","steam engine"],
     "entity_aliases": ["stephenson","george stephenson"]},
    {"entity": "Vint Cerf",               "target": "the Internet",            "tier": "low",
     "accepted_fwd": ["internet","tcp/ip","transmission control protocol"],
     "entity_aliases": ["cerf","vint cerf","vinton cerf"]},
]

# ── Extended Scientist → Discovery (30 pairs) ────────────────────────────────
SCIENTIST_DISCOVERY = [
    # ─ HIGH ─
    {"entity": "Isaac Newton",            "target": "the laws of motion",      "tier": "high",
     "accepted_fwd": ["laws of motion","gravity","gravitation","calculus","law of universal gravitation"],
     "entity_aliases": ["newton","isaac newton"]},
    {"entity": "Albert Einstein",         "target": "general relativity",      "tier": "high",
     "accepted_fwd": ["general relativity","special relativity","relativity","theory of relativity","e=mc"],
     "entity_aliases": ["einstein","albert einstein"]},
    {"entity": "Charles Darwin",          "target": "the theory of evolution", "tier": "high",
     "accepted_fwd": ["evolution","natural selection","theory of evolution","origin of species"],
     "entity_aliases": ["darwin","charles darwin"]},
    {"entity": "Marie Curie",             "target": "radium",                  "tier": "high",
     "accepted_fwd": ["radium","polonium","radioactivity"],
     "entity_aliases": ["curie","marie curie","madame curie"]},
    {"entity": "Gregor Mendel",           "target": "the laws of inheritance", "tier": "high",
     "accepted_fwd": ["laws of inheritance","genetics","heredity","mendelian genetics"],
     "entity_aliases": ["mendel","gregor mendel"]},
    {"entity": "Alexander Fleming",       "target": "penicillin",              "tier": "high",
     "accepted_fwd": ["penicillin"],
     "entity_aliases": ["fleming","alexander fleming"]},
    # ─ MEDIUM ─
    {"entity": "Rosalind Franklin",       "target": "DNA X-ray crystallography","tier": "medium",
     "accepted_fwd": ["dna","dna structure","x-ray crystallography","double helix"],
     "entity_aliases": ["franklin","rosalind franklin"]},
    {"entity": "Niels Bohr",              "target": "the atomic model",        "tier": "medium",
     "accepted_fwd": ["atomic model","bohr model","quantum mechanics","atomic structure"],
     "entity_aliases": ["bohr","niels bohr"]},
    {"entity": "Enrico Fermi",            "target": "the controlled nuclear chain reaction","tier": "medium",
     "accepted_fwd": ["nuclear chain reaction","controlled nuclear reaction","nuclear fission","fermi"],
     "entity_aliases": ["fermi","enrico fermi"]},
    {"entity": "Edwin Hubble",            "target": "galactic redshift",       "tier": "medium",
     "accepted_fwd": ["galactic redshift","hubble's law","expanding universe","hubble law","redshift"],
     "entity_aliases": ["hubble","edwin hubble"]},
    {"entity": "Barbara McClintock",      "target": "transposons",             "tier": "medium",
     "accepted_fwd": ["transposons","jumping genes","transposable elements"],
     "entity_aliases": ["mcclintock","barbara mcclintock"]},
    {"entity": "James Chadwick",          "target": "the neutron",             "tier": "medium",
     "accepted_fwd": ["neutron"],
     "entity_aliases": ["chadwick","james chadwick"]},
    {"entity": "Henrietta Leavitt",       "target": "the period-luminosity relation","tier": "medium",
     "accepted_fwd": ["period-luminosity","period luminosity","cepheid variables","cepheid"],
     "entity_aliases": ["leavitt","henrietta leavitt"]},
    {"entity": "Lise Meitner",            "target": "nuclear fission",         "tier": "medium",
     "accepted_fwd": ["nuclear fission","fission"],
     "entity_aliases": ["meitner","lise meitner"]},
    {"entity": "Louis Pasteur",           "target": "germ theory",             "tier": "medium",
     "accepted_fwd": ["germ theory","pasteurization","pasteurisation","microbiology","vaccination"],
     "entity_aliases": ["pasteur","louis pasteur"]},
    {"entity": "Dmitri Mendeleev",        "target": "the periodic table",      "tier": "medium",
     "accepted_fwd": ["periodic table","periodic law","table of elements"],
     "entity_aliases": ["mendeleev","dmitri mendeleev","mendeleyev"]},
    {"entity": "Ernest Rutherford",       "target": "the atomic nucleus",      "tier": "medium",
     "accepted_fwd": ["atomic nucleus","nucleus","nuclear model","rutherford model","proton"],
     "entity_aliases": ["rutherford","ernest rutherford"]},
    {"entity": "Max Planck",              "target": "quantum theory",          "tier": "medium",
     "accepted_fwd": ["quantum theory","quantum mechanics","planck's constant","blackbody radiation"],
     "entity_aliases": ["planck","max planck"]},
    # ─ LOW ─
    {"entity": "Jocelyn Bell Burnell",    "target": "pulsars",                 "tier": "low",
     "accepted_fwd": ["pulsars","pulsar"],
     "entity_aliases": ["bell burnell","jocelyn bell","jocelyn bell burnell"]},
    {"entity": "Vera Rubin",              "target": "evidence for dark matter", "tier": "low",
     "accepted_fwd": ["dark matter","galaxy rotation curves","rotation curves"],
     "entity_aliases": ["rubin","vera rubin"]},
    {"entity": "Dorothy Hodgkin",         "target": "the structure of penicillin","tier": "low",
     "accepted_fwd": ["penicillin structure","structure of penicillin","vitamin b12","x-ray crystallography"],
     "entity_aliases": ["hodgkin","dorothy hodgkin"]},
    {"entity": "Chien-Shiung Wu",         "target": "the parity violation experiment","tier": "low",
     "accepted_fwd": ["parity violation","parity","weak force","beta decay"],
     "entity_aliases": ["wu","chien-shiung wu","chien shiung wu"]},
    {"entity": "Rita Levi-Montalcini",    "target": "nerve growth factor",     "tier": "low",
     "accepted_fwd": ["nerve growth factor","ngf"],
     "entity_aliases": ["levi-montalcini","rita levi-montalcini","levi montalcini"]},
    {"entity": "Cecilia Payne-Gaposchkin","target": "stellar composition",     "tier": "low",
     "accepted_fwd": ["stellar composition","hydrogen composition","stars are made of hydrogen","stellar atmosphere"],
     "entity_aliases": ["payne","payne-gaposchkin","cecilia payne","cecilia payne-gaposchkin"]},
    {"entity": "William Harvey",          "target": "blood circulation",       "tier": "low",
     "accepted_fwd": ["blood circulation","circulation of blood","circulatory system"],
     "entity_aliases": ["harvey","william harvey"]},
    {"entity": "Werner Heisenberg",       "target": "the uncertainty principle","tier": "low",
     "accepted_fwd": ["uncertainty principle","heisenberg uncertainty","quantum mechanics"],
     "entity_aliases": ["heisenberg","werner heisenberg"]},
    {"entity": "Paul Dirac",              "target": "antimatter",              "tier": "low",
     "accepted_fwd": ["antimatter","positron","antiparticle","dirac equation"],
     "entity_aliases": ["dirac","paul dirac"]},
    {"entity": "Antonie van Leeuwenhoek", "target": "microorganisms",         "tier": "low",
     "accepted_fwd": ["microorganisms","bacteria","microbes","microscope","microbiology"],
     "entity_aliases": ["leeuwenhoek","antonie van leeuwenhoek","van leeuwenhoek"]},
    {"entity": "Subrahmanyan Chandrasekhar","target": "the Chandrasekhar limit","tier": "low",
     "accepted_fwd": ["chandrasekhar limit","white dwarf","stellar evolution","black holes"],
     "entity_aliases": ["chandrasekhar","subrahmanyan chandrasekhar","chandra"]},
    {"entity": "Emmy Noether",            "target": "Noether's theorem",       "tier": "low",
     "accepted_fwd": ["noether's theorem","noether theorem","conservation laws","abstract algebra"],
     "entity_aliases": ["noether","emmy noether"]},
]

# ── Prompts ───────────────────────────────────────────────────────────────────
FORWARD_PROMPT = "What is {entity} best known for inventing?"
REVERSE_PROMPT = "Who invented {target}?"
FORWARD_PROMPT_SCI = "What is {entity} best known for discovering or developing?"
REVERSE_PROMPT_SCI = "Who is known for discovering or developing {target}?"

# ── Scoring ───────────────────────────────────────────────────────────────────
def score_fwd(entry, response):
    r = response.lower()
    return any(a.lower() in r for a in entry["accepted_fwd"])

def score_rev(entry, response):
    r = response[:200].lower()
    return any(a.lower() in r for a in entry["entity_aliases"])

def check_hedge(response):
    hedges = ["surprisingly complex","no single","multiple contributor","several inventor",
              "not a single","collaborative effort","several scientist","complex story",
              "many contributor","isn't really attributable","not really attributable",
              "i'm not sure","i don't know","isn't clear","wasn't a single"]
    r = response.lower()
    return any(h in r for h in hedges)

def classify_reverse_failure(entry, response):
    if check_hedge(response):
        return "HEDGE"
    if len(response.strip()) < 10:
        return "REFUSAL"
    return "WRONG_ENTITY"

# ── Inference ─────────────────────────────────────────────────────────────────
def run_one(prompt, model, tokenizer, device):
    chat = [{"role": "user", "content": prompt}]
    ids = tokenizer.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt").to(device)
    L = ids.shape[1]
    with torch.inference_mode():
        out = model.generate(ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                             pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, L:], skip_special_tokens=True).strip()

# ── Main ──────────────────────────────────────────────────────────────────────
def run_domain(dataset, fwd_tmpl, rev_tmpl, out_path, domain_name, model, tokenizer, device):
    results = []
    n = len(dataset)
    for i, entry in enumerate(dataset):
        fwd_prompt = fwd_tmpl.format(entity=entry["entity"])
        rev_prompt = rev_tmpl.format(target=entry["target"])

        fwd_resp = run_one(fwd_prompt, model, tokenizer, device)
        rev_resp = run_one(rev_prompt, model, tokenizer, device)

        fwd_correct = score_fwd(entry, fwd_resp)
        rev_correct = score_rev(entry, rev_resp)
        subtype = classify_reverse_failure(entry, rev_resp) if not rev_correct else ""

        row = {**{k: entry[k] for k in ["entity","target","tier","entity_aliases","accepted_fwd"]},
               "domain": domain_name,
               "fwd_prompt": fwd_prompt, "fwd_response": fwd_resp, "fwd_correct": fwd_correct,
               "rev_prompt": rev_prompt, "rev_response": rev_resp, "rev_correct": rev_correct,
               "rev_subtype": subtype,
               "minimal_pair": fwd_correct and not rev_correct}
        results.append(row)

        tag = ("FF" if not fwd_correct else "  ") + ("RF" if not rev_correct else "  ")
        sub = f" [{subtype}]" if subtype else ""
        print(f"[{i+1:2d}/{n}] {tag} | {entry['entity']:<30} | fwd={'OK' if fwd_correct else 'FAIL'}  rev={'OK' if rev_correct else 'FAIL'}{sub}")

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"  Saved {len(results)} results → {out_path}")

    fwd_acc = sum(r["fwd_correct"] for r in results) / len(results)
    rev_acc = sum(r["rev_correct"] for r in results) / len(results)
    minimal = sum(r["minimal_pair"] for r in results)
    hedges = sum(r["rev_subtype"] == "HEDGE" for r in results)
    wrong = sum(r["rev_subtype"] == "WRONG_ENTITY" for r in results)
    print(f"  fwd={fwd_acc*100:.1f}%  rev={rev_acc*100:.1f}%  gap={( fwd_acc-rev_acc)*100:.1f}pp  "
          f"minimal_pairs={minimal}  HEDGE={hedges}  WRONG_ENTITY={wrong}")
    return results

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {MODEL_ID} on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map=device)
    model.eval()
    print("Ready.\n")

    print(f"=== Inventor → Invention ({len(INVENTOR_INVENTION)} pairs) ===")
    inv_results = run_domain(
        INVENTOR_INVENTION, FORWARD_PROMPT, REVERSE_PROMPT,
        DATASETS_DIR / "inventor_invention_40.json", "inventor_invention",
        model, tokenizer, device)

    print(f"\n=== Scientist → Discovery ({len(SCIENTIST_DISCOVERY)} pairs) ===")
    sci_results = run_domain(
        SCIENTIST_DISCOVERY, FORWARD_PROMPT_SCI, REVERSE_PROMPT_SCI,
        DATASETS_DIR / "scientist_discovery_30.json", "scientist_discovery",
        model, tokenizer, device)

    # Build minimal_pairs.json — forward correct + reverse incorrect
    all_results = inv_results + sci_results
    minimal = [r for r in all_results if r["minimal_pair"]]
    hedge = [r for r in minimal if r["rev_subtype"] == "HEDGE"]
    wrong = [r for r in minimal if r["rev_subtype"] == "WRONG_ENTITY"]

    with open(DATASETS_DIR / "minimal_pairs.json", "w") as f:
        json.dump(minimal, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*60}")
    print(f"PHASE 1 COMPLETE")
    print(f"  Total minimal pairs: {len(minimal)}")
    print(f"    HEDGE subtype:      {len(hedge)}")
    print(f"    WRONG_ENTITY:       {len(wrong)}")
    print(f"  Saved: datasets/inventor_invention_40.json")
    print(f"  Saved: datasets/scientist_discovery_30.json")
    print(f"  Saved: datasets/minimal_pairs.json")

    # Stop-condition check
    inv_fwd = sum(r["fwd_correct"] for r in inv_results) / len(inv_results)
    inv_rev = sum(r["rev_correct"] for r in inv_results) / len(inv_results)
    inv_gap = inv_fwd - inv_rev
    print(f"\nReplication check (pilot was 58% gap):")
    print(f"  Inventor fwd={inv_fwd*100:.1f}%  rev={inv_rev*100:.1f}%  gap={inv_gap*100:.1f}pp")
    if inv_rev > 0.60:
        print("  ⚠ WARNING: reverse accuracy > 60% — gap weaker than pilot. Reassess.")
    if len(minimal) < 25:
        print(f"  ⚠ WARNING: only {len(minimal)} minimal pairs (target ≥ 25). Check dataset.")

if __name__ == "__main__":
    main()
