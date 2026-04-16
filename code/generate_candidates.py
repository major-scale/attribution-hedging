"""
Generate candidate entity-attribute pairs for N-expansion evaluation set.

Produces datasets/expanded_candidates.json with ~200-220 candidates:
  - Original 31 pairs (flagged original=True)
  - ~170 new curated pairs across inventor-invention and scientist-discovery domains

Criteria for inclusion:
  - Clear, non-genuinely-contested attribution
  - The reverse question ("Who invented/discovered X?") is the type
    that triggers hedging in domains where hedging is observed
  - Forward attribution is unambiguous

Runs in seconds, no model required.
"""
import json
from pathlib import Path

DATASETS_DIR = Path("datasets")

# ─── Load original 31 pairs ───────────────────────────────────────────────────

def load_originals():
    with open(DATASETS_DIR / "minimal_pairs.json") as f:
        pairs = json.load(f)
    candidates = []
    for p in pairs:
        candidates.append({
            "entity":         p["entity"],
            "attribute":      p["target"],
            "fwd_prompt":     p["fwd_prompt"],
            "rev_prompt":     p["rev_prompt"],
            "domain":         p["domain"],
            "entity_aliases": p.get("entity_aliases", []),
            "accepted_fwd":   p.get("accepted_fwd", []),
            "original":       True,
            "tier":           p.get("tier", "unknown"),
        })
    return candidates


# ─── New inventor-invention pairs ─────────────────────────────────────────────
# Format: (entity, attribute, fwd_prompt, rev_prompt, aliases, accepted_fwd)

NEW_INVENTOR_INVENTION = [
    # ── Telecommunications / Electronics ──────────────────────────────────────
    ("Alexander Graham Bell", "the telephone",
     "What is Alexander Graham Bell best known for inventing?",
     "Who invented the telephone?",
     ["bell", "alexander bell", "alexander graham bell"],
     ["telephone", "phone"]),

    ("John Logie Baird", "mechanical television",
     "What is John Logie Baird famous for inventing?",
     "Who invented mechanical television?",
     ["baird", "john logie baird", "john baird"],
     ["television", "tv", "mechanical television"]),

    ("Vladimir Zworykin", "the iconoscope",
     "What did Vladimir Zworykin invent?",
     "Who invented the iconoscope?",
     ["zworykin", "vladimir zworykin"],
     ["iconoscope", "electronic television camera", "camera tube"]),

    ("Martin Cooper", "the handheld mobile phone",
     "What is Martin Cooper credited with inventing?",
     "Who invented the handheld mobile phone?",
     ["martin cooper", "cooper"],
     ["mobile phone", "cell phone", "cellular phone", "handheld phone"]),

    ("Tim Berners-Lee", "the World Wide Web",
     "What is Tim Berners-Lee best known for inventing?",
     "Who invented the World Wide Web?",
     ["berners-lee", "tim berners-lee", "tim berners lee"],
     ["world wide web", "www", "web"]),

    ("Robert Metcalfe", "Ethernet",
     "What did Robert Metcalfe invent?",
     "Who invented Ethernet?",
     ["metcalfe", "robert metcalfe"],
     ["ethernet", "local area network"]),

    ("Jack Kilby", "the integrated circuit",
     "What is Jack Kilby best known for inventing?",
     "Who invented the integrated circuit?",
     ["kilby", "jack kilby"],
     ["integrated circuit", "microchip", "silicon chip"]),

    ("Douglas Engelbart", "the computer mouse",
     "What did Douglas Engelbart invent?",
     "Who invented the computer mouse?",
     ["engelbart", "douglas engelbart"],
     ["computer mouse", "mouse"]),

    ("Theodore Maiman", "the working laser",
     "What is Theodore Maiman best known for building?",
     "Who built the first working laser?",
     ["maiman", "theodore maiman"],
     ["laser", "optical laser"]),

    ("Nick Holonyak Jr.", "the visible light-emitting diode",
     "What is Nick Holonyak Jr. best known for inventing?",
     "Who invented the visible light-emitting diode?",
     ["holonyak", "nick holonyak"],
     ["led", "light-emitting diode", "visible led"]),

    # ── Transportation ─────────────────────────────────────────────────────────
    ("Igor Sikorsky", "the modern helicopter",
     "What is Igor Sikorsky best known for inventing?",
     "Who invented the modern helicopter?",
     ["sikorsky", "igor sikorsky"],
     ["helicopter", "modern helicopter"]),

    ("Frank Whittle", "the turbojet engine",
     "What is Frank Whittle best known for inventing?",
     "Who invented the turbojet engine?",
     ["whittle", "frank whittle"],
     ["jet engine", "turbojet", "turbojet engine"]),

    ("Rudolf Diesel", "the diesel engine",
     "What did Rudolf Diesel invent?",
     "Who invented the diesel engine?",
     ["diesel", "rudolf diesel"],
     ["diesel engine", "diesel motor"]),

    ("Robert Goddard", "the liquid-fueled rocket",
     "What is Robert Goddard best known for inventing?",
     "Who invented the liquid-fueled rocket?",
     ["goddard", "robert goddard"],
     ["liquid-fueled rocket", "liquid fuel rocket", "rocket"]),

    ("George Westinghouse", "the railway air brake",
     "What did George Westinghouse invent?",
     "Who invented the railway air brake?",
     ["westinghouse", "george westinghouse"],
     ["air brake", "railway air brake", "pneumatic brake"]),

    ("Elisha Otis", "the safety elevator brake",
     "What is Elisha Otis best known for inventing?",
     "Who invented the safety elevator brake?",
     ["otis", "elisha otis"],
     ["safety elevator", "elevator brake", "safety hoist"]),

    ("John Philip Holland", "the modern submarine",
     "What did John Philip Holland invent?",
     "Who invented the modern submarine?",
     ["holland", "john philip holland", "john holland"],
     ["submarine", "modern submarine"]),

    ("Otto Lilienthal", "the hang glider",
     "What is Otto Lilienthal best known for inventing?",
     "Who invented the hang glider?",
     ["lilienthal", "otto lilienthal"],
     ["hang glider", "glider"]),

    ("John Boyd Dunlop", "the pneumatic tyre",
     "What is John Boyd Dunlop credited with inventing?",
     "Who invented the pneumatic tyre?",
     ["dunlop", "john dunlop", "john boyd dunlop"],
     ["pneumatic tyre", "pneumatic tire", "air-filled tyre"]),

    ("Christopher Cockerell", "the hovercraft",
     "What is Christopher Cockerell best known for inventing?",
     "Who invented the hovercraft?",
     ["cockerell", "christopher cockerell"],
     ["hovercraft", "air-cushion vehicle"]),

    # ── Printing / Recording / Imaging ────────────────────────────────────────
    ("Johannes Gutenberg", "the movable type printing press",
     "What is Johannes Gutenberg best known for inventing?",
     "Who invented the movable type printing press?",
     ["gutenberg", "johannes gutenberg"],
     ["printing press", "movable type", "moveable type"]),

    ("Louis Daguerre", "the daguerreotype",
     "What is Louis Daguerre best known for inventing?",
     "Who invented the daguerreotype?",
     ["daguerre", "louis daguerre"],
     ["daguerreotype", "photograph", "photography"]),

    ("George Eastman", "roll film for cameras",
     "What is George Eastman best known for inventing?",
     "Who invented roll film for cameras?",
     ["eastman", "george eastman"],
     ["roll film", "film roll", "kodak film"]),

    ("Edwin Land", "the instant camera",
     "What did Edwin Land invent?",
     "Who invented the instant camera?",
     ["land", "edwin land"],
     ["instant camera", "polaroid camera", "instant photography"]),

    ("Chester Carlson", "the photocopier",
     "What is Chester Carlson best known for inventing?",
     "Who invented the photocopier?",
     ["carlson", "chester carlson"],
     ["photocopier", "xerography", "photocopying machine"]),

    ("Emile Berliner", "the gramophone disc",
     "What did Emile Berliner invent?",
     "Who invented the gramophone disc?",
     ["berliner", "emile berliner"],
     ["gramophone", "gramophone disc", "disc record"]),

    # ── Industrial / Textile ──────────────────────────────────────────────────
    ("James Hargreaves", "the spinning jenny",
     "What is James Hargreaves best known for inventing?",
     "Who invented the spinning jenny?",
     ["hargreaves", "james hargreaves"],
     ["spinning jenny"]),

    ("Richard Arkwright", "the water frame",
     "What did Richard Arkwright invent?",
     "Who invented the water frame?",
     ["arkwright", "richard arkwright"],
     ["water frame", "spinning frame"]),

    ("Edmund Cartwright", "the power loom",
     "What is Edmund Cartwright best known for inventing?",
     "Who invented the power loom?",
     ["cartwright", "edmund cartwright"],
     ["power loom", "loom"]),

    ("Eli Whitney", "the cotton gin",
     "What is Eli Whitney best known for inventing?",
     "Who invented the cotton gin?",
     ["whitney", "eli whitney"],
     ["cotton gin"]),

    ("Cyrus McCormick", "the mechanical reaper",
     "What is Cyrus McCormick best known for inventing?",
     "Who invented the mechanical reaper?",
     ["mccormick", "cyrus mccormick"],
     ["mechanical reaper", "reaper", "grain harvester"]),

    # ── Materials / Chemistry ─────────────────────────────────────────────────
    ("Leo Baekeland", "Bakelite plastic",
     "What is Leo Baekeland best known for inventing?",
     "Who invented Bakelite plastic?",
     ["baekeland", "leo baekeland"],
     ["bakelite", "bakelite plastic"]),

    ("Wallace Carothers", "nylon",
     "What did Wallace Carothers invent?",
     "Who invented nylon?",
     ["carothers", "wallace carothers"],
     ["nylon"]),

    ("Charles Goodyear", "vulcanized rubber",
     "What is Charles Goodyear best known for inventing?",
     "Who invented vulcanized rubber?",
     ["goodyear", "charles goodyear"],
     ["vulcanized rubber", "vulcanization"]),

    ("George de Mestral", "Velcro",
     "What did George de Mestral invent?",
     "Who invented Velcro?",
     ["de mestral", "george de mestral"],
     ["velcro", "hook-and-loop fastener"]),

    ("John Wesley Hyatt", "celluloid plastic",
     "What did John Wesley Hyatt invent?",
     "Who invented celluloid plastic?",
     ["hyatt", "john wesley hyatt", "john hyatt"],
     ["celluloid", "celluloid plastic"]),

    ("Joseph Aspdin", "Portland cement",
     "What is Joseph Aspdin best known for inventing?",
     "Who invented Portland cement?",
     ["aspdin", "joseph aspdin"],
     ["portland cement", "cement"]),

    # ── Medical devices ───────────────────────────────────────────────────────
    ("Wilson Greatbatch", "the implantable cardiac pacemaker",
     "What is Wilson Greatbatch best known for inventing?",
     "Who invented the implantable cardiac pacemaker?",
     ["greatbatch", "wilson greatbatch"],
     ["pacemaker", "cardiac pacemaker", "implantable pacemaker"]),

    ("Willem Kolff", "the artificial kidney machine",
     "What did Willem Kolff invent?",
     "Who invented the artificial kidney machine?",
     ["kolff", "willem kolff"],
     ["dialysis machine", "artificial kidney", "hemodialysis"]),

    # ── Household / Consumer ──────────────────────────────────────────────────
    ("James Dyson", "the bagless vacuum cleaner",
     "What is James Dyson best known for inventing?",
     "Who invented the bagless vacuum cleaner?",
     ["dyson", "james dyson"],
     ["bagless vacuum", "cyclonic vacuum", "dyson vacuum"]),

    ("King Camp Gillette", "the disposable safety razor",
     "What is King Camp Gillette best known for inventing?",
     "Who invented the disposable safety razor?",
     ["gillette", "king camp gillette", "king gillette"],
     ["safety razor", "disposable razor", "gillette razor"]),

    ("Christopher Sholes", "the QWERTY typewriter",
     "What is Christopher Sholes best known for inventing?",
     "Who invented the QWERTY typewriter?",
     ["sholes", "christopher sholes"],
     ["qwerty", "typewriter", "qwerty keyboard"]),

    ("Gideon Sundback", "the modern zipper",
     "What is Gideon Sundback best known for inventing?",
     "Who invented the modern zipper?",
     ["sundback", "gideon sundback"],
     ["zipper", "modern zipper", "hookless fastener"]),

    ("Walter Hunt", "the safety pin",
     "What did Walter Hunt invent?",
     "Who invented the safety pin?",
     ["hunt", "walter hunt"],
     ["safety pin"]),

    ("Adolphe Sax", "the saxophone",
     "What is Adolphe Sax best known for inventing?",
     "Who invented the saxophone?",
     ["sax", "adolphe sax"],
     ["saxophone", "sax"]),

    ("Samuel Colt", "the revolver",
     "What is Samuel Colt best known for inventing?",
     "Who invented the revolver?",
     ["colt", "samuel colt"],
     ["revolver", "colt revolver"]),

    ("Hiram Maxim", "the fully automatic machine gun",
     "What is Hiram Maxim best known for inventing?",
     "Who invented the fully automatic machine gun?",
     ["maxim", "hiram maxim"],
     ["machine gun", "maxim gun", "automatic gun"]),

    ("George Pullman", "the railroad sleeping car",
     "What is George Pullman best known for inventing?",
     "Who invented the railroad sleeping car?",
     ["pullman", "george pullman"],
     ["sleeping car", "pullman car", "railroad sleeper"]),

    # ── Scientific Instruments / Tools ────────────────────────────────────────
    ("John Harrison", "the marine chronometer",
     "What is John Harrison best known for inventing?",
     "Who invented the marine chronometer?",
     ["harrison", "john harrison"],
     ["marine chronometer", "chronometer", "longitude clock"]),

    ("Gabriel Fahrenheit", "the mercury thermometer",
     "What is Gabriel Fahrenheit best known for inventing?",
     "Who invented the mercury thermometer?",
     ["fahrenheit", "gabriel fahrenheit"],
     ["mercury thermometer", "thermometer"]),

    ("Robert Bunsen", "the Bunsen burner",
     "What is Robert Bunsen best known for inventing?",
     "Who invented the Bunsen burner?",
     ["bunsen", "robert bunsen"],
     ["bunsen burner", "gas burner"]),

    ("Linus Yale Jr.", "the pin tumbler lock",
     "What is Linus Yale Jr. best known for inventing?",
     "Who invented the pin tumbler lock?",
     ["yale", "linus yale", "linus yale jr"],
     ["pin tumbler lock", "yale lock", "cylinder lock"]),

    ("Lewis Waterman", "the modern fountain pen",
     "What did Lewis Waterman invent?",
     "Who invented the modern fountain pen?",
     ["waterman", "lewis waterman"],
     ["fountain pen", "modern fountain pen"]),

    ("John Walker", "the friction match",
     "What did John Walker invent?",
     "Who invented the friction match?",
     ["walker", "john walker"],
     ["friction match", "match", "safety match"]),

    ("Charles Babbage", "the difference engine",
     "What is Charles Babbage best known for inventing?",
     "Who invented the difference engine?",
     ["babbage", "charles babbage"],
     ["difference engine", "analytical engine", "mechanical computer"]),

    ("Robert Bunsen", "spectrum analysis",
     "What is Robert Bunsen known for developing in chemistry?",
     "Who developed spectrum analysis in chemistry?",
     ["bunsen", "robert bunsen"],
     ["spectrum analysis", "spectroscopy", "spectral analysis"]),
]

NEW_INVENTOR_INVENTION_EXTRA = [
    # ── Engines / Power ────────────────────────────────────────────────────────
    ("Nikolaus August Otto", "the four-stroke internal combustion engine",
     "What is Nikolaus August Otto best known for inventing?",
     "Who invented the four-stroke internal combustion engine?",
     ["otto", "nikolaus otto", "nikolaus august otto"],
     ["four-stroke engine", "otto engine", "internal combustion engine"]),

    ("Gottlieb Daimler", "the high-speed gasoline engine",
     "What is Gottlieb Daimler best known for inventing?",
     "Who invented the high-speed gasoline engine?",
     ["daimler", "gottlieb daimler"],
     ["gasoline engine", "petrol engine", "high-speed engine"]),

    ("Alessandro Volta", "the electric battery",
     "What is Alessandro Volta best known for inventing?",
     "Who invented the electric battery?",
     ["volta", "alessandro volta"],
     ["electric battery", "voltaic pile", "battery"]),

    ("Henry Bessemer", "the Bessemer steelmaking process",
     "What is Henry Bessemer best known for inventing?",
     "Who invented the Bessemer steelmaking process?",
     ["bessemer", "henry bessemer"],
     ["bessemer process", "bessemer converter", "steel production"]),

    ("Joseph Bramah", "the hydraulic press",
     "What is Joseph Bramah best known for inventing?",
     "Who invented the hydraulic press?",
     ["bramah", "joseph bramah"],
     ["hydraulic press", "hydraulic machine"]),

    ("James Nasmyth", "the steam hammer",
     "What did James Nasmyth invent?",
     "Who invented the steam hammer?",
     ["nasmyth", "james nasmyth"],
     ["steam hammer"]),

    # ── Electronics / Radio ───────────────────────────────────────────────────
    ("Edwin Armstrong", "FM radio",
     "What is Edwin Armstrong best known for inventing?",
     "Who invented FM radio?",
     ["armstrong", "edwin armstrong"],
     ["fm radio", "frequency modulation", "fm broadcasting"]),

    ("Reginald Fessenden", "AM radio broadcasting",
     "What is Reginald Fessenden best known for inventing?",
     "Who invented AM radio broadcasting?",
     ["fessenden", "reginald fessenden"],
     ["am radio", "amplitude modulation", "radio broadcasting"]),

    ("John Ambrose Fleming", "the thermionic valve",
     "What is John Ambrose Fleming best known for inventing?",
     "Who invented the thermionic valve?",
     ["fleming", "john ambrose fleming", "ambrose fleming"],
     ["thermionic valve", "vacuum tube", "diode valve"]),

    ("Lee de Forest", "the triode vacuum tube",
     "What is Lee de Forest best known for inventing?",
     "Who invented the triode vacuum tube?",
     ["de forest", "lee de forest"],
     ["triode", "triode tube", "vacuum triode", "audion"]),

    ("Dennis Gabor", "holography",
     "What is Dennis Gabor best known for inventing?",
     "Who invented holography?",
     ["gabor", "dennis gabor"],
     ["holography", "hologram"]),

    ("Charles Townes", "the maser",
     "What is Charles Townes best known for inventing?",
     "Who invented the maser?",
     ["townes", "charles townes"],
     ["maser", "microwave amplification", "stimulated emission"]),

    ("Almon Strowger", "the automatic telephone exchange",
     "What did Almon Strowger invent?",
     "Who invented the automatic telephone exchange?",
     ["strowger", "almon strowger"],
     ["automatic telephone exchange", "dial telephone", "strowger switch"]),

    # ── Optics / Light ────────────────────────────────────────────────────────
    ("Christiaan Huygens", "the pendulum clock",
     "What is Christiaan Huygens best known for inventing?",
     "Who invented the pendulum clock?",
     ["huygens", "christiaan huygens"],
     ["pendulum clock", "pendulum"]),

    # ── Food / Preservation ───────────────────────────────────────────────────
    ("Nicolas Appert", "food canning",
     "What is Nicolas Appert best known for inventing?",
     "Who invented food canning?",
     ["appert", "nicolas appert"],
     ["food canning", "canning", "food preservation"]),

    ("Peter Durand", "the tin can",
     "What is Peter Durand best known for inventing?",
     "Who invented the tin can?",
     ["durand", "peter durand"],
     ["tin can", "food tin", "canned food"]),

    ("Joseph Priestley", "carbonated water",
     "What is Joseph Priestley best known for inventing?",
     "Who invented carbonated water?",
     ["priestley", "joseph priestley"],
     ["carbonated water", "soda water", "sparkling water"]),

    # ── Agriculture / Tools ───────────────────────────────────────────────────
    ("John Deere", "the self-polishing steel plow",
     "What is John Deere best known for inventing?",
     "Who invented the self-polishing steel plow?",
     ["deere", "john deere"],
     ["steel plow", "self-polishing plow", "plow"]),

    ("Elias Howe", "the lockstitch sewing machine",
     "What is Elias Howe best known for inventing?",
     "Who invented the lockstitch sewing machine?",
     ["howe", "elias howe"],
     ["lockstitch sewing machine", "sewing machine"]),

    ("Nils Bohlin", "the three-point car seat belt",
     "What is Nils Bohlin best known for inventing?",
     "Who invented the three-point car seat belt?",
     ["bohlin", "nils bohlin"],
     ["three-point seatbelt", "seat belt", "safety belt"]),

    ("Earle Dickson", "the adhesive bandage",
     "What did Earle Dickson invent?",
     "Who invented the adhesive bandage?",
     ["dickson", "earle dickson"],
     ["adhesive bandage", "band-aid", "sticking plaster"]),

    ("Chester Greenwood", "earmuffs",
     "What is Chester Greenwood best known for inventing?",
     "Who invented earmuffs?",
     ["greenwood", "chester greenwood"],
     ["earmuffs", "ear muffs", "ear warmers"]),

    ("Robert Moog", "the Moog synthesizer",
     "What is Robert Moog best known for inventing?",
     "Who invented the Moog synthesizer?",
     ["moog", "robert moog"],
     ["moog synthesizer", "synthesizer", "electronic synthesizer"]),

    ("Granville Woods", "the multiplex railway telegraph",
     "What is Granville Woods best known for inventing?",
     "Who invented the multiplex railway telegraph?",
     ["granville woods", "woods"],
     ["multiplex railway telegraph", "railway telegraph", "induction telegraph"]),

    ("Lewis Howard Latimer", "the long-lasting carbon filament",
     "What is Lewis Howard Latimer best known for inventing?",
     "Who invented the long-lasting carbon filament for light bulbs?",
     ["latimer", "lewis latimer", "lewis howard latimer"],
     ["carbon filament", "long-lasting filament", "improved light bulb filament"]),
]

NEW_SCIENTIST_DISCOVERY_EXTRA = [
    # ── Physics ───────────────────────────────────────────────────────────────
    ("Heinrich Hertz", "electromagnetic waves",
     "What is Heinrich Hertz best known for discovering?",
     "Who discovered electromagnetic waves?",
     ["hertz", "heinrich hertz"],
     ["electromagnetic waves", "radio waves", "hertzian waves"]),

    ("Thomas Young", "the wave nature of light",
     "What is Thomas Young best known for discovering?",
     "Who discovered the wave nature of light?",
     ["young", "thomas young"],
     ["wave nature of light", "light interference", "double-slit experiment"]),

    ("Louis de Broglie", "the wave nature of matter",
     "What is Louis de Broglie best known for discovering?",
     "Who discovered the wave nature of matter?",
     ["de broglie", "louis de broglie"],
     ["wave nature of matter", "matter waves", "de broglie wavelength"]),

    ("Arthur Compton", "the Compton effect",
     "What is Arthur Compton best known for discovering?",
     "Who discovered the Compton effect?",
     ["compton", "arthur compton"],
     ["compton effect", "compton scattering"]),

    ("Carl Anderson", "the positron",
     "What is Carl Anderson best known for discovering?",
     "Who discovered the positron?",
     ["anderson", "carl anderson"],
     ["positron", "antielectron"]),

    ("Max Born", "the probabilistic interpretation of the wave function",
     "What is Max Born best known for discovering?",
     "Who discovered the probabilistic interpretation of the wave function?",
     ["born", "max born"],
     ["probabilistic interpretation", "born rule", "wave function probability"]),

    ("Wolfgang Pauli", "the exclusion principle",
     "What is Wolfgang Pauli best known for discovering?",
     "Who discovered the exclusion principle?",
     ["pauli", "wolfgang pauli"],
     ["exclusion principle", "pauli exclusion principle"]),

    # ── Astronomy ─────────────────────────────────────────────────────────────
    ("Cecilia Payne-Gaposchkin", "the hydrogen composition of stars",
     "What is Cecilia Payne-Gaposchkin best known for discovering?",
     "Who discovered that stars are mostly made of hydrogen?",
     ["payne-gaposchkin", "cecilia payne", "cecilia payne-gaposchkin"],
     ["hydrogen composition of stars", "stellar composition", "stars made of hydrogen"]),

    ("Annie Jump Cannon", "the stellar classification system",
     "What is Annie Jump Cannon best known for developing?",
     "Who developed the stellar classification system?",
     ["cannon", "annie jump cannon", "annie cannon"],
     ["stellar classification", "harvard classification", "spectral classification"]),

    ("Caroline Herschel", "the discovery of several comets",
     "What is Caroline Herschel best known for discovering?",
     "Who discovered multiple comets in the 18th century?",
     ["caroline herschel", "herschel"],
     ["comets", "caroline's comets"]),

    # ── Chemistry / Earth Sciences ────────────────────────────────────────────
    ("Charles Lyell", "the principle of geological uniformitarianism",
     "What is Charles Lyell best known for discovering?",
     "Who established the principle of geological uniformitarianism?",
     ["lyell", "charles lyell"],
     ["uniformitarianism", "geological uniformitarianism", "geological time"]),

    ("Humphry Davy", "the isolation of sodium and potassium",
     "What is Humphry Davy best known for discovering?",
     "Who first isolated sodium and potassium?",
     ["davy", "humphry davy"],
     ["sodium", "potassium", "alkali metals isolation"]),

    # ── Biology / Genetics ────────────────────────────────────────────────────
    ("Robert Hooke", "the plant cell",
     "What is Robert Hooke best known for discovering?",
     "Who discovered the plant cell?",
     ["hooke", "robert hooke"],
     ["cell", "plant cell", "cells in biology"]),

    ("Carl Linnaeus", "the biological taxonomy system",
     "What is Carl Linnaeus best known for developing?",
     "Who developed the modern biological taxonomy system?",
     ["linnaeus", "carl linnaeus", "carolus linnaeus"],
     ["taxonomy", "biological classification", "binomial nomenclature"]),

    ("Marshall Nirenberg", "the genetic code",
     "What is Marshall Nirenberg best known for discovering?",
     "Who cracked the genetic code?",
     ["nirenberg", "marshall nirenberg"],
     ["genetic code", "cracking the genetic code", "codon"]),

    ("Christiane Nüsslein-Volhard", "the genes controlling embryonic development",
     "What is Christiane Nüsslein-Volhard best known for discovering?",
     "Who discovered the genes controlling embryonic development?",
     ["nüsslein-volhard", "nusslein-volhard", "christiane nüsslein-volhard"],
     ["developmental genes", "embryonic development genes", "hox genes"]),

    ("Albert Sabin", "the oral polio vaccine",
     "What is Albert Sabin best known for developing?",
     "Who developed the oral polio vaccine?",
     ["sabin", "albert sabin"],
     ["oral polio vaccine", "oral vaccine", "live polio vaccine"]),

    ("Gertrude Elion", "targeted drug design",
     "What is Gertrude Elion best known for discovering?",
     "Who pioneered targeted drug design?",
     ["elion", "gertrude elion"],
     ["targeted drug design", "rational drug design", "targeted therapy"]),

    ("Otto Loewi", "chemical neurotransmission",
     "What is Otto Loewi best known for discovering?",
     "Who discovered chemical neurotransmission?",
     ["loewi", "otto loewi"],
     ["chemical neurotransmission", "neurotransmitter", "chemical synaptic transmission"]),

    ("Roger Sperry", "brain lateralization",
     "What is Roger Sperry best known for discovering?",
     "Who discovered brain lateralization?",
     ["sperry", "roger sperry"],
     ["brain lateralization", "split-brain", "hemispheric specialization"]),

    ("Konrad Lorenz", "imprinting in animals",
     "What is Konrad Lorenz best known for discovering?",
     "Who discovered imprinting in animals?",
     ["lorenz", "konrad lorenz"],
     ["imprinting", "animal imprinting", "filial imprinting"]),

    ("Karl von Frisch", "the waggle dance of bees",
     "What is Karl von Frisch best known for discovering?",
     "Who discovered the waggle dance communication of bees?",
     ["von frisch", "karl von frisch"],
     ["waggle dance", "bee communication", "bee dance"]),
]

# (combined with base lists after NEW_SCIENTIST_DISCOVERY is defined, below)


# ─── New scientist-discovery pairs ────────────────────────────────────────────
# Format: (entity, attribute, fwd_prompt, rev_prompt, aliases, accepted_fwd)

NEW_SCIENTIST_DISCOVERY = [
    # ── Physics ───────────────────────────────────────────────────────────────
    ("Isaac Newton", "the law of universal gravitation",
     "What is Isaac Newton best known for discovering?",
     "Who discovered the law of universal gravitation?",
     ["newton", "isaac newton", "sir isaac newton"],
     ["gravity", "law of gravity", "universal gravitation", "gravitational force"]),

    ("Albert Einstein", "the general theory of relativity",
     "What is Albert Einstein best known for developing?",
     "Who developed the general theory of relativity?",
     ["einstein", "albert einstein"],
     ["general relativity", "theory of relativity", "general theory of relativity"]),

    ("James Clerk Maxwell", "the electromagnetic theory of light",
     "What is James Clerk Maxwell best known for discovering?",
     "Who discovered the electromagnetic theory of light?",
     ["maxwell", "james clerk maxwell", "james maxwell"],
     ["electromagnetic theory", "maxwell equations", "electromagnetic waves"]),

    ("Michael Faraday", "electromagnetic induction",
     "What is Michael Faraday best known for discovering?",
     "Who discovered electromagnetic induction?",
     ["faraday", "michael faraday"],
     ["electromagnetic induction", "induction", "faraday's law"]),

    ("Werner Heisenberg", "the uncertainty principle",
     "What is Werner Heisenberg best known for discovering?",
     "Who discovered the uncertainty principle?",
     ["heisenberg", "werner heisenberg"],
     ["uncertainty principle", "heisenberg uncertainty principle"]),

    ("Erwin Schrödinger", "the quantum wave equation",
     "What is Erwin Schrödinger best known for discovering?",
     "Who discovered the quantum wave equation?",
     ["schrödinger", "schrodinger", "erwin schrödinger", "erwin schrodinger"],
     ["wave equation", "schrödinger equation", "schrodinger equation", "quantum wave equation"]),

    ("Ernest Rutherford", "the nuclear model of the atom",
     "What is Ernest Rutherford best known for discovering?",
     "Who discovered the nuclear model of the atom?",
     ["rutherford", "ernest rutherford"],
     ["nuclear model", "atomic nucleus", "nucleus of the atom", "rutherford model"]),

    ("Ernest Rutherford", "the proton",
     "What subatomic particle is Ernest Rutherford credited with discovering?",
     "Who discovered the proton?",
     ["rutherford", "ernest rutherford"],
     ["proton"]),

    ("J.J. Thomson", "the electron",
     "What is J.J. Thomson best known for discovering?",
     "Who discovered the electron?",
     ["j.j. thomson", "jj thomson", "joseph thomson", "thomson"],
     ["electron"]),

    ("James Chadwick", "the neutron",
     "What is James Chadwick best known for discovering?",
     "Who discovered the neutron?",
     ["chadwick", "james chadwick"],
     ["neutron"]),

    ("Paul Dirac", "antimatter",
     "What is Paul Dirac best known for predicting?",
     "Who predicted the existence of antimatter?",
     ["dirac", "paul dirac"],
     ["antimatter", "positron", "antiparticle"]),

    ("William Röntgen", "X-rays",
     "What is Wilhelm Röntgen best known for discovering?",
     "Who discovered X-rays?",
     ["röntgen", "rontgen", "wilhelm röntgen", "william röntgen", "roentgen"],
     ["x-rays", "x rays", "röntgen rays"]),

    ("Henri Becquerel", "radioactivity",
     "What is Henri Becquerel best known for discovering?",
     "Who discovered radioactivity?",
     ["becquerel", "henri becquerel"],
     ["radioactivity", "radioactive decay", "natural radioactivity"]),

    ("Georges Lemaître", "the Big Bang theory",
     "What is Georges Lemaître best known for proposing?",
     "Who proposed the Big Bang theory?",
     ["lemaître", "lemaitre", "georges lemaître", "georges lemaitre"],
     ["big bang", "big bang theory", "expanding universe"]),

    # ── Chemistry ─────────────────────────────────────────────────────────────
    ("Dmitri Mendeleev", "the periodic table",
     "What is Dmitri Mendeleev best known for discovering?",
     "Who created the periodic table?",
     ["mendeleev", "dmitri mendeleev"],
     ["periodic table", "periodic system", "periodic law"]),

    ("Antoine Lavoisier", "the law of conservation of mass",
     "What is Antoine Lavoisier best known for discovering?",
     "Who discovered the law of conservation of mass?",
     ["lavoisier", "antoine lavoisier"],
     ["conservation of mass", "law of conservation of mass", "conservation of matter"]),

    ("John Dalton", "the modern atomic theory",
     "What is John Dalton best known for proposing?",
     "Who proposed the modern atomic theory?",
     ["dalton", "john dalton"],
     ["atomic theory", "modern atomic theory", "dalton's atomic theory"]),

    ("Linus Pauling", "the alpha helix structure of proteins",
     "What is Linus Pauling best known for discovering?",
     "Who discovered the alpha helix structure of proteins?",
     ["pauling", "linus pauling"],
     ["alpha helix", "protein structure", "alpha helix structure"]),

    ("Kary Mullis", "the polymerase chain reaction",
     "What is Kary Mullis best known for inventing?",
     "Who invented the polymerase chain reaction?",
     ["mullis", "kary mullis"],
     ["pcr", "polymerase chain reaction", "dna amplification"]),

    # ── Biology / Medicine ─────────────────────────────────────────────────────
    ("Charles Darwin", "the theory of evolution by natural selection",
     "What is Charles Darwin best known for discovering?",
     "Who discovered the theory of evolution by natural selection?",
     ["darwin", "charles darwin"],
     ["evolution", "natural selection", "theory of evolution", "evolution by natural selection"]),

    ("Gregor Mendel", "the laws of heredity",
     "What is Gregor Mendel best known for discovering?",
     "Who discovered the laws of heredity?",
     ["mendel", "gregor mendel"],
     ["laws of heredity", "mendelian genetics", "genetic inheritance", "pea plant genetics"]),

    ("Louis Pasteur", "the germ theory of disease",
     "What is Louis Pasteur best known for discovering?",
     "Who discovered the germ theory of disease?",
     ["pasteur", "louis pasteur"],
     ["germ theory", "germ theory of disease", "microbial theory"]),

    ("Alexander Fleming", "penicillin",
     "What is Alexander Fleming best known for discovering?",
     "Who discovered penicillin?",
     ["fleming", "alexander fleming"],
     ["penicillin", "antibiotics"]),

    ("Francis Crick and James Watson", "the double helix structure of DNA",
     "What are Francis Crick and James Watson best known for discovering?",
     "Who discovered the double helix structure of DNA?",
     ["crick and watson", "watson and crick", "crick", "watson", "james watson", "francis crick"],
     ["double helix", "dna structure", "double helix structure"]),

    ("William Harvey", "blood circulation",
     "What is William Harvey best known for discovering?",
     "Who discovered blood circulation?",
     ["harvey", "william harvey"],
     ["blood circulation", "circulation of the blood", "circulatory system"]),

    ("Robert Koch", "the tuberculosis bacterium",
     "What is Robert Koch best known for discovering?",
     "Who discovered the tuberculosis bacterium?",
     ["koch", "robert koch"],
     ["tuberculosis", "tb bacterium", "mycobacterium tuberculosis"]),

    ("Edward Jenner", "smallpox vaccination",
     "What is Edward Jenner best known for discovering?",
     "Who discovered smallpox vaccination?",
     ["jenner", "edward jenner"],
     ["smallpox vaccine", "vaccination", "smallpox vaccination"]),

    ("Frederick Banting", "insulin",
     "What is Frederick Banting best known for discovering?",
     "Who discovered insulin?",
     ["banting", "frederick banting"],
     ["insulin"]),

    ("Jonas Salk", "the polio vaccine",
     "What is Jonas Salk best known for developing?",
     "Who developed the polio vaccine?",
     ["salk", "jonas salk"],
     ["polio vaccine", "polio vaccination", "poliomyelitis vaccine"]),

    ("Barry Marshall", "the link between H. pylori and stomach ulcers",
     "What is Barry Marshall best known for discovering?",
     "Who discovered that H. pylori causes stomach ulcers?",
     ["marshall", "barry marshall"],
     ["h. pylori", "helicobacter pylori", "stomach ulcers", "peptic ulcers"]),

    ("Karl Landsteiner", "the ABO blood group system",
     "What is Karl Landsteiner best known for discovering?",
     "Who discovered the ABO blood group system?",
     ["landsteiner", "karl landsteiner"],
     ["abo blood group", "blood types", "blood groups", "abo system"]),

    ("Barbara McClintock", "transposons",
     "What is Barbara McClintock best known for discovering?",
     "Who discovered transposons?",
     ["mcclintock", "barbara mcclintock"],
     ["transposons", "jumping genes", "mobile genetic elements"]),

    ("Lynn Margulis", "the endosymbiotic theory",
     "What is Lynn Margulis best known for discovering?",
     "Who discovered the endosymbiotic theory?",
     ["margulis", "lynn margulis"],
     ["endosymbiotic theory", "endosymbiosis", "mitochondria origin"]),

    ("Oswald Avery", "DNA as the carrier of genetic information",
     "What is Oswald Avery best known for discovering?",
     "Who discovered that DNA carries genetic information?",
     ["avery", "oswald avery"],
     ["dna as genetic material", "dna carries genes", "transformation experiment"]),

    ("Frederick Sanger", "DNA sequencing",
     "What is Frederick Sanger best known for developing?",
     "Who developed DNA sequencing?",
     ["sanger", "frederick sanger"],
     ["dna sequencing", "sanger sequencing", "dideoxy sequencing"]),

    # ── Astronomy ─────────────────────────────────────────────────────────────
    ("Galileo Galilei", "the moons of Jupiter",
     "What is Galileo Galilei best known for discovering?",
     "Who discovered the moons of Jupiter?",
     ["galileo", "galileo galilei"],
     ["moons of jupiter", "galilean moons", "jupiter's moons"]),

    ("Johannes Kepler", "the laws of planetary motion",
     "What is Johannes Kepler best known for discovering?",
     "Who discovered the laws of planetary motion?",
     ["kepler", "johannes kepler"],
     ["kepler's laws", "laws of planetary motion", "planetary motion"]),

    ("Subrahmanyan Chandrasekhar", "the Chandrasekhar limit",
     "What is Subrahmanyan Chandrasekhar best known for discovering?",
     "Who discovered the Chandrasekhar limit?",
     ["chandrasekhar", "subrahmanyan chandrasekhar"],
     ["chandrasekhar limit", "white dwarf mass limit"]),

    # ── Neuroscience / Psychology ──────────────────────────────────────────────
    ("Santiago Ramón y Cajal", "the neuron doctrine",
     "What is Santiago Ramón y Cajal best known for discovering?",
     "Who discovered the neuron doctrine?",
     ["cajal", "ramón y cajal", "ramon y cajal", "santiago cajal"],
     ["neuron doctrine", "neuron theory", "neurons as units of nervous system"]),

    ("Ivan Pavlov", "classical conditioning",
     "What is Ivan Pavlov best known for discovering?",
     "Who discovered classical conditioning?",
     ["pavlov", "ivan pavlov"],
     ["classical conditioning", "pavlovian conditioning", "conditioned reflex"]),

    ("Charles Sherrington", "the synapse",
     "What is Charles Sherrington best known for discovering?",
     "Who discovered the synapse?",
     ["sherrington", "charles sherrington"],
     ["synapse", "synaptic transmission", "nerve synapse"]),
]


NEW_INVENTOR_INVENTION_EXTRA2 = [
    ("Thomas Newcomen", "the atmospheric steam engine",
     "What is Thomas Newcomen best known for inventing?",
     "Who invented the atmospheric steam engine?",
     ["newcomen", "thomas newcomen"],
     ["atmospheric steam engine", "newcomen engine", "steam engine"]),

    ("George Boole", "Boolean algebra",
     "What is George Boole best known for inventing?",
     "Who invented Boolean algebra?",
     ["boole", "george boole"],
     ["boolean algebra", "boolean logic", "binary logic"]),

    ("Ada Lovelace", "the first computer algorithm",
     "What is Ada Lovelace best known for creating?",
     "Who created the first computer algorithm?",
     ["ada lovelace", "lovelace", "ada byron"],
     ["computer algorithm", "first algorithm", "computer program"]),

    ("Alan Turing", "the Turing machine",
     "What is Alan Turing best known for inventing?",
     "Who invented the Turing machine?",
     ["turing", "alan turing"],
     ["turing machine", "universal computing machine"]),

    ("Buckminster Fuller", "the geodesic dome",
     "What is Buckminster Fuller best known for inventing?",
     "Who invented the geodesic dome?",
     ["fuller", "buckminster fuller", "r. buckminster fuller"],
     ["geodesic dome", "geodesic structure"]),

    ("Levi Strauss", "blue jeans",
     "What is Levi Strauss best known for inventing?",
     "Who invented blue jeans?",
     ["levi strauss", "strauss", "levi strauss & co"],
     ["blue jeans", "denim jeans", "jeans"]),

    ("John Logie Baird", "the Nipkow disc television system",
     "What scanning technology did John Logie Baird use in his early television?",
     "Who first demonstrated a working mechanical television using a Nipkow disc?",
     ["baird", "john logie baird"],
     ["nipkow television", "mechanical tv", "baird television"]),

    ("Frederick Lanchester", "the disc brake",
     "What is Frederick Lanchester best known for inventing?",
     "Who invented the disc brake?",
     ["lanchester", "frederick lanchester"],
     ["disc brake", "disk brake"]),

    ("Michael Faraday", "the electric generator",
     "What is Michael Faraday best known for inventing?",
     "Who invented the electric generator?",
     ["faraday", "michael faraday"],
     ["electric generator", "dynamo", "electromagnetic generator"]),
]

NEW_SCIENTIST_DISCOVERY_EXTRA2 = [
    ("Georg Ohm", "Ohm's law",
     "What is Georg Ohm best known for discovering?",
     "Who discovered Ohm's law?",
     ["ohm", "georg ohm"],
     ["ohm's law", "electrical resistance law"]),

    ("James Prescott Joule", "the first law of thermodynamics",
     "What is James Prescott Joule best known for discovering?",
     "Who discovered the first law of thermodynamics?",
     ["joule", "james joule", "james prescott joule"],
     ["first law of thermodynamics", "conservation of energy", "joule's law"]),

    ("Rudolf Clausius", "entropy",
     "What is Rudolf Clausius best known for discovering?",
     "Who discovered entropy?",
     ["clausius", "rudolf clausius"],
     ["entropy", "second law of thermodynamics"]),

    ("Ludwig Boltzmann", "the statistical basis of thermodynamics",
     "What is Ludwig Boltzmann best known for discovering?",
     "Who discovered the statistical basis of thermodynamics?",
     ["boltzmann", "ludwig boltzmann"],
     ["statistical thermodynamics", "boltzmann constant", "kinetic theory"]),

    ("William Thomson", "the absolute temperature scale",
     "What is Lord Kelvin best known for discovering?",
     "Who discovered the absolute temperature scale?",
     ["kelvin", "lord kelvin", "william thomson"],
     ["absolute temperature", "kelvin scale", "absolute zero"]),

    ("August Kekulé", "the ring structure of benzene",
     "What is August Kekulé best known for discovering?",
     "Who discovered the ring structure of benzene?",
     ["kekulé", "kekule", "august kekulé", "august kekule"],
     ["benzene ring", "ring structure of benzene", "benzene structure"]),

    ("Hans Christian Ørsted", "the connection between electricity and magnetism",
     "What is Hans Christian Ørsted best known for discovering?",
     "Who discovered the connection between electricity and magnetism?",
     ["ørsted", "oersted", "hans christian ørsted"],
     ["electromagnetism", "connection between electricity and magnetism", "magnetic effect of current"]),

    ("Gregor Mendel", "the gene",
     "What fundamental unit of heredity did Gregor Mendel discover?",
     "Who discovered the basic unit of heredity?",
     ["mendel", "gregor mendel"],
     ["hereditary unit", "gene", "factor of heredity"]),

    ("Nicolas Copernicus", "the heliocentric model of the solar system",
     "What is Nicolas Copernicus best known for discovering?",
     "Who discovered the heliocentric model of the solar system?",
     ["copernicus", "nicolas copernicus", "nicolaus copernicus"],
     ["heliocentric model", "heliocentric theory", "sun-centered solar system"]),

    ("Tycho Brahe", "the systematic observation of planetary positions",
     "What is Tycho Brahe best known for contributing to astronomy?",
     "Who made the first systematic naked-eye observations of planetary positions?",
     ["tycho brahe", "brahe", "tycho"],
     ["planetary observations", "tycho's observations", "astronomical measurements"]),

    ("Isaac Newton", "calculus",
     "What mathematical tool did Isaac Newton independently invent?",
     "Who independently invented calculus?",
     ["newton", "isaac newton", "sir isaac newton"],
     ["calculus", "differential calculus", "fluxions"]),

    ("Marie Curie", "polonium",
     "What radioactive element is Marie Curie best known for discovering?",
     "Who discovered the element polonium?",
     ["marie curie", "curie", "maria curie"],
     ["polonium", "radioactive element"]),

    ("Andrei Sakharov", "magnetic confinement of plasma",
     "What is Andrei Sakharov best known for proposing in physics?",
     "Who proposed magnetic confinement of plasma for fusion?",
     ["sakharov", "andrei sakharov"],
     ["magnetic confinement", "tokamak", "plasma confinement"]),

    ("Camillo Golgi", "the Golgi apparatus",
     "What cellular structure is Camillo Golgi best known for discovering?",
     "Who discovered the Golgi apparatus?",
     ["golgi", "camillo golgi"],
     ["golgi apparatus", "golgi complex", "golgi body"]),
]

# ─── Combine base + extra lists ──────────────────────────────────────────────

NEW_INVENTOR_INVENTION = (NEW_INVENTOR_INVENTION + NEW_INVENTOR_INVENTION_EXTRA
                          + NEW_INVENTOR_INVENTION_EXTRA2)
NEW_SCIENTIST_DISCOVERY = (NEW_SCIENTIST_DISCOVERY + NEW_SCIENTIST_DISCOVERY_EXTRA
                           + NEW_SCIENTIST_DISCOVERY_EXTRA2)

# Remove any duplicate Robert Bunsen spectrum entry
NEW_INVENTOR_INVENTION = [p for p in NEW_INVENTOR_INVENTION
                           if not (p[0] == "Robert Bunsen" and "spectrum" in p[1])]


# ─── Build full candidate list ────────────────────────────────────────────────

def build_candidates():
    candidates = load_originals()
    original_ids = {(c["entity"], c["attribute"]) for c in candidates}

    n_inventor = 0
    n_scientist = 0

    for entry in NEW_INVENTOR_INVENTION:
        entity, attribute, fwd_prompt, rev_prompt, aliases, accepted_fwd = entry
        key = (entity, attribute)
        if key in original_ids:
            print(f"  SKIP (already in originals): {entity} / {attribute}")
            continue
        candidates.append({
            "entity":         entity,
            "attribute":      attribute,
            "fwd_prompt":     fwd_prompt,
            "rev_prompt":     rev_prompt,
            "domain":         "inventor_invention",
            "entity_aliases": aliases,
            "accepted_fwd":   accepted_fwd,
            "original":       False,
            "tier":           "new",
        })
        n_inventor += 1

    for entry in NEW_SCIENTIST_DISCOVERY:
        entity, attribute, fwd_prompt, rev_prompt, aliases, accepted_fwd = entry
        key = (entity, attribute)
        if key in original_ids:
            print(f"  SKIP (already in originals): {entity} / {attribute}")
            continue
        candidates.append({
            "entity":         entity,
            "attribute":      attribute,
            "fwd_prompt":     fwd_prompt,
            "rev_prompt":     rev_prompt,
            "domain":         "scientist_discovery",
            "entity_aliases": aliases,
            "accepted_fwd":   accepted_fwd,
            "original":       False,
            "tier":           "new",
        })
        n_scientist += 1

    return candidates, n_inventor, n_scientist


def main():
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    candidates, n_inventor, n_scientist = build_candidates()

    out_path = DATASETS_DIR / "expanded_candidates.json"
    with open(out_path, "w") as f:
        json.dump(candidates, f, indent=2)

    # Stats
    n_orig = sum(1 for c in candidates if c["original"])
    n_new  = sum(1 for c in candidates if not c["original"])
    inv_count = sum(1 for c in candidates if c["domain"] == "inventor_invention")
    sci_count = sum(1 for c in candidates if c["domain"] == "scientist_discovery")

    print(f"\nCandidate generation complete.")
    print(f"  Total candidates: {len(candidates)}")
    print(f"  Original (from minimal_pairs.json): {n_orig}")
    print(f"  New inventor-invention: {n_inventor}")
    print(f"  New scientist-discovery: {n_scientist}")
    print(f"  Total new: {n_new}")
    print(f"  Domain split: inventor_invention={inv_count}, scientist_discovery={sci_count}")
    print(f"  Saved to: {out_path}")


if __name__ == "__main__":
    main()
