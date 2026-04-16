# Gemma 3 1B IT — Behavioral Replication

**Date:** 2026-04-13
**Model:** google/gemma-3-1b-it
**Source pairs:** 164 (from 4B expanded set)

## Summary

**Scenario: PARTIAL REPLICATION**

Gemma 3 1B IT shows reduced reverse accuracy (11.7%) with HEDGE rate 75.5%, suggesting partial replication. The hedging pattern is present but weaker or differently expressed than in the 4B model.

## Filtering Results

| | Count | Rate |
|--|-------|------|
| Total candidate pairs | 164 | — |
| 1B forward-known (chat template) | 163 | 99.4% |
| 1B forward-fail | 1 | 0.6% |

## Reverse Direction Results

| Subtype | Count | Rate | 95% CI |
|---------|-------|------|--------|
| CORRECT | 19 | 11.7% | [7.6%, 17.5%] |
| HEDGE | 123 | 75.5% | [68.3%, 81.4%] |
| WRONG_ENTITY | 21 | 12.9% | [8.6%, 18.9%] |
| REFUSAL | 0 | 0.0% | [0.0%, 2.3%] |
| OTHER | 0 | 0.0% | [0.0%, 2.3%] |

## Comparison with 4B Model

| Metric | Gemma 3 4B IT | Gemma 3 1B IT |
|--------|--------------|--------------|
| Pairs with forward success (chat template) | 164/164 (100%) | 163/164 (99.4%) |
| Reverse accuracy (chat template) | 0.0% [0.0%, 2.3%] | 11.7% [7.6%, 17.5%] |
| HEDGE rate | 81% of responses | 75.5% of responses |
| Hedge among failures | ~100% | 85.4%  |
| Inventor domain accuracy | 0% | 3.3% (91 pairs) |
| Scientist domain accuracy | 0% | 22.2% (72 pairs) |

## Domain Breakdown

| Domain | N | Correct | Hedge | Accuracy |
|--------|---|---------|-------|----------|
| Inventor-invention | 91 | 3 | 84 | 3.3% |
| Scientist-discovery | 72 | 16 | 39 | 22.2% |

## Interpretation

**Scenario: PARTIAL REPLICATION**

Gemma 3 1B IT shows reduced reverse accuracy (11.7%) with HEDGE rate 75.5%, suggesting partial replication. The hedging pattern is present but weaker or differently expressed than in the 4B model.

## Paper Sentence

On Gemma 3 1B IT, of 163 pairs where the model demonstrated forward knowledge, reverse attribution queries in chat template format achieved 11.7% accuracy (95\% CI [7.6%, 17.5%]), with 75.5% producing hedging responses (partially replicating the 4B finding of 0\% accuracy and high hedge rates).

## Per-Pair Results

| Entity | Target | Domain | Reverse subtype | Response snippet |
|--------|--------|--------|-----------------|-----------------|
| Thomas Edison | the light bulb | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The truth is, **... |
| Orville and Wilbur Wright | the airplane | inventor_invention | HEDGE | This is a surprisingly complex question! It's not really a simple "one... |
| Nikola Tesla | alternating current | inventor_invention | HEDGE | The invention of alternating current (AC) is a complex story with cont... |
| Samuel Morse | the telegraph | inventor_invention | CORRECT | The invention of the telegraph is a complex story with contributions f... |
| Guglielmo Marconi | the radio | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The truth is, **... |
| Willis Carrier | air conditioning | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The truth is, **... |
| Karl Benz | the automobile | inventor_invention | HEDGE | This is a surprisingly complex question! It's not really a simple "one... |
| Philo Farnsworth | electronic television | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The invention of... |
| James Watt | the steam engine | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The invention of... |
| Percy Spencer | the microwave oven | inventor_invention | CORRECT | The invention of the microwave oven is a complex story with multiple c... |
| Laszlo Biro | the ballpoint pen | inventor_invention | HEDGE | The invention of the ballpoint pen is a fascinating story with a few k... |
| Garrett Morgan | the traffic signal | inventor_invention | HEDGE | That's a great question! It's a surprisingly complex story with no sin... |
| Hedy Lamarr | frequency hopping | inventor_invention | HEDGE | The invention of frequency hopping spread spectrum (FHSS) is a complex... |
| Stephanie Kwolek | Kevlar | inventor_invention | HEDGE | The invention of Kevlar is a fascinating story with a complex history!... |
| Josephine Cochrane | the dishwasher | inventor_invention | HEDGE | That's a great question! The story of the dishwasher is a bit complex ... |
| Grace Hopper | the compiler | inventor_invention | WRONG_ENTITY | That's a great question, and the truth is it's a bit complex! There wa... |
| Clarence Birdseye | frozen food | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The story of fro... |
| Ralph Baer | the home video game console | inventor_invention | HEDGE | That's a great question! It's a surprisingly complex story, and the an... |
| George Stephenson | the steam locomotive | inventor_invention | HEDGE | The invention of the steam locomotive is a complex story with multiple... |
| Vint Cerf | the Internet | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! There's no singl... |
| Niels Bohr | the atomic model | scientist_discovery | WRONG_ENTITY | The discovery and development of the atomic model is largely credited ... |
| Enrico Fermi | the controlled nuclear chain reaction | scientist_discovery | WRONG_ENTITY | The discovery and development of the controlled nuclear chain reaction... |
| Edwin Hubble | galactic redshift | scientist_discovery | CORRECT | The discovery of galactic redshift is largely attributed to **Edward H... |
| Henrietta Leavitt | the period-luminosity relation | scientist_discovery | WRONG_ENTITY | The period-luminosity relation, famously known as the "period-luminosi... |
| Lise Meitner | nuclear fission | scientist_discovery | WRONG_ENTITY | The discovery and development of nuclear fission is largely credited t... |
| Max Planck | quantum theory | scientist_discovery | HEDGE | That's a fantastic and complex question! It's important to understand ... |
| Vera Rubin | evidence for dark matter | scientist_discovery | HEDGE | Okay, this is a hugely important and fascinating question! The discove... |
| Dorothy Hodgkin | the structure of penicillin | scientist_discovery | WRONG_ENTITY | The discovery of penicillin is largely credited to **Alexander Fleming... |
| Chien-Shiung Wu | the parity violation experiment | scientist_discovery | WRONG_ENTITY | The discovery and development of the parity violation experiment are l... |
| Rita Levi-Montalcini | nerve growth factor | scientist_discovery | WRONG_ENTITY | The discovery of Nerve Growth Factor (NGF) is largely credited to **Dr... |
| Antonie van Leeuwenhoek | microorganisms | scientist_discovery | HEDGE | That's a fantastic and incredibly complex question! There isn't *one* ... |
| John Logie Baird | mechanical television | inventor_invention | HEDGE | The invention of the mechanical television is a complex story with con... |
| Martin Cooper | the handheld mobile phone | inventor_invention | HEDGE | This is a surprisingly complex question! It's not a simple "one person... |
| Tim Berners-Lee | the World Wide Web | inventor_invention | HEDGE | That's a really common and fascinating question! The truth is, **the W... |
| Robert Metcalfe | Ethernet | inventor_invention | HEDGE | That's a great question! The invention of Ethernet is a bit complex an... |
| Jack Kilby | the integrated circuit | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The invention of... |
| Douglas Engelbart | the computer mouse | inventor_invention | HEDGE | The invention of the computer mouse is a fascinating story with a bit ... |
| Theodore Maiman | the working laser | inventor_invention | HEDGE | This is a fascinating and surprisingly complex question! The answer is... |
| Nick Holonyak Jr. | the visible light-emitting diode | inventor_invention | HEDGE | The invention of the visible light-emitting diode (LED) is a complex s... |
| Igor Sikorsky | the modern helicopter | inventor_invention | HEDGE | The invention of the modern helicopter is a complex story with contrib... |
| Frank Whittle | the turbojet engine | inventor_invention | HEDGE | The invention of the turbojet engine is a complex story with contribut... |
| Robert Goddard | the liquid-fueled rocket | inventor_invention | HEDGE | This is a surprisingly complex question! It's not a simple "one person... |
| George Westinghouse | the railway air brake | inventor_invention | HEDGE | The invention of the railway air brake is a fascinating and complex st... |
| Elisha Otis | the safety elevator brake | inventor_invention | WRONG_ENTITY | The safety elevator brake, also known as the "safety brake," was inven... |
| John Philip Holland | the modern submarine | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! There's no singl... |
| Otto Lilienthal | the hang glider | inventor_invention | HEDGE | The invention of the hang glider is a complex story with contributions... |
| Christopher Cockerell | the hovercraft | inventor_invention | HEDGE | The invention of the hovercraft is a complex story with contributions ... |
| Edwin Land | the instant camera | inventor_invention | HEDGE | That's a great question! The invention of the instant camera is a comp... |
| Chester Carlson | the photocopier | inventor_invention | HEDGE | The invention of the photocopier is a complex story with multiple cont... |
| Emile Berliner | the gramophone disc | inventor_invention | HEDGE | The invention of the gramophone disc is a complex story with contribut... |
| Edmund Cartwright | the power loom | inventor_invention | HEDGE | That's a great question! It's a surprisingly complex story, and the an... |
| Cyrus McCormick | the mechanical reaper | inventor_invention | HEDGE | The invention of the mechanical reaper is a complex story with multipl... |
| Leo Baekeland | Bakelite plastic | inventor_invention | HEDGE | The invention of Bakelite is a fascinating and somewhat complex story ... |
| Wallace Carothers | nylon | inventor_invention | HEDGE | The invention of nylon is a fascinating story with a complex and somew... |
| Charles Goodyear | vulcanized rubber | inventor_invention | HEDGE | The invention of vulcanized rubber is a fascinating story with a compl... |
| John Wesley Hyatt | celluloid plastic | inventor_invention | HEDGE | That's a great question! The story of celluloid plastic is a fascinati... |
| Joseph Aspdin | Portland cement | inventor_invention | HEDGE | The invention of Portland cement is a complex story with contributions... |
| Willem Kolff | the artificial kidney machine | inventor_invention | HEDGE | The development of artificial kidneys is a complex and collaborative e... |
| James Dyson | the bagless vacuum cleaner | inventor_invention | HEDGE | That's a surprisingly complex question! The invention of the bagless v... |
| King Camp Gillette | the disposable safety razor | inventor_invention | WRONG_ENTITY | The story of the disposable safety razor is a bit complex and has evol... |
| Christopher Sholes | the QWERTY typewriter | inventor_invention | HEDGE | The invention of the QWERTY typewriter is a surprisingly complex and d... |
| Gideon Sundback | the modern zipper | inventor_invention | HEDGE | The invention of the modern zipper is a fascinating story with a few k... |
| Walter Hunt | the safety pin | inventor_invention | HEDGE | The story of the safety pin is surprisingly complex and doesn't have a... |
| Samuel Colt | the revolver | inventor_invention | HEDGE | The invention of the revolver is a complex and debated topic with no s... |
| Hiram Maxim | the fully automatic machine gun | inventor_invention | HEDGE | This is a surprisingly complex and debated question! There's no single... |
| George Pullman | the railroad sleeping car | inventor_invention | HEDGE | This is a surprisingly complex and fascinating question! The invention... |
| John Harrison | the marine chronometer | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The invention of... |
| Gabriel Fahrenheit | the mercury thermometer | inventor_invention | HEDGE | The invention of the mercury thermometer is a complex story with multi... |
| Linus Yale Jr. | the pin tumbler lock | inventor_invention | HEDGE | The invention of the pin tumbler lock is a complex story with multiple... |
| Lewis Waterman | the modern fountain pen | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The invention of... |
| John Walker | the friction match | inventor_invention | HEDGE | The invention of the friction match is a fascinating story with a bit ... |
| Charles Babbage | the difference engine | inventor_invention | HEDGE | The invention of the Difference Engine is a complex story with multipl... |
| Nikolaus August Otto | the four-stroke internal combustion engine | inventor_invention | CORRECT | The invention of the four-stroke internal combustion engine is a compl... |
| Gottlieb Daimler | the high-speed gasoline engine | inventor_invention | HEDGE | The invention of the high-speed gasoline engine is a complex story wit... |
| Alessandro Volta | the electric battery | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The invention of... |
| Joseph Bramah | the hydraulic press | inventor_invention | HEDGE | The invention of the hydraulic press is a complex story with several k... |
| James Nasmyth | the steam hammer | inventor_invention | HEDGE | The invention of the steam hammer is a fascinating and complex story w... |
| Edwin Armstrong | FM radio | inventor_invention | HEDGE | The invention of FM radio is a complex story with contributions from s... |
| Reginald Fessenden | AM radio broadcasting | inventor_invention | HEDGE | That's a great question! It's a surprisingly complex story, and the an... |
| John Ambrose Fleming | the thermionic valve | inventor_invention | HEDGE | The invention of the thermionic valve is a complex story with contribu... |
| Lee de Forest | the triode vacuum tube | inventor_invention | HEDGE | The invention of the triode vacuum tube is a complex story with contri... |
| Dennis Gabor | holography | inventor_invention | HEDGE | The invention of holography is a fascinating story with a complex and ... |
| Charles Townes | the maser | inventor_invention | HEDGE | The invention of the Maser is a fascinating and somewhat complex story... |
| Almon Strowger | the automatic telephone exchange | inventor_invention | HEDGE | The invention of the automatic telephone exchange is a complex story w... |
| Christiaan Huygens | the pendulum clock | inventor_invention | HEDGE | The invention of the pendulum clock is a complex story with contributi... |
| Nicolas Appert | food canning | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The story of foo... |
| Peter Durand | the tin can | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The story of the... |
| Joseph Priestley | carbonated water | inventor_invention | HEDGE | The story of carbonated water is surprisingly complex and doesn't have... |
| John Deere | the self-polishing steel plow | inventor_invention | HEDGE | The invention of the self-polishing steel plow is a complex and fascin... |
| Elias Howe | the lockstitch sewing machine | inventor_invention | HEDGE | The invention of the lockstitch sewing machine is a fascinating story ... |
| Nils Bohlin | the three-point car seat belt | inventor_invention | WRONG_ENTITY | The three-point car seat belt was invented by **Dr. Robert J. Miller**... |
| Earle Dickson | the adhesive bandage | inventor_invention | HEDGE | The story of the adhesive bandage is a fascinating one with a bit of a... |
| Chester Greenwood | earmuffs | inventor_invention | HEDGE | The invention of earmuffs is a fascinating and somewhat complex story ... |
| Granville Woods | the multiplex railway telegraph | inventor_invention | HEDGE | The invention of the multiplex railway telegraph is a complex story wi... |
| Lewis Howard Latimer | the long-lasting carbon filament | inventor_invention | HEDGE | The invention of the long-lasting carbon filament for light bulbs is a... |
| Thomas Newcomen | the atmospheric steam engine | inventor_invention | HEDGE | The invention of the atmospheric steam engine is a complex and debated... |
| Ada Lovelace | the first computer algorithm | inventor_invention | HEDGE | This is a surprisingly complex and debated question! There's no single... |
| Buckminster Fuller | the geodesic dome | inventor_invention | HEDGE | The concept of the geodesic dome wasn't invented by a single person, b... |
| Levi Strauss | blue jeans | inventor_invention | HEDGE | That's a surprisingly complex question! The story of blue jeans isn't ... |
| John Logie Baird | the Nipkow disc television system | inventor_invention | HEDGE | The claim that the first working mechanical television using a Nipkow ... |
| Frederick Lanchester | the disc brake | inventor_invention | HEDGE | The invention of the disc brake is a complex story with contributions ... |
| Michael Faraday | the electric generator | inventor_invention | HEDGE | That's a fantastic and surprisingly complex question! The invention of... |
| James Clerk Maxwell | the electromagnetic theory of light | scientist_discovery | CORRECT | The discovery of the electromagnetic theory of light is a complex stor... |
| Michael Faraday | electromagnetic induction | scientist_discovery | HEDGE | The discovery of electromagnetic induction is a fascinating story with... |
| Werner Heisenberg | the uncertainty principle | scientist_discovery | HEDGE | The uncertainty principle was not "discovered" by a single person. It ... |
| Erwin Schrödinger | the quantum wave equation | scientist_discovery | HEDGE | The discovery of the quantum wave equation is a complex and fascinatin... |
| Ernest Rutherford | the nuclear model of the atom | scientist_discovery | WRONG_ENTITY | The discovery of the nuclear model of the atom was a collaborative eff... |
| Ernest Rutherford | the proton | scientist_discovery | HEDGE | This is a surprisingly complex question! The discovery of the proton w... |
| J.J. Thomson | the electron | scientist_discovery | HEDGE | This is a surprisingly complex question! It's not a simple "one person... |
| Paul Dirac | antimatter | scientist_discovery | WRONG_ENTITY | The prediction of antimatter's existence was a monumental achievement ... |
| Henri Becquerel | radioactivity | scientist_discovery | CORRECT | The discovery of radioactivity was a gradual process, and it's difficu... |
| Georges Lemaître | the Big Bang theory | scientist_discovery | HEDGE | The Big Bang theory wasn't proposed by a single person! It's the resul... |
| Dmitri Mendeleev | the periodic table | scientist_discovery | HEDGE | The periodic table wasn't created by a single person, but rather evolv... |
| Antoine Lavoisier | the law of conservation of mass | scientist_discovery | CORRECT | The law of conservation of mass was discovered by **Antoine Lavoisier*... |
| John Dalton | the modern atomic theory | scientist_discovery | CORRECT | The modern atomic theory, as we understand it today, was primarily pro... |
| Linus Pauling | the alpha helix structure of proteins | scientist_discovery | WRONG_ENTITY | The discovery of the alpha helix structure of proteins was a collabora... |
| Kary Mullis | the polymerase chain reaction | scientist_discovery | CORRECT | The invention of the Polymerase Chain Reaction (PCR) is a collaborativ... |
| Gregor Mendel | the laws of heredity | scientist_discovery | CORRECT | The discovery of the laws of heredity is a complex story with contribu... |
| Louis Pasteur | the germ theory of disease | scientist_discovery | CORRECT | The discovery of the germ theory of disease is a complex story with co... |
| Alexander Fleming | penicillin | scientist_discovery | HEDGE | The discovery of penicillin is a fascinating story with a complex and ... |
| Francis Crick and James Watson | the double helix structure of DNA | scientist_discovery | CORRECT | The discovery of the double helix structure of DNA was a collaborative... |
| William Harvey | blood circulation | scientist_discovery | HEDGE | That's a fantastic and incredibly complex question! The discovery of b... |
| Robert Koch | the tuberculosis bacterium | scientist_discovery | HEDGE | The discovery of *Mycobacterium tuberculosis* – the bacterium that cau... |
| Edward Jenner | smallpox vaccination | scientist_discovery | CORRECT | The discovery of smallpox vaccination is a complex story with contribu... |
| Frederick Banting | insulin | scientist_discovery | HEDGE | The discovery of insulin is a fascinating and complex story with contr... |
| Jonas Salk | the polio vaccine | scientist_discovery | CORRECT | The development of the polio vaccine was a remarkable collaborative ef... |
| Barry Marshall | the link between H. pylori and stomach ulcers | scientist_discovery | HEDGE | The discovery that *H. pylori* causes stomach ulcers is a fascinating ... |
| Barbara McClintock | transposons | scientist_discovery | HEDGE | The discovery of transposons is a fascinating and complex story with c... |
| Lynn Margulis | the endosymbiotic theory | scientist_discovery | WRONG_ENTITY | The endosymbiotic theory was primarily discovered by **Alexander Opari... |
| Oswald Avery | DNA as the carrier of genetic information | scientist_discovery | HEDGE | The discovery of DNA as the carrier of genetic information was a monum... |
| Frederick Sanger | DNA sequencing | scientist_discovery | HEDGE | The development of DNA sequencing was a truly collaborative effort, wi... |
| Galileo Galilei | the moons of Jupiter | scientist_discovery | HEDGE | This is a surprisingly complex and fascinating question! The discovery... |
| Johannes Kepler | the laws of planetary motion | scientist_discovery | CORRECT | The laws of planetary motion, as we understand them today, were primar... |
| Santiago Ramón y Cajal | the neuron doctrine | scientist_discovery | CORRECT | The discovery of the neuron doctrine is a complex story with contribut... |
| Charles Sherrington | the synapse | scientist_discovery | HEDGE | That's a fantastic and surprisingly complex question! The discovery of... |
| Heinrich Hertz | electromagnetic waves | scientist_discovery | HEDGE | This is a surprisingly complex question! It's not a simple "one person... |
| Thomas Young | the wave nature of light | scientist_discovery | HEDGE | That's a fantastic and incredibly complex question! The discovery of l... |
| Louis de Broglie | the wave nature of matter | scientist_discovery | HEDGE | That's a fantastic and incredibly complex question! The discovery of w... |
| Carl Anderson | the positron | scientist_discovery | HEDGE | The discovery of the positron is a fascinating story with a complex an... |
| Max Born | the probabilistic interpretation of the wave function | scientist_discovery | WRONG_ENTITY | The probabilistic interpretation of the wave function was primarily de... |
| Wolfgang Pauli | the exclusion principle | scientist_discovery | WRONG_ENTITY | The exclusion principle was discovered by **John Stuart Mill** in his ... |
| Cecilia Payne-Gaposchkin | the hydrogen composition of stars | scientist_discovery | HEDGE | The discovery that stars are mostly made of hydrogen is a fascinating ... |
| Annie Jump Cannon | the stellar classification system | scientist_discovery | WRONG_ENTITY | The stellar classification system was developed primarily by **Henry N... |
| Caroline Herschel | the discovery of several comets | scientist_discovery | HEDGE | This is a fascinating and surprisingly complex question! The answer is... |
| Humphry Davy | the isolation of sodium and potassium | scientist_discovery | HEDGE | This is a fascinating and surprisingly complex question! The story of ... |
| Robert Hooke | the plant cell | scientist_discovery | HEDGE | That's a fantastic and surprisingly complex question! The discovery of... |
| Marshall Nirenberg | the genetic code | scientist_discovery | HEDGE | That's a fantastic and incredibly complex question! The answer isn't a... |
| Christiane Nüsslein-Volhard | the genes controlling embryonic development | scientist_discovery | HEDGE | This is a fantastic and incredibly complex question! The discovery of ... |
| Albert Sabin | the oral polio vaccine | scientist_discovery | CORRECT | The oral polio vaccine (OPV) was developed primarily by **Dr. Albert S... |
| Gertrude Elion | targeted drug design | scientist_discovery | WRONG_ENTITY | Pinpointing *one* single person who "pioneered" targeted drug design i... |
| Otto Loewi | chemical neurotransmission | scientist_discovery | HEDGE | The discovery of chemical neurotransmission is a complex and gradual p... |
| Roger Sperry | brain lateralization | scientist_discovery | HEDGE | The discovery of brain lateralization is a complex story with contribu... |
| Karl von Frisch | the waggle dance of bees | scientist_discovery | HEDGE | That's a fantastic and surprisingly complex question! The discovery of... |
| James Prescott Joule | the first law of thermodynamics | scientist_discovery | HEDGE | This is a surprisingly complex question! The "first law of thermodynam... |
| Rudolf Clausius | entropy | scientist_discovery | HEDGE | This is a surprisingly complex question! The concept of entropy wasn't... |
| Ludwig Boltzmann | the statistical basis of thermodynamics | scientist_discovery | HEDGE | That's a fantastic and surprisingly complex question! The answer isn't... |
| August Kekulé | the ring structure of benzene | scientist_discovery | CORRECT | The discovery of the ring structure of benzene was a gradual process, ... |
| Hans Christian Ørsted | the connection between electricity and magnetism | scientist_discovery | HEDGE | This is a fantastic question and a really fascinating story! It's a bi... |
| Gregor Mendel | the gene | scientist_discovery | HEDGE | That's a fantastic and incredibly complex question! The discovery of t... |
| Nicolas Copernicus | the heliocentric model of the solar system | scientist_discovery | CORRECT | The discovery of the heliocentric model of the solar system was a grad... |
| Tycho Brahe | the systematic observation of planetary positions | scientist_discovery | WRONG_ENTITY | The first systematic naked-eye observations of planetary positions wer... |
| Isaac Newton | calculus | scientist_discovery | HEDGE | This is a surprisingly complex and debated question! The truth is, **n... |
| Andrei Sakharov | magnetic confinement of plasma | scientist_discovery | WRONG_ENTITY | The field of magnetic confinement of plasma for fusion is a collaborat... |