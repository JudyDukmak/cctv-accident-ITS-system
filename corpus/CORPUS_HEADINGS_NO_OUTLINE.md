# Headings of 8 corpus documents without a usable PDF outline

Generated 2026-12-13 (read-only) from `corpus/text/v0.2/<doc_id>.jsonl` only. Pages are 1-based PDF page numbers (the `page` field), not printed page numbers.

**Method 1 – table of contents.** A page counts as a table-of-contents page in the corpus if one of its lines starts with "Contents" or "Table of Contents", or if 3 or more of its lines look like contents entries (a title followed by dot leaders or spaces and a page number). Its chapter and section lines would be copied with the page each points to.

**Method 2 – heading-like lines** (used when Method 1 finds no contents lines). Every non-empty line shorter than 80 characters is checked, stripped of leading and trailing spaces, and listed word for word if it matches one of these rules:

- **L (labelled):** the whole line is `Chapter|Section|Part|Appendix|Annex|Article` (any of these capitalisations: Title or UPPER) followed by a number, a single capital letter or a Roman numeral, optionally followed by a full stop.
- **N (numbered):** the line starts with a number of 1–2 digits, optionally followed by `.n` parts (e.g. `3`, `3.2`, `13.10`), then a space and a capital letter. It must not end with `.` `,` `;` or `:`. A number followed directly by a full stop (`1. …`, list items and form boxes) does not count.
- **C (all capitals):** the line has no lower-case letter, has at least one word of 3+ letters only, and does not end with `.` or `,`. A run of 3 or more consecutive all-capital lines is treated as body text set in capitals (for example a legal notice) and is not listed.

These rules are mechanical. They also catch some lines that are not headings, such as footnotes, numbered paragraphs in two-column text and figure labels. Nothing was removed by hand. The *next line* column shows the following non-empty line of the same page word for word, only as context (for example the second half of a heading that wraps); it is not part of the listed line.

## Summary

| doc_id | pages in corpus | method | lines listed |
|---|---:|---|---:|
| TIM-HB-2010 | 108 | Method 2 (heading-like lines) | 66 |
| ICS-GUIDE-2006 | 60 | Method 2 (heading-like lines) | 7 |
| CEDR-TIM-2011 | 82 | Method 2 (heading-like lines) | 57 |
| VIDEO-SHARE-2021 | 2 | Method 2 (heading-like lines) | 2 |
| EDC6-CAD-2022 | 2 | Method 2 (heading-like lines) | 3 |
| NUG-2007 | 2 | Method 2 (heading-like lines) | 8 |
| WHO-GP-2021 | 33 | Method 2 (heading-like lines) | 15 |
| EU-886-2013 | 5 | Method 2 (heading-like lines) | 13 |

## TIM-HB-2010

**Method used: Method 2 (heading-like lines).**

Page 11 is a table-of-contents page in the corpus, but its whole extracted text is: "Table of Contents January 2010". No contents entries are in the extracted text of this page, so there are no contents lines to copy and Method 2 is used.
Page 12 is a table-of-contents page in the corpus, but its whole extracted text is: "Table of Contents January 2010". No contents entries are in the extracted text of this page, so there are no contents lines to copy and Method 2 is used.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 1 | C | TRAFFIC INCIDENT MANAGEMENT HANDBOOK |  |
| 3 | C | NOTICE | This document is disseminated under the sponsorship of the U.S. Department of |
| 5 | C | QUALITY ASSURANCE STATEMENT | The Federal Highway Administration (FHWA) provides high-quality information |
| 19 | N | 1 Introduction to Traffic Incident Management | 1.1 Introduction |
| 19 | N | 1.1 Introduction | For more than 20 years, transportation, public safety and private sector professionals have |
| 19 | N | 1.2 What’s at Stake | In 2006, the U.S. Department of Transportation (USDOT) announced the “National Strategy to |
| 21 | N | 1.3 Traffic Incident Management: A Timeline for Progress | TIM program progress has evolved over two decades and has benefited from a series of national |
| 21 | N | 1.3.1 National Incident Management Coalition | As one of the earliest formal TIM initiatives, the National Incident Management Coalition’s |
| 21 | N | 1.3.2 National Highway Institute Training | Initiated in 1998 and ongoing currently, the National Highway Institute’s (NHI) Managing Traffic |
| 21 | N | 1.3.3 National Conference on Traffic Incident Management | In 2002, several key NIMC organizations convened the National Conference on Traffic Incident |
| 22 | N | 1.3.4 National Traffic Incident Management Coalition | A direct outcome of the 2002 National Conference, the American Association of State Highway |
| 24 | N | 1.3.5 Traffic Incident Management Self-Assessment | In 2002, FHWA developed of a method to measure TIM program performance and identify |
| 24 | L | Section 4.2.3 | Response and Clearance Does the TIM Program…? |
| 25 | N | 1.3.6 Traffic Incident Management Performance Measures Focus States Initiative | In 2005, FHWA identified 11 States to participate in an initiative to develop and test TIM programlevel performance measures. The TIM Performance Measures Focus States Initiative (TIM PM |
| 25 | N | 1.4 Traffic Incident Management Redefined | The 2000 TIM Handbook defined an “incident” as |
| 27 | N | 1.5 Traffic Incident Management Stakeholders | As the definition and scope of TIM has evolved, so too has the list of key TIM stakeholders. Table |
| 27 | N | 1.6 A Handbook for Today’s Traffic Incident Management | Much has changed for TIM practitioners over the last 15 years: |
| 28 | N | 1.7 What to Expect | With a focus on preparing the next generation of TIM professionals, the 2010 TIM Handbook is |
| 28 | N | 1.8 Want to Know More? | For additional resources and information, please view the items listed in the following resource guide. |
| 31 | N | 2 TIM Strategic Program Elements | 2.1 Introduction |
| 31 | N | 2.1 Introduction | The Traffic Incident Management (TIM) Strategic Program Elements are those that form a |
| 31 | N | 2.2 Formalized TIM Programs | The need for formalized TIM programs has been building steadily in recent years. Early TIM |
| 31 | N | 2.2.1 Evolution through NIMS | The National Incident Management System (NIMS)18 requirements clearly articulate a need for |
| 32 | N | 2.2.2 State Strategic Highway Safety Plans | With the enactment of the 2005 Surface Transportation reauthorization—Safe, Accountable, |
| 33 | N | 2.2.3 NTIMC TIM Program Guidance | Strategy #1 of the National Traffic Incident Vehicle |
| 35 | C | NTIMC TIM | Utah Washington Wisconsin |
| 36 | C | NTIMC TIM | Utah |
| 37 | N | 2.2.4 Starting Small | Many States find success by initially implementing a TIM program from a local or regional |
| 38 | N | 2.3 Multi-Agency TIM Teams/Task Forces | With few exceptions, TIM programs start with the coordinating of incident response efforts by |
| 39 | N | 2.3.1 Team Membership | While TIM team members generally represent traditional responder groups, the more successful |
| 40 | N | 2.3.2 TIM Team/Task Force Activities | When TIM teams first convene, the initial meetings often are used to familiarize team members |
| 41 | N | 2.4 TIM Performance Measurement | Performance measurement is essential to leverage limited resources. To determine the program’s |
| 41 | N | 2.4.1 TIM PM FSI – Measures to Track | FHWA recognizes both the crucial role of and challenges presented |
| 41 | N | 29 TIM-specific performance measures (Table 2-6) and worked to create | standard definitions of core incident management terms. North Carolina |
| 42 | C | TIM PM FSI | State Tests of National TIM |
| 42 | C | TIM PM FSI | Phase III |
| 48 | N | 2.5 Additional Resources | The guidance provided in this chapter is intended to help States develop and maintain a |
| 51 | N | 3 TIM Tactical Program Elements | 3.1 Introduction |
| 51 | N | 3.1 Introduction | The impact of traffic incidents on highway operations and safety is well documented as noted in |
| 52 | N | 3.2 Response and Clearance Policies and Procedures | Since the very first traffic incident, there has been traffic incident response. Over time, policies |
| 52 | N | 3.2.1 Responder Roles and Responsibilities | Chapter 1 identifies and separates TIM stakeholders into four discrete categories: traditional |
| 54 | N | 3.2.2 Incident Command System/Unified Command | How responders execute their respective roles and responsibilities at the incident scene is a |
| 59 | C | UNIFIED COMMAND | Federal, State, & Local Officials |
| 61 | N | 3.2.3 Resource Typing and Identification | ICS and UC provide the structure and framework for incident responders to execute their |
| 62 | N | 3.2.4 Fatal Incidents | When an incident involves one or more fatalities, protocol dictates that additional steps are taken |
| 63 | N | 3.2.5 Safe, Quick Clearance Laws and Policies | Safe, quick clearance (SQC)65 is defined as “…the practice of rapidly and safely removing |
| 71 | N | 3.2.6 Full Function Service Patrols for Incident Response | Traditionally, Service Patrol programs have offered only motorist assistance83— in itself an |
| 75 | N | 3.3 Responder and Motorist Safety | The impacts of traffic incidents on responder and motorist safety are well documented as shown |
| 76 | N | 3.3.1 Move Over Laws | Move Over laws are one of three key safe, quick clearance laws (see section 3.2.5 Safe, Quick |
| 77 | N | 3.3.2 Protective Apparel | The use of high-visibility safety apparel by incident responders is a key element of enhancing |
| 79 | N | 3.3.3 Traffic Management/Vehicle Placement/Emergency Lighting | The primary goals of TIM-related traffic management, vehicle placement, and emergency lighting |
| 88 | N | 3.4 Additional Resources | The guidance provided in this chapter is intended to help States develop and maintain a |
| 91 | N | 4 TIM Program Support – Communications and | Information Exchange |
| 91 | N | 4.1 Introduction | This chapter summarizes operational, tactical, and institutional support to effective |
| 92 | N | 4.2 Background | The U.S. Department of Homeland Security’s (DHS) NIMS describes four levels of incident-related |
| 95 | N | 4.3 Support to TIM Communications and Information Exchange | 4.3.1 Operational Support |
| 95 | N | 4.3.1 Operational Support | This section presents an overview of operational centers that support communications and |
| 97 | N | 4.3.2 Technical Support | ITS Support |
| 102 | N | 4.3.3 Institutional Support for Communications and Information Exchange | Technical integration of key information systems is a critical element of interoperability, but it |
| 103 | N | 4.4 Challenges and Solutions to Real-Time Communications and | Information Exchange |
| 106 | N | 4.5 Supporting Policy and Guidance | To activate multi-disciplinary response resources, the exchange of information between agencies |
| 106 | N | 4.5.1 National Policy | At the national level, Safe, Accountable, Flexible, Efficient Transportation Equity Act: A Legacy |
| 108 | N | 4.5.2 National Association Support and Policy | TIM stakeholders also broadly affirm the importance of information exchange. Following are |
| 110 | N | 4.5.3 State and Local Policies | Numerous examples of State and local policies and procedures affirm the importance of |
| 111 | N | 4.6 Want to Know More? | For additional resources and information, please view the items listed in the following |
| 116 | C | CONTACT INFORMATION | For additional information on this handbook, contact: |

## ICS-GUIDE-2006

**Method used: Method 2 (heading-like lines).**

No table-of-contents page among the 60 pages in the corpus.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 7 | C | CHAPTER | Introduction |
| 15 | C | CHAPTER | ICS Organizational |
| 31 | C | CHAPTER | Unified Command |
| 36 | L | CHAPTER 4 | Advance Planning |
| 37 | C | ICS | control procedures |
| 47 | C | CHAPTER | Implementation |
| 58 | L | CHAPTER 6 | Final Words |

## CEDR-TIM-2011

**Method used: Method 2 (heading-like lines).**

No table-of-contents page among the 82 pages in the corpus.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 7 | N | 1 Introduction to incident management | What is traffic incident management? |
| 10 | N | 2 Content of task group 13's report and deliverables | 2.1 This part of the CEDR task 13 final report is a conventional task report that describes the |
| 11 | N | 3 Task 13: group and project | 3.1 This whole document is the final deliverable from CEDR Strategic Plan 2 task group 13 |
| 11 | N | 4 Formerly Vägverket (prior to the incorporation of rail transport) |  |
| 12 | N | 4 Strategy and methodology | 4.1 The strategy originally developed by SP1 task group 05 consists of six points: |
| 13 | N | 5 Results and issues | Survey response |
| 21 | N | 6 Ways forward | Dissemination of best practice |
| 24 | N | 7 Conclusions and recommendations | 7.1 This whole document is intended as a manual of best practice on incident management |
| 25 | N | 8 Acknowledgments | 8.1 This work forms part of CEDR's 2nd Strategic Plan, within Thematic Domain Operation's |
| 26 | L | APPENDIX A | Framework guide for traffic incident management |
| 27 | N | 9 NRAs' responsibilities, coverage, and levels of service | NRAs' incident management responsibilities vary from country to country, falling broadly into |
| 29 | N | 10 TIM phases and their objectives | The management of an incident can be broken down into a cyclic sequence of phases, |
| 30 | L | Appendix B. |  |
| 31 | N | 11 Check-lists for essential first actions | Mnemonics and memorable lists can be helpful to people working under pressure, to ensure |
| 31 | N | 11.1 Essential actions, information, and 11.2 The IIMARCH acronym may help to | provision are summed up in the mnemonic structure the command organisation and the |
| 32 | N | 12 On-line and off-line components | The components of TIM are the identifiable aspects of TIM practice and TIM preparedness. |
| 34 | N | 13 Supporting organisations and systems | Incident management can be viewed as a single type of intervention. However, unlike other |
| 34 | N | 13.2 Formal inter-responder | agreements: while these are always |
| 34 | N | 13.3 Traffic information and the | media: it may be helpful to make |
| 35 | N | 13.6 Incident protection vehicles (IPV/ | Botsabsorber (NL)) or buffer vehicles act as a |
| 35 | N | 13.7 Incident screens have been found to be | effective in reducing so-called 'rubbernecking' on both |
| 35 | N | 13.8 Incident support units (ISU): the NRA staff or | accredited contractors with vehicles and equipment |
| 35 | N | 13.9 Laser scanners and GNSS location devices | Fig. 13: Incident screen (UK) |
| 35 | N | 13.10 Standardised digital comms: among | responders, such as TETRA (Airwave), or between |
| 36 | N | 13.11 Location marker sign: mainly intended for | the public, location marker signs identify the exact |
| 36 | N | 13.12 Incident prevention measures can be | Fig. 17: TETRA digital radio set |
| 36 | N | 13.13 Fresnel lenses for LGVs: thin lenses which | can be fitted to the 'passenger' window on LGVs6, |
| 36 | N | 13.14 Statistics collection: management | information and data is important when determining |
| 37 | N | 14 Critical timeline of responses | Duration of incidents and response phases |
| 40 | N | 15 Experience in scene management and recovery | Facilitating access to the incident scene |
| 42 | N | 16 Special incident management techniques | 16.1 In addition to the immediate actions described above, some techniques can be used to |
| 42 | N | 16.5 This procedure enables | emergency responders to |
| 42 | N | 16.6 This technique enables trapped | traffic on a motorway to be turned |
| 43 | N | 17 Training and exercises | Crucially, incident management depends on the coordination of a number of different players |
| 45 | N | 18 General performance indicators | It is rarely possible to measure traffic management interventions against fixed benchmarks. |
| 46 | L | APPENDIX B | Concepts for effective traffic incident |
| 47 | N | 19 International best practice in incident management | Europe: EasyWay's TIM Guideline |
| 48 | N | 19.3 Although many countries outside Europe have developed incident management | practices (including Australia, which contributed to the CEDR survey), the USA is of particular |
| 50 | N | 20 Response time targets | 20.1 Many countries have formal agreements or contracts specifying target or maximum |
| 52 | N | 21 Safety, casualties, and causes | An important part of dealing with any emergency is to act in such a way as to make the |
| 53 | N | 21.2 Persons who are able to leave their vehicles should do so and move off the | carriageway, up an embankment if there is one, or to a safe distance downstream of protection |
| 56 | N | 22 Economic cost and congestion | The economic cost of fatal and injury accidents |
| 60 | N | 23 Incident prevention measures | 23.1 Incident prevention measures identified in the CEDR TIM survey are shown below. The |
| 60 | N | 23.2 Current and planned use of measures in primary incident prevention | Fig. 35: Current and planned use of measures in primary incident prevention |
| 61 | N | 23.3 Current and planned use of measures in prevention of secondary incidents | Fig. 36: Current and planned use of measures in prevention of secondary incidents |
| 61 | N | 24 Governance, strategy, assurance, and other factors | Incident management takes place within the context of political, institutional, social, and |
| 62 | N | 24.6 This concept is more pro-active than quality assurance, which means having | mechanisms for systematic monitoring and evaluation within processes. It includes a degree of |
| 65 | L | APPENDIX C | Developing capability as a traffic incident |
| 66 | N | 25 TIM in the wider context of Europe and the ITS Action Plan and Directive | There are common aims and objectives within Europe, but it is impractical to be |
| 66 | N | 25.1 The EC's ITS Directive 2008/0263, which has been adopted by the European | Parliament, does not specifically mention incidents or accidents, but gives priority to harmonised |
| 67 | N | 2 ITS and TIS deployment on main TERN corridors | 3 the embracing of the ITS Action Plan and stakeholder concerns |
| 68 | N | 26 Developing capability as an incident manager | Fig. 41, which also appears in the main report, combines NRAs' responsibility (as |
| 72 | N | 27 Setting up supporting organisations and systems | Various organisations may be set up or employed by NRAs to perform specific functions. |
| 76 | L | APPENDIX D | Definitions and references |
| 77 | N | 28 Definitions | Term Definition in the context of traffic incident management |
| 81 | N | 29 References | Brubaker P (2010). Now and then. ITS International, July/August 2010. |
| 84 | C | FR – 92055 PARIS – LA DEFENSE | Tel. : + 33 (0)1 40 81 36 87 Fax : + 33 (0)1 40 81 99 16 |

## VIDEO-SHARE-2021

**Method used: Method 2 (heading-like lines).**

No table-of-contents page among the 2 pages in the corpus.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 1 | C | VIDEO SHARING TECHNOLOGY ENHANC | A picture is worth a thousand words, especially in the |
| 1 | C | ES TRAFFIC INCIDENT MANAGEMENT | on safety and their on-scene duties. Pan, tilt, and zoom |

## EDC6-CAD-2022

**Method used: Method 2 (heading-like lines).**

No table-of-contents page among the 2 pages in the corpus.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 1 | C | COMPUTER-AIDED DISPATCH INTEGRA | Public safety agencies, like law enforcement, use |
| 1 | C | TION | notifications to fully-integrated data exchanges. |
| 2 | N | 1 Please consult the FHWA primer entitled, “Integrating Computer Aided Dispatch | Data with Traffic Management Centers, August 2020, FHWA-HOP-20-064. |

## NUG-2007

**Method used: Method 2 (heading-like lines).**

No table-of-contents page among the 2 pages in the corpus.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 1 | C | WHAT IS THE NATIONAL UNIFIED GOAL? | The Traffi c Incident Management National Unifi ed |
| 1 | C | COMMITMENT STATEMENT | The NTIMC is committed to working together to |
| 1 | C | HOW WILL THE GOAL BE ACHIEVED? | NTIMC will achieve the three major objectives of |
| 1 | C | CROSS-CUTTING STRATEGIES | ■ Strategy 1. TIM Partnerships and Programs. Traffi c |
| 2 | C | OBJECTIVE 1: RESPONDER SAFETY | ■ Strategy 7. Recommended Practices for |
| 2 | C | OBJECTIVE 2: SAFE, QUICK CLEARANCE | ■ Strategy 10. Multidisciplinary TIM Procedures. |
| 2 | C | OBJECTIVE 3: PROMPT, RELIABLE | INCIDENT COMMUNICATIONS |
| 2 | C | INCIDENT COMMUNICATIONS | ■ Strategy 13. Multidisciplinary Communications |

## WHO-GP-2021

**Method used: Method 2 (heading-like lines).**

No table-of-contents page among the 33 pages in the corpus.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 4 | C | SAFE SYSTEM | APPROACH |
| 4 | C | APPROACH | Multimodal transport |
| 5 | C | LEAST | period |
| 5 | C | APPROACH | ? |
| 5 | C | DECADE OF ACTION FOR ROAD SAFETY 2021-2030 |  |
| 6 | C | INTRODUCTION | Road safety – |
| 8 | L | PART I | Vision for the |
| 10 | L | PART II | Recommende |
| 18 | L | PART III | Requirements |
| 24 | L | PART IV | Shared respo |
| 28 | L | PART V | Monitoring an |
| 30 | L | PART VI | So |
| 31 | L | ANNEX I | Key information resources |
| 33 | L | ANNEX II | Voluntary performance targets for road safety risk factors and |
| 34 | L | ANNEX III | Inland transport committee recommendations for enhancing |

## EU-886-2013

**Method used: Method 2 (heading-like lines).**

No table-of-contents page among the 5 pages in the corpus.

| PDF page | rule | line (word for word) | next line (context only) |
|---:|:---:|---|---|
| 1 | C | COMMISSION DELEGATED R | of 15 M |
| 2 | C | HAS ADOPTED THIS REGULATION: | Article 1 |
| 2 | L | Article 1 | Subject matter and scope |
| 3 | L | Article 2 | Definitions |
| 3 | L | Article 3 | List of road safety-related events or conditions |
| 3 | L | Article 4 | Information content |
| 4 | L | Article 5 | Provision of the information service |
| 4 | L | Article 6 | Detection of events or conditions and collection of data |
| 4 | L | Article 7 | Availability, exchange and reuse of data |
| 4 | L | Article 8 | Dissemination of information |
| 4 | L | Article 9 | Assessment of compliance with requirements |
| 5 | L | Article 10 | Follow-up |
| 5 | L | Article 11 | Entry into force and application |

