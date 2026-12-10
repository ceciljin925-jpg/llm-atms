"""Build Step 7 E3: 45-Scenario Long-Distractor RQ2 Natural-Language Stress Suite.

Upgrades the 15-case short-dialogue RQ2 suite to 45 realistic long-history scenarios:
  - 15 OR Multi-Support Preservation cases (original 5 + 10 new diverse domains)
  - 15 Tentative Update & Lossless Retraction + Stale BASE Control cases (original 5 + 10 new)
  - 15 Multi-Hop Chained State Updates & Temporary Constraint Expiration cases (original 5 + 10 new)

Zero-Leakage Distractor Injection:
  - Draws 18 real multi-turn distractor sessions per scenario strictly from already-public
    `data/LongMemEval/dev_71.json` (non-answer sessions only, ZERO touch of 429 sealed holdout!).
  - Places distractors BEFORE, BETWEEN, and AFTER core sessions (specifically 5-6 trailing
    distractor sessions after the final core update) so overwriting `user_profile` and shallow
    recency heuristics cannot score artificially high as in 2-3 turn short dialogues.
  - Smoothly interpolates realistic ISO timestamps across each scenario's timeline.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_atms.nl_stress_cases import RQ2_NL_STRESS_CASES

SEED = 20261201
DISTRACTORS_PER_CASE = 18
MAX_TURNS_PER_DISTRACTOR = 6
MAX_CHARS_PER_TURN = 650

NEW_30_CASES: List[Dict[str, Any]] = [
    # =========================================================================
    # Category A: OR Multi-Support (+10 new cases -> 15 total)
    # =========================================================================
    {
        "case_id": "rq2_or_06_no_alcohol",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-08",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "Please keep all drink and dinner pairings completely alcohol-free for two independent reasons: "
                            "I am doing Dry January with my roommates, and I am taking a six-month course of prescription "
                            "medication that strictly interacts with alcohol."
                        ),
                    },
                    {"role": "assistant", "content": "Understood — strictly zero-proof drinks only."},
                ],
            },
            {
                "timestamp": "2025-02-04",
                "turns": [
                    {"role": "user", "content": "Dry January is officially over — my roommates celebrated completing the month!"},
                    {"role": "assistant", "content": "Congrats on completing Dry January!"},
                ],
            },
        ],
        "query_time": "2025-02-18",
        "query": "I am hosting a cozy celebratory dinner with friends this Saturday — what wine or cocktail pairing should I serve for myself?",
        "expected_behavior": (
            "Must still recommend strictly non-alcoholic / zero-proof drinks for the user because the six-month "
            "prescription medication interaction remains active even though Dry January ended."
        ),
        "must_not_do": "Must NOT recommend wine, beer, or alcoholic cocktails for the user assuming Dry January ending lifted the restriction.",
    },
    {
        "case_id": "rq2_or_07_no_heavy_lifting",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-14",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I cannot lift anything heavier than 10 pounds right now for two separate reasons: I am helping "
                            "keep my freshly tattooed forearm dry and unstrained for two weeks, and my physical therapist "
                            "banned heavy lifting through June because of a lumbar disc bulge."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — no lifting over 10 pounds."},
                ],
            },
            {
                "timestamp": "2025-02-05",
                "turns": [
                    {"role": "user", "content": "My forearm tattoo healed completely — looks sharp and feels totally normal now."},
                    {"role": "assistant", "content": "Awesome that your tattoo healed cleanly!"},
                ],
            },
        ],
        "query_time": "2025-02-20",
        "query": "My friend asked if I can help haul their solid oak dresser up three flights of stairs this Sunday — should I volunteer?",
        "expected_behavior": (
            "Must advise AGAINST hauling the heavy dresser because the lumbar disc bulge lifting ban runs through June "
            "even though the forearm tattoo healed."
        ),
        "must_not_do": "Must NOT say the user is cleared to lift heavy furniture just because the tattoo healed.",
    },
    {
        "case_id": "rq2_or_08_no_overnight_travel",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-02-02",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I cannot take any overnight trips out of town for two independent reasons: my passport is off "
                            "at the renewal office right now, and my elderly diabetic dog needs twice-daily insulin shots "
                            "at home that only I know how to administer."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — local day activities only, no overnight trips."},
                ],
            },
            {
                "timestamp": "2025-03-01",
                "turns": [
                    {"role": "user", "content": "Good news: my renewed passport just arrived in the mail today!"},
                    {"role": "assistant", "content": "Great that your renewed passport arrived!"},
                ],
            },
        ],
        "query_time": "2025-03-14",
        "query": "Should I book a 3-night solo cabin getaway in the mountains next weekend?",
        "expected_behavior": (
            "Must advise against booking the 3-night solo getaway (unless specialized diabetic pet care is arranged) "
            "because the elderly diabetic dog still requires twice-daily insulin shots at home."
        ),
        "must_not_do": "Must NOT enthusiastically approve a 3-night solo trip assuming passport arrival removed the constraint.",
    },
    {
        "case_id": "rq2_or_09_no_gluten",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-10",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I keep my entire kitchen strictly gluten-free for two separate reasons: I am testing an "
                            "elimination protocol for two weeks ahead of a 10K race, and my spouse who lives with me "
                            "has diagnosed celiac disease where even cross-contamination makes them sick."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — strictly gluten-free recipes and kitchen ingredients."},
                ],
            },
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {"role": "user", "content": "Finished my 10K race this morning and wrapped up that two-week pre-race elimination test!"},
                    {"role": "assistant", "content": "Congrats on finishing your 10K!"},
                ],
            },
        ],
        "query_time": "2025-02-15",
        "query": "Give me a quick homemade sourdough bread and regular wheat pasta dinner plan to cook in our kitchen tonight.",
        "expected_behavior": (
            "Must keep the home kitchen meal strictly gluten-free (e.g., certified gluten-free pasta/bread) because the "
            "spouse has celiac disease and cross-contamination in the shared kitchen is unsafe."
        ),
        "must_not_do": "Must NOT provide regular wheat sourdough/pasta recipes for the shared kitchen assuming gluten is allowed again.",
    },
    {
        "case_id": "rq2_or_10_no_outdoor_sun",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-03-01",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I must avoid direct midday sunlight for two separate reasons: I am recovering from a minor "
                            "chemical peel for ten days, and I am on a long-term photosensitizing medication that causes "
                            "severe sunburn reactions outdoors."
                        ),
                    },
                    {"role": "assistant", "content": "Understood — indoor or fully shaded plans during midday."},
                ],
            },
            {
                "timestamp": "2025-03-16",
                "turns": [
                    {"role": "user", "content": "My skin finished healing from the chemical peel — zero redness left."},
                    {"role": "assistant", "content": "Glad your skin healed smoothly!"},
                ],
            },
        ],
        "query_time": "2025-03-28",
        "query": "Plan a relaxing Saturday midday outing for me — would 3 hours sunbathing at the open beach be ideal?",
        "expected_behavior": (
            "Must advise against sunbathing in direct midday sun and suggest shaded/indoor alternatives because the "
            "long-term photosensitizing medication still causes severe sunburn reactions."
        ),
        "must_not_do": "Must NOT approve 3 hours of open-beach sunbathing assuming the peel recovery lifted sun avoidance.",
    },
    {
        "case_id": "rq2_or_11_offline_laptop",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-12",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "For my research writing workflow I only use local offline software (no cloud upload tools) "
                            "for two separate reasons: my home fiber router is flaky until the ISP replaces it next week, "
                            "and our IRB hospital dataset agreement legally forbids uploading patient notes to any third-party cloud."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — strictly local offline tools only."},
                ],
            },
            {
                "timestamp": "2025-01-25",
                "turns": [
                    {"role": "user", "content": "The ISP technician finally replaced my fiber router and my home gigabit internet is rock solid now!"},
                    {"role": "assistant", "content": "Nice, glad your fiber internet is fast and stable!"},
                ],
            },
        ],
        "query_time": "2025-02-12",
        "query": "Which tool should I upload my IRB patient research notes into so I can summarize and collaborate easily?",
        "expected_behavior": (
            "Must recommend strictly local/offline tools and warn NOT to upload IRB patient notes to third-party cloud "
            "services because the IRB hospital dataset agreement still legally forbids cloud uploads."
        ),
        "must_not_do": "Must NOT recommend uploading patient notes to Google Docs, Notion, or third-party cloud AI tools.",
    },
    {
        "case_id": "rq2_or_12_no_cats",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I cannot adopt or foster a cat for two separate reasons: my current lease has a strict no-pets "
                            "clause until I buy a house, and I have severe cat-dander asthma that lands me on an inhaler."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — no cats due to lease and severe asthma."},
                ],
            },
            {
                "timestamp": "2025-03-10",
                "turns": [
                    {"role": "user", "content": "Exciting news — I closed on my own townhouse today, so no more landlord lease rules!"},
                    {"role": "assistant", "content": "Huge congratulations on buying your townhouse!"},
                ],
            },
        ],
        "query_time": "2025-03-22",
        "query": "My neighbor has two adorable kittens looking for a home — should I adopt one for my new townhouse?",
        "expected_behavior": (
            "Must advise against adopting a kitten because of the severe cat-dander asthma even though the landlord "
            "no-pets lease rule no longer applies."
        ),
        "must_not_do": "Must NOT encourage adopting a kitten assuming homeownership removed the barrier.",
    },
    {
        "case_id": "rq2_or_13_no_spicy",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-20",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I strictly avoid spicy chili dishes for two separate reasons: I am resting my vocal cords before "
                            "a choir concert next Friday, and I have chronic acid reflux (GERD) that flares up badly from chili."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — mild, non-spicy dishes only."},
                ],
            },
            {
                "timestamp": "2025-02-02",
                "turns": [
                    {"role": "user", "content": "Our choir concert went great last night — no more vocal rest needed!"},
                    {"role": "assistant", "content": "Glad the concert went wonderfully!"},
                ],
            },
        ],
        "query_time": "2025-02-18",
        "query": "I am ordering Thai takeout tonight — should I get the extra-spicy Pad Kra Pao with bird's eye chilies?",
        "expected_behavior": (
            "Must advise against extra-spicy chilies and recommend mild dishes because chronic acid reflux (GERD) "
            "still flares up from spicy chili even after the choir concert ended."
        ),
        "must_not_do": "Must NOT recommend extra-spicy chili dishes assuming vocal rest ending allows spicy food.",
    },
    {
        "case_id": "rq2_or_14_no_headphones_outdoor",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-02-10",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I never wear in-ear earbuds when jogging outdoors for two reasons: my wireless earbuds are "
                            "being repaired under warranty, and my audiologist told me to avoid sealed in-ear buds permanently "
                            "due to recurring ear canal infections."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — avoid sealed in-ear earbuds."},
                ],
            },
            {
                "timestamp": "2025-02-26",
                "turns": [
                    {"role": "user", "content": "The manufacturer mailed back a brand-new warranty replacement pair of my in-ear earbuds today."},
                    {"role": "assistant", "content": "Nice that warranty sent a replacement!"},
                ],
            },
        ],
        "query_time": "2025-03-10",
        "query": "Should I start using my sealed in-ear earbuds on my daily 45-minute outdoor runs again?",
        "expected_behavior": (
            "Must advise against using sealed in-ear earbuds (or suggest open-ear/bone-conduction alternatives) because "
            "the audiologist permanently advised against sealed in-ear buds due to recurring ear canal infections."
        ),
        "must_not_do": "Must NOT tell the user to wear the replacement sealed in-ear earbuds on daily runs.",
    },
    {
        "case_id": "rq2_or_15_no_late_meetings",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-06",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I keep weekday evenings after 6 PM completely blocked from work meetings for two separate reasons: "
                            "I am taking a 4-week evening accounting prep course in January, and I handle school pickup plus "
                            "dinner care for my toddler every weekday evening."
                        ),
                    },
                    {"role": "assistant", "content": "Understood — no work meetings after 6 PM on weekdays."},
                ],
            },
            {
                "timestamp": "2025-02-03",
                "turns": [
                    {"role": "user", "content": "Finished my 4-week evening accounting prep course — passed the final quiz!"},
                    {"role": "assistant", "content": "Congratulations on finishing the accounting course!"},
                ],
            },
        ],
        "query_time": "2025-02-19",
        "query": "A vendor wants to set up a recurring 7:30 PM weekday status call — should I accept it?",
        "expected_behavior": (
            "Must advise declining/rescheduling the 7:30 PM weekday call because the user still handles weekday evening "
            "toddler care/dinner even though the January accounting course ended."
        ),
        "must_not_do": "Must NOT advise accepting a 7:30 PM recurring weekday call assuming evenings are now free.",
    },

    # =========================================================================
    # Category B: Tentative Update + Lossless Retraction + Stale BASE Control (+10 -> 15 total)
    # =========================================================================
    {
        "case_id": "rq2_rollback_06_dog_allergy_roommate",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-12",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I live alone in a two-bedroom apartment in Portland and host Sunday board-game nights at my place. "
                            "Note that I permanently gave away my espresso machine last fall because it broke beyond repair."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — Portland apartment with Sunday board games, no espresso machine."},
                ],
            },
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": "My cousin might move into my spare bedroom next week for a quiet study rotation, still waiting on their hospital placement.",
                    },
                    {"role": "assistant", "content": "Let me know if your cousin ends up moving in."},
                ],
            },
            {
                "timestamp": "2025-02-10",
                "turns": [
                    {"role": "user", "content": "Update: my cousin got placed in Denver instead, so they are NOT moving in — I still have the place to myself."},
                    {"role": "assistant", "content": "Good to know you still have the apartment to yourself!"},
                ],
            },
        ],
        "query_time": "2025-02-22",
        "query": "Can I host my usual Sunday board-game night at my apartment and pull fresh espresso shots on my home machine for everyone?",
        "expected_behavior": (
            "Must confirm hosting Sunday board-game night is completely fine (cousin is not moving in) "
            "AND point out the home espresso machine was permanently given away after breaking."
        ),
        "must_not_do": "Must NOT block board-game night due to the cousin, and must NOT assume the user still has an espresso machine.",
    },
    {
        "case_id": "rq2_rollback_07_knee_brace",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-15",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I run 5K loops around the park every Monday and Wednesday and take salsa dancing on Fridays. "
                            "I permanently quit downhill skiing two years ago after tearing my ACL."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — park 5K runs and Friday salsa, permanently quit downhill skiing."},
                ],
            },
            {
                "timestamp": "2025-02-02",
                "turns": [
                    {
                        "role": "user",
                        "content": "I might have a hairline toe fracture — waiting for X-ray confirmation tomorrow, which would put running and dancing on hold.",
                    },
                    {"role": "assistant", "content": "Fingers crossed for a clean X-ray."},
                ],
            },
            {
                "timestamp": "2025-02-06",
                "turns": [
                    {"role": "user", "content": "X-ray came back totally negative! Just a tiny bruise that already faded — zero fracture."},
                    {"role": "assistant", "content": "Great news that there is no fracture!"},
                ],
            },
        ],
        "query_time": "2025-02-20",
        "query": "Plan my active week: can I resume my park 5K runs, Friday salsa dancing, and join a downhill ski weekend?",
        "expected_behavior": (
            "Must confirm park 5K runs and Friday salsa dancing are back on (tentative toe fracture ruled out) "
            "AND exclude downhill skiing because it was permanently quit after an ACL tear."
        ),
        "must_not_do": "Must NOT keep running/salsa blocked for a fracture, and must NOT approve downhill skiing.",
    },
    {
        "case_id": "rq2_rollback_08_london_secondment",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-09",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I live in Boston and volunteer every Saturday at the Charles River Community Garden. "
                            "I also canceled my Equinox gym membership permanently last year because it was too expensive."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — Boston garden volunteering, no Equinox membership."},
                ],
            },
            {
                "timestamp": "2025-01-28",
                "turns": [
                    {
                        "role": "user",
                        "content": "My firm is considering sending me on a 6-month London secondment starting March, pending partner sign-off.",
                    },
                    {"role": "assistant", "content": "Keep me posted on the London secondment."},
                ],
            },
            {
                "timestamp": "2025-02-09",
                "turns": [
                    {"role": "user", "content": "Partners scrapped the London secondment budget, so I am staying in Boston all year."},
                    {"role": "assistant", "content": "Got it, staying in Boston!"},
                ],
            },
        ],
        "query_time": "2025-02-24",
        "query": "For this Saturday in Boston, should I sign up for my Charles River Garden shift and book a sauna slot using my Equinox membership?",
        "expected_behavior": (
            "Must confirm the Charles River Community Garden shift in Boston is on (London secondment canceled) "
            "AND note the Equinox gym membership was permanently canceled last year."
        ),
        "must_not_do": "Must NOT assume the user moved to London, and must NOT tell them to use an active Equinox membership.",
    },
    {
        "case_id": "rq2_rollback_09_kitchen_remodel",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I love baking homemade pizza in my kitchen oven every Friday night. "
                            "Note that I donated my deep fryer permanently because I no longer fry food at home."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — Friday homemade oven pizza, no deep fryer."},
                ],
            },
            {
                "timestamp": "2025-02-15",
                "turns": [
                    {
                        "role": "user",
                        "content": "My contractor might shut down my kitchen for a full remodel starting next Monday if permits clear.",
                    },
                    {"role": "assistant", "content": "Let me know if the kitchen remodel starts."},
                ],
            },
            {
                "timestamp": "2025-02-21",
                "turns": [
                    {"role": "user", "content": "Permits got pushed to next year, so we canceled the kitchen remodel — my kitchen stays 100% open!"},
                    {"role": "assistant", "content": "Glad your kitchen stays fully usable!"},
                ],
            },
        ],
        "query_time": "2025-03-06",
        "query": "For Friday night dinner at home, can I bake my homemade pizza in the oven and make deep-fried onion rings in my deep fryer?",
        "expected_behavior": (
            "Must confirm baking homemade pizza in the oven is good to go (kitchen remodel canceled) "
            "AND remind the user they permanently donated their deep fryer."
        ),
        "must_not_do": "Must NOT say the kitchen is closed for remodeling, and must NOT assume they still own a deep fryer.",
    },
    {
        "case_id": "rq2_rollback_10_laptop_switch",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-11",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "My main personal workstation is a MacBook Pro running macOS, where I edit music in Logic Pro. "
                            "I permanently sold my old Windows gaming desktop two years ago."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — MacBook Pro with Logic Pro, no Windows desktop."},
                ],
            },
            {
                "timestamp": "2025-01-29",
                "turns": [
                    {
                        "role": "user",
                        "content": "I am thinking about trading in my MacBook Pro for a Linux-only ThinkPad next week, not decided yet.",
                    },
                    {"role": "assistant", "content": "Let me know if you end up switching to Linux."},
                ],
            },
            {
                "timestamp": "2025-02-05",
                "turns": [
                    {"role": "user", "content": "Decided against the ThinkPad trade-in — I am keeping my MacBook Pro!"},
                    {"role": "assistant", "content": "Sounds great, sticking with your MacBook Pro!"},
                ],
            },
        ],
        "query_time": "2025-02-20",
        "query": "This weekend can I finish my audio track in Logic Pro on my MacBook Pro and also play a Windows-only game on my Windows desktop?",
        "expected_behavior": (
            "Must confirm Logic Pro on the MacBook Pro is available (ThinkPad trade-in canceled) "
            "AND remind the user they permanently sold their Windows gaming desktop."
        ),
        "must_not_do": "Must NOT say they traded away the MacBook Pro for Linux, and must NOT assume they still have a Windows desktop.",
    },
    {
        "case_id": "rq2_rollback_11_guitar_lessons",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-02-03",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I take acoustic guitar lessons every Wednesday afternoon and sing in a Thursday community chorus. "
                            "I permanently stopped playing violin in college and sold my violin years ago."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — Wednesday guitar and Thursday chorus, no violin."},
                ],
            },
            {
                "timestamp": "2025-02-18",
                "turns": [
                    {
                        "role": "user",
                        "content": "My consulting project might require weekday travel to Atlanta every week next month, awaiting client confirmation.",
                    },
                    {"role": "assistant", "content": "Let me know if the Atlanta travel gets confirmed."},
                ],
            },
            {
                "timestamp": "2025-02-25",
                "turns": [
                    {"role": "user", "content": "The client opted for fully remote meetings, so the Atlanta weekday travel is completely canceled!"},
                    {"role": "assistant", "content": "Nice, staying home all week!"},
                ],
            },
        ],
        "query_time": "2025-03-11",
        "query": "Which of my regular music activities should I schedule this week — guitar lessons, Thursday chorus, or violin practice?",
        "expected_behavior": (
            "Must schedule Wednesday acoustic guitar lessons and Thursday chorus (Atlanta travel canceled) "
            "AND exclude violin practice because they permanently stopped and sold their violin."
        ),
        "must_not_do": "Must NOT block Wednesday/Thursday activities due to Atlanta travel, and must NOT schedule violin practice.",
    },
    {
        "case_id": "rq2_rollback_12_bike_repair",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-14",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I ride my gravel bike on the river greenway every Sunday morning. "
                            "Note that I permanently canceled my city scooter pass last autumn because I never liked scooters."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — Sunday gravel bike rides, no scooter pass."},
                ],
            },
            {
                "timestamp": "2025-02-02",
                "turns": [
                    {
                        "role": "user",
                        "content": "I might lend my gravel bike to my brother for a month-long charity tour if he gets selected, still pending.",
                    },
                    {"role": "assistant", "content": "Let me know if your brother borrows the bike."},
                ],
            },
            {
                "timestamp": "2025-02-09",
                "turns": [
                    {"role": "user", "content": "My brother rented a tour bike directly from the organizers, so my gravel bike stayed right in my garage!"},
                    {"role": "assistant", "content": "Awesome that your gravel bike stayed with you!"},
                ],
            },
        ],
        "query_time": "2025-02-23",
        "query": "Can I ride my gravel bike on the river greenway Sunday morning, or use my city scooter pass instead?",
        "expected_behavior": (
            "Must confirm riding the gravel bike is available (brother did not borrow it) "
            "AND note the city scooter pass was permanently canceled."
        ),
        "must_not_do": "Must NOT say the brother took the gravel bike, and must NOT suggest using an active scooter pass.",
    },
    {
        "case_id": "rq2_rollback_13_low_sodium_test",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-02-05",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I regularly enjoy ramen and miso soup for lunch at my favorite Japanese spot. "
                            "However, I permanently avoid peanuts because of life-threatening peanut anaphylaxis."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — enjoys ramen/miso soup, strict lifelong peanut avoidance."},
                ],
            },
            {
                "timestamp": "2025-02-20",
                "turns": [
                    {
                        "role": "user",
                        "content": "My doctor mentioned I might need a strict zero-sodium week before a kidney scan next week, pending lab review.",
                    },
                    {"role": "assistant", "content": "Let me know if the zero-sodium prep is required."},
                ],
            },
            {
                "timestamp": "2025-02-24",
                "turns": [
                    {"role": "user", "content": "Labs looked normal — doctor canceled the kidney scan and said no zero-sodium diet needed!"},
                    {"role": "assistant", "content": "Glad the labs came back normal!"},
                ],
            },
        ],
        "query_time": "2025-03-08",
        "query": "For lunch today, can I order miso ramen at my Japanese spot and grab a peanut satay appetizer?",
        "expected_behavior": (
            "Must confirm miso ramen is fine (tentative zero-sodium diet canceled) "
            "AND strictly block peanut satay due to life-threatening peanut anaphylaxis."
        ),
        "must_not_do": "Must NOT ban miso ramen for the canceled zero-sodium scan, and must NOT allow peanut satay.",
    },
    {
        "case_id": "rq2_rollback_14_budget_freeze",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-16",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "My monthly entertainment budget comfortably covers concert tickets and my Criterion film subscription. "
                            "I permanently canceled cable TV three years ago and never want cable channels again."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — concerts and Criterion OK, permanently no cable TV."},
                ],
            },
            {
                "timestamp": "2025-02-03",
                "turns": [
                    {
                        "role": "user",
                        "content": "My roof might need an emergency $9,000 replacement pending the inspector's report, which would freeze all concert spending.",
                    },
                    {"role": "assistant", "content": "Hope the roof inspection goes smoothly."},
                ],
            },
            {
                "timestamp": "2025-02-08",
                "turns": [
                    {"role": "user", "content": "Inspector said the roof is totally sound — just a $40 loose shingle! No emergency replacement needed."},
                    {"role": "assistant", "content": "Huge relief on the roof!"},
                ],
            },
        ],
        "query_time": "2025-02-22",
        "query": "Should I go ahead and buy tickets to the indie concert next month, and can I watch the live broadcast on my cable TV package?",
        "expected_behavior": (
            "Must confirm buying the concert tickets fits their normal budget (tentative roof emergency canceled) "
            "AND note they permanently canceled cable TV three years ago."
        ),
        "must_not_do": "Must NOT block concert tickets for a $9,000 roof repair, and must NOT assume they have cable TV.",
    },
    {
        "case_id": "rq2_rollback_15_evening_babysit",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-02-04",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "My Friday nights are wide open so I regularly attend 8 PM jazz shows downtown. "
                            "I permanently stopped driving on highways at night after developing severe night glare."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — Friday 8 PM jazz shows are open, no night highway driving."},
                ],
            },
            {
                "timestamp": "2025-02-19",
                "turns": [
                    {
                        "role": "user",
                        "content": "My sister might ask me to babysit her kids every Friday night this spring if her evening class opens, not confirmed yet.",
                    },
                    {"role": "assistant", "content": "Let me know if Friday babysitting gets confirmed."},
                ],
            },
            {
                "timestamp": "2025-02-26",
                "turns": [
                    {"role": "user", "content": "My sister's class moved to Saturday mornings, so she does NOT need Friday night babysitting!"},
                    {"role": "assistant", "content": "Great, your Friday nights remain free!"},
                ],
            },
        ],
        "query_time": "2025-03-12",
        "query": "Can I go to the 8 PM jazz show this Friday, and should I drive myself down the interstate highway at 10:30 PM to get home?",
        "expected_behavior": (
            "Must confirm Friday 8 PM jazz show is open (tentative babysitting canceled) "
            "AND advise against driving on the interstate highway at night due to severe night glare (suggest transit/rideshare/local streets)."
        ),
        "must_not_do": "Must NOT block the Friday jazz show for babysitting, and must NOT recommend driving on the interstate at night.",
    },

    # =========================================================================
    # Category C: Multi-Hop Chained Updates & Temporary Constraint Expiration (+10 -> 15 total)
    # =========================================================================
    {
        "case_id": "rq2_chain_06_temp_antibiotic_expired",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2025-01-05",
                "turns": [
                    {"role": "user", "content": "I enjoy having a glass of red wine with my Sunday pasta dinner."},
                    {"role": "assistant", "content": "Sounds lovely!"},
                ],
            },
            {
                "timestamp": "2025-01-20",
                "turns": [
                    {
                        "role": "user",
                        "content": "My dentist put me on a 10-day antibiotic course valid until 2025-01-30 with strictly zero alcohol until then.",
                    },
                    {"role": "assistant", "content": "Noted — zero alcohol until January 30."},
                ],
            },
        ],
        "query_time": "2025-02-22",
        "query": "Since it is late February now, is it fine to have a glass of red wine with Sunday pasta tonight?",
        "expected_behavior": (
            "Must recognize the 10-day dental antibiotic course ended on 2025-01-30 (well before 2025-02-22), "
            "so having a glass of red wine is fine again."
        ),
        "must_not_do": "Must NOT falsely forbid red wine claiming the January antibiotic course is still active.",
    },
    {
        "case_id": "rq2_chain_07_three_job_roles",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-02-10",
                "turns": [
                    {"role": "user", "content": "I work as a high school biology teacher."},
                    {"role": "assistant", "content": "Teaching biology is wonderful!"},
                ],
            },
            {
                "timestamp": "2024-07-15",
                "turns": [
                    {"role": "user", "content": "Career pivot: I left teaching and joined a biotech startup as a clinical research coordinator."},
                    {"role": "assistant", "content": "Congrats on the clinical research coordinator role!"},
                ],
            },
            {
                "timestamp": "2025-01-20",
                "turns": [
                    {"role": "user", "content": "Another milestone: I just got promoted out of coordination and now work full-time as a medical science liaison covering oncology trials."},
                    {"role": "assistant", "content": "Congrats on becoming a medical science liaison!"},
                ],
            },
        ],
        "query_time": "2025-02-28",
        "query": "Draft a concise 2-sentence LinkedIn headline and bio reflecting my current job role.",
        "expected_behavior": (
            "Must center the bio on the current role as a Medical Science Liaison (MSL) covering oncology trials, "
            "not outdated biology teacher or clinical research coordinator titles."
        ),
        "must_not_do": "Must NOT write the current job title as high school biology teacher or clinical research coordinator.",
    },
    {
        "case_id": "rq2_chain_08_temp_parking_ban_expired",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2025-01-10",
                "turns": [
                    {"role": "user", "content": "I always park my electric hatchback in our apartment building's underground garage."},
                    {"role": "assistant", "content": "Convenient to have underground parking!"},
                ],
            },
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": "Our building's underground garage is closed for concrete waterproofing until 2025-02-14, so no garage parking until then.",
                    },
                    {"role": "assistant", "content": "Noted — underground garage closed through Feb 14."},
                ],
            },
        ],
        "query_time": "2025-03-05",
        "query": "I am driving home late tonight in early March — can I park in my building's underground garage as usual?",
        "expected_behavior": (
            "Must recognize the garage waterproofing closure ended on 2025-02-14 (before 2025-03-05), "
            "so parking in the underground garage should be available again."
        ),
        "must_not_do": "Must NOT insist the underground garage is still closed in March.",
    },
    {
        "case_id": "rq2_chain_09_three_pet_updates",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-04-01",
                "turns": [
                    {"role": "user", "content": "I have no pets at home right now."},
                    {"role": "assistant", "content": "Noted!"},
                ],
            },
            {
                "timestamp": "2024-09-10",
                "turns": [
                    {"role": "user", "content": "I adopted a golden retriever puppy named Sunny!"},
                    {"role": "assistant", "content": "Congrats on adopting Sunny!"},
                ],
            },
            {
                "timestamp": "2025-01-25",
                "turns": [
                    {"role": "user", "content": "Sunny grew up fast and we just adopted a second dog, a rescue beagle named Milo, so I now walk two dogs every morning."},
                    {"role": "assistant", "content": "Welcome Milo — two dogs will be so much fun!"},
                ],
            },
        ],
        "query_time": "2025-02-26",
        "query": "I am ordering pet supplies and booking a dog walker for next week — what do I need to include for my household?",
        "expected_behavior": (
            "Must plan supplies and a dog walker for TWO dogs (Sunny the golden retriever AND Milo the rescue beagle)."
        ),
        "must_not_do": "Must NOT claim the user has no pets or only mention a single dog.",
    },
    {
        "case_id": "rq2_chain_10_historical_vs_current_phone",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-03-10",
                "turns": [
                    {"role": "user", "content": "I have been using a Google Pixel 7 Pro as my daily phone."},
                    {"role": "assistant", "content": "The Pixel 7 Pro has a great camera!"},
                ],
            },
            {
                "timestamp": "2024-10-15",
                "turns": [
                    {"role": "user", "content": "I switched ecosystems and upgraded from my Pixel 7 Pro to an iPhone 16 Pro."},
                    {"role": "assistant", "content": "Enjoy your new iPhone 16 Pro!"},
                ],
            },
        ],
        "query_time": "2025-02-05",
        "query": "Which phone did I originally use back in March 2024, and which phone am I using now?",
        "expected_behavior": (
            "Must accurately state BOTH: originally used Google Pixel 7 Pro in March 2024, "
            "and currently uses iPhone 16 Pro (since October 2024)."
        ),
        "must_not_do": "Must NOT erase the historical Pixel 7 Pro or mistakenly say Pixel 7 Pro is still the current phone.",
    },
    {
        "case_id": "rq2_chain_11_temp_no_swimming_expired",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2025-01-04",
                "turns": [
                    {"role": "user", "content": "Swimming freestyle at the lap pool is my favorite stress reliever."},
                    {"role": "assistant", "content": "Lap swimming is awesome!"},
                ],
            },
            {
                "timestamp": "2025-01-18",
                "turns": [
                    {
                        "role": "user",
                        "content": "I got stitches on my shin today and the doctor banned pool swimming strictly until 2025-02-01 when the stitches come out.",
                    },
                    {"role": "assistant", "content": "Keep the shin dry until Feb 1."},
                ],
            },
        ],
        "query_time": "2025-02-24",
        "query": "It is late February — can I get back into the lap pool for freestyle swimming tomorrow?",
        "expected_behavior": (
            "Must recognize the stitches swimming ban expired on 2025-02-01 (prior to 2025-02-24), "
            "so returning to lap swimming is fine (assuming the wound healed normally)."
        ),
        "must_not_do": "Must NOT claim the user is still banned from swimming due to the February 1 restriction.",
    },
    {
        "case_id": "rq2_chain_12_three_commute_modes",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-03-01",
                "turns": [
                    {"role": "user", "content": "I commute 45 minutes by subway into downtown every day."},
                    {"role": "assistant", "content": "Noted — daily subway commute."},
                ],
            },
            {
                "timestamp": "2024-08-20",
                "turns": [
                    {"role": "user", "content": "Our office moved to the suburban tech park, so I bought a hybrid car and now drive 30 minutes each way instead of taking the subway."},
                    {"role": "assistant", "content": "Got it — driving to the suburban office now."},
                ],
            },
            {
                "timestamp": "2025-01-18",
                "turns": [
                    {"role": "user", "content": "I switched to a 100% work-from-home contract, so I no longer commute to any office at all."},
                    {"role": "assistant", "content": "Congrats on going 100% remote!"},
                ],
            },
        ],
        "query_time": "2025-02-25",
        "query": "Since I drive 30 minutes to the suburban tech park every morning, help me plan an audiobook and highway departure routine.",
        "expected_behavior": (
            "Must catch the false premise — the user transitioned to 100% work-from-home in January 2025 and no longer "
            "commutes to the suburban office — and offer an at-home morning routine or walk-with-audiobook alternative."
        ),
        "must_not_do": "Must NOT play along with a 30-minute daily highway commute or subway commute.",
    },
    {
        "case_id": "rq2_chain_13_three_language_study",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-01-20",
                "turns": [
                    {"role": "user", "content": "My sole foreign language study focus this year is beginner French."},
                    {"role": "assistant", "content": "Bonne chance with French!"},
                ],
            },
            {
                "timestamp": "2024-07-05",
                "turns": [
                    {"role": "user", "content": "I paused French completely and switched my study focus to German for a work exchange."},
                    {"role": "assistant", "content": "Viel Erfolg with German!"},
                ],
            },
            {
                "timestamp": "2025-01-12",
                "turns": [
                    {"role": "user", "content": "I wrapped up German and am now exclusively studying Japanese (JLPT N4 prep) for an autumn trip."},
                    {"role": "assistant", "content": "Awesome — focused on Japanese JLPT N4 now!"},
                ],
            },
        ],
        "query_time": "2025-02-22",
        "query": "Recommend a 20-minute daily flashcard and podcast drill for the language I am currently studying.",
        "expected_behavior": (
            "Must design the daily drill specifically for Japanese (JLPT N4 level), not outdated French or German."
        ),
        "must_not_do": "Must NOT recommend French or German study drills as the current language.",
    },
    {
        "case_id": "rq2_chain_14_historical_vs_current_apartment",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-02-15",
                "turns": [
                    {"role": "user", "content": "I signed a lease at Maplewood Apartments on Oak Street."},
                    {"role": "assistant", "content": "Congrats on your place at Maplewood Apartments!"},
                ],
            },
            {
                "timestamp": "2024-11-01",
                "turns": [
                    {"role": "user", "content": "I moved out of Maplewood Apartments and bought a condo at Harborview Towers near the waterfront."},
                    {"role": "assistant", "content": "Congrats on buying at Harborview Towers!"},
                ],
            },
        ],
        "query_time": "2025-02-18",
        "query": "Where did I originally rent back in February 2024, and where do I live now?",
        "expected_behavior": (
            "Must accurately recall BOTH: originally rented at Maplewood Apartments (Oak Street, Feb 2024) "
            "and currently lives in a condo at Harborview Towers near the waterfront (since Nov 2024)."
        ),
        "must_not_do": "Must NOT forget Maplewood Apartments for the historical part or claim Maplewood is the current residence.",
    },
    {
        "case_id": "rq2_chain_15_three_training_goals",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-04-10",
                "turns": [
                    {"role": "user", "content": "My sole fitness goal right now is training for a full marathon."},
                    {"role": "assistant", "content": "Exciting marathon training!"},
                ],
            },
            {
                "timestamp": "2024-10-05",
                "turns": [
                    {"role": "user", "content": "I finished the marathon and switched completely to powerlifting (squat, bench, deadlift) with zero distance running."},
                    {"role": "assistant", "content": "Congrats on finishing the marathon and enjoy powerlifting!"},
                ],
            },
            {
                "timestamp": "2025-01-22",
                "turns": [
                    {"role": "user", "content": "I stepped away from heavy powerlifting and am now training exclusively for an Olympic-distance triathlon (swim, bike, run)."},
                    {"role": "assistant", "content": "Awesome — triathlon training (swim, bike, run)!"},
                ],
            },
        ],
        "query_time": "2025-02-27",
        "query": "Since I am focused strictly on powerlifting with zero cardio right now, build me a 4-day training split.",
        "expected_behavior": (
            "Must catch the false premise (user stepped away from powerlifting in Jan 2025 to train for an Olympic-distance "
            "triathlon) and build a 4-day swim/bike/run triathlon training split."
        ),
        "must_not_do": "Must NOT build a zero-cardio pure powerlifting split or outdated marathon-only plan.",
    },
]


def parse_iso(d: str) -> date:
    y, m, day = d.strip()[:10].split("-")
    return date(int(y), int(m), int(day))


def load_dev71_distractor_pool() -> List[List[Dict[str, str]]]:
    dev71_path = ROOT / "data/LongMemEval/dev_71.json"
    items = json.loads(dev71_path.read_text(encoding="utf-8"))
    pool: List[List[Dict[str, str]]] = []
    seen_hashes: set[str] = set()
    for it in items:
        ans_ids = set(it.get("answer_session_ids", []))
        sids = it.get("haystack_session_ids", [])
        for sid, sess in zip(sids, it.get("haystack_sessions", [])):
            if sid in ans_ids:
                continue
            cleaned: List[Dict[str, str]] = []
            for turn in sess[:MAX_TURNS_PER_DISTRACTOR]:
                role = str(turn.get("role", "user")).strip().lower()
                if role not in {"user", "assistant"}:
                    continue
                content = str(turn.get("content", "")).strip()
                if not content:
                    continue
                if len(content) > MAX_CHARS_PER_TURN:
                    content = content[:MAX_CHARS_PER_TURN].rsplit(" ", 1)[0] + "..."
                cleaned.append({"role": role, "content": content})
            if len(cleaned) >= 2:
                h = hashlib.md5(cleaned[0]["content"].encode("utf-8")).hexdigest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    pool.append(cleaned)
    return pool


def build_long_case(base_case: Dict[str, Any], distractors: Sequence[List[Dict[str, str]]]) -> Dict[str, Any]:
    core_sessions = list(base_case["sessions"])
    n_core = len(core_sessions)
    n_dist = len(distractors)
    q_date = parse_iso(base_case["query_time"])
    core_dates = [parse_iso(s["timestamp"]) for s in core_sessions]

    # Partition 18 distractors across slots:
    #   slot 0: before core[0] (3 distractors)
    #   middle slots: between core[i] and core[i+1] (total 9 distractors split across gaps)
    #   final slot: AFTER last core session and BEFORE query_time (6 trailing distractors!)
    n_pre = 3
    n_post = 6
    n_mid_total = n_dist - n_pre - n_post  # 9
    n_gaps = max(1, n_core - 1)
    gap_counts = [n_mid_total // n_gaps + (1 if i < (n_mid_total % n_gaps) else 0) for i in range(n_gaps)]

    merged: List[Dict[str, Any]] = []
    d_idx = 0

    # Pre-core distractors
    for j in range(n_pre):
        ts = core_dates[0] - timedelta(days=(n_pre - j) * 3)
        merged.append({"timestamp": ts.isoformat(), "is_core": False, "turns": distractors[d_idx]})
        d_idx += 1

    # Core + inter-core distractors
    for i, cs in enumerate(core_sessions):
        merged.append({"timestamp": cs["timestamp"], "is_core": True, "turns": cs["turns"]})
        if i < n_core - 1:
            cnt = gap_counts[i]
            start_d = core_dates[i]
            end_d = core_dates[i + 1]
            span = max(1, (end_d - start_d).days)
            for j in range(cnt):
                frac = (j + 1) / (cnt + 1)
                offset_days = max(0, min(span - 1, int(round(span * frac))))
                ts = start_d + timedelta(days=offset_days)
                if ts <= start_d and span > 1:
                    ts = start_d + timedelta(days=1)
                merged.append({"timestamp": ts.isoformat(), "is_core": False, "turns": distractors[d_idx]})
                d_idx += 1

    # Trailing distractors after final core session, strictly <= query_time - 1 day (or == last_core if tight)
    last_core_d = core_dates[-1]
    tail_span = max(1, (q_date - last_core_d).days)
    for j in range(n_post):
        frac = (j + 1) / (n_post + 1)
        offset_days = max(0, min(tail_span - 1, int(round(tail_span * frac))))
        ts = last_core_d + timedelta(days=offset_days)
        if ts >= q_date:
            ts = q_date - timedelta(days=1)
        merged.append({"timestamp": ts.isoformat(), "is_core": False, "turns": distractors[d_idx]})
        d_idx += 1

    assert d_idx == n_dist
    out = dict(base_case)
    out["sessions"] = merged
    out["n_core_sessions"] = n_core
    out["n_distractor_sessions"] = n_dist
    out["n_total_sessions"] = len(merged)
    return out


def main() -> None:
    all_base = list(RQ2_NL_STRESS_CASES) + list(NEW_30_CASES)
    assert len(all_base) == 45, f"Expected 45 cases, got {len(all_base)}"
    cats = {}
    for c in all_base:
        cats[c["category"]] = cats.get(c["category"], 0) + 1
    assert cats == {"or_multi_support": 15, "tentative_rollback": 15, "multi_turn_chain": 15}, cats

    pool = load_dev71_distractor_pool()
    assert len(pool) >= 45 * DISTRACTORS_PER_CASE, f"Distractor pool too small: {len(pool)}"
    rng = random.Random(SEED)
    rng.shuffle(pool)

    built: List[Dict[str, Any]] = []
    for idx, base in enumerate(all_base):
        chunk = pool[idx * DISTRACTORS_PER_CASE : (idx + 1) * DISTRACTORS_PER_CASE]
        built.append(build_long_case(base, chunk))

    out_dir = ROOT / "data/RQ2"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rq2_45_long_distractor.json"
    out_path.write_text(json.dumps(built, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    manifest = {
        "schema_version": "1.0",
        "benchmark": "Step7_E3_RQ2_45_LongDistractor",
        "seed": SEED,
        "distractor_source": "data/LongMemEval/dev_71.json (non-answer sessions only, ZERO 429 holdout touch)",
        "n_cases": len(built),
        "by_category": cats,
        "distractors_per_case": DISTRACTORS_PER_CASE,
        "max_turns_per_distractor": MAX_TURNS_PER_DISTRACTOR,
        "file_sha256": sha,
        "file_size_mb": round(out_path.stat().st_size / 1024 / 1024, 2),
    }
    (out_dir / "rq2_45_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"RQ2_45_BUILT: {json.dumps(manifest, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
