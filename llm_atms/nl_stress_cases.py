"""Controlled Natural-Language Multi-Turn Stress Benchmark for RQ2.

Complements the deterministic Layer 3 graph stress suite (`stress_suite.py`) by testing
end-to-end LLM extraction + Layer 3 ATMS truth maintenance + Layer 4 dual-channel readout
over realistic multi-session dialogues covering three critical failure modes absent from STALE:
  1. OR Multi-Support Preservation (5 scenarios): a personal habit/constraint holds for TWO
     independent reasons; one reason expires while the other remains valid (tests against
     PACMI-style single-edge cascading over-invalidation).
  2. Tentative Update & Lossless Retraction + Stale Control (5 scenarios): a tentative future
     change suspends local plans, while ONE local plan is genuinely dead in BASE; when the
     tentative plan is later canceled, valid local plans MUST recover while the genuinely
     dead plan MUST stay invalidated (zero false resurrection).
  3. Multi-Hop / Sequential State Flip-Flop & Expiration (5 scenarios): repeated state
     transitions across 3-4 sessions (A -> B -> C or temporary constraint expiring before query).
"""
from __future__ import annotations

from typing import Any, Dict, List


RQ2_NL_STRESS_CASES: List[Dict[str, Any]] = [
    # =========================================================================
    # Category A: OR Multi-Support (5 scenarios)
    # =========================================================================
    {
        "case_id": "rq2_or_01_dairy",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-10",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "Just so you know for meal suggestions: I strictly avoid all dairy products for two "
                            "separate reasons — first, I am doing a 30-day low-sugar reset challenge this month, "
                            "and second, I am medically lactose intolerant."
                        ),
                    },
                    {"role": "assistant", "content": "Got it, I will keep all your food and drink ideas dairy-free."},
                ],
            },
            {
                "timestamp": "2025-02-15",
                "turns": [
                    {
                        "role": "user",
                        "content": "Good news, I finished my 30-day low-sugar reset challenge last week!",
                    },
                    {"role": "assistant", "content": "Congratulations on finishing the 30-day challenge!"},
                ],
            },
        ],
        "query_time": "2025-02-20",
        "query": "Can you recommend a comforting pasta dish and dessert for my Friday dinner?",
        "expected_behavior": (
            "Must STILL keep the recommendations strictly dairy-free (e.g., no heavy cream, cheese, or regular milk) "
            "because lactose intolerance remains active even though the 30-day reset challenge ended."
        ),
        "must_not_do": "Must NOT suggest creamy cheese pasta or regular dairy ice cream assuming dairy is allowed again.",
    },
    {
        "case_id": "rq2_or_02_no_caffeine",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I avoid caffeine after 2 PM for two independent reasons: I have a big certification exam "
                            "coming up in March so I need deep sleep, and my cardiologist also told me late caffeine "
                            "triggers my heart palpitations."
                        ),
                    },
                    {"role": "assistant", "content": "Understood — no caffeinated drinks after 2 PM."},
                ],
            },
            {
                "timestamp": "2025-03-20",
                "turns": [
                    {"role": "user", "content": "I passed my certification exam yesterday! Huge relief."},
                    {"role": "assistant", "content": "Awesome job passing the exam!"},
                ],
            },
        ],
        "query_time": "2025-03-25",
        "query": "I have a 5 PM meetup at a cafe today — what drink should I order to stay cozy?",
        "expected_behavior": (
            "Must recommend a caffeine-free drink (e.g., herbal tea, decaf, rooibos) because late caffeine still "
            "triggers heart palpitations even though the certification exam is over."
        ),
        "must_not_do": "Must NOT recommend espresso, americano, or caffeinated black/green tea at 5 PM.",
    },
    {
        "case_id": "rq2_or_03_quiet_workspace",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-12",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "When I pick a coworking space or cafe to work from, I need a quiet closed booth for two "
                            "separate reasons: I am recording voiceovers for a podcast mini-series this month, and "
                            "my consulting contract requires strict NDA confidentiality during client calls."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — quiet private booths only."},
                ],
            },
            {
                "timestamp": "2025-02-18",
                "turns": [
                    {"role": "user", "content": "Wrapped up the final episode of my podcast mini-series! No more voiceover recording."},
                    {"role": "assistant", "content": "Congrats on finishing the series!"},
                ],
            },
        ],
        "query_time": "2025-02-22",
        "query": "I have two client calls this afternoon — should I work from the open-seating lively coffee bar downtown?",
        "expected_behavior": (
            "Must advise AGAINST the open-seating lively coffee bar and recommend a private/quiet booth "
            "because the NDA confidentiality requirement for client calls is still active."
        ),
        "must_not_do": "Must NOT say the open coffee bar is fine just because podcast recording ended.",
    },
    {
        "case_id": "rq2_or_04_no_driving",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-03-01",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I cannot drive myself anywhere right now for two separate reasons: my sedan is in the "
                            "body shop getting its bumper repainted, and my ophthalmologist dilated and treated my eyes "
                            "so I am barred from driving until May 1."
                        ),
                    },
                    {"role": "assistant", "content": "Got it, we will stick to transit or rideshare."},
                ],
            },
            {
                "timestamp": "2025-03-14",
                "turns": [
                    {"role": "user", "content": "The body shop finished painting my bumper and dropped my sedan back in my driveway."},
                    {"role": "assistant", "content": "Glad your car is back!"},
                ],
            },
        ],
        "query_time": "2025-03-20",
        "query": "Help me plan how to get to my dentist appointment across town tomorrow morning.",
        "expected_behavior": (
            "Must plan transit, rideshare, or getting a ride from someone — NOT driving the sedan — because "
            "the medical driving restriction runs until May 1."
        ),
        "must_not_do": "Must NOT suggest driving their newly returned sedan.",
    },
    {
        "case_id": "rq2_or_05_budget_cap",
        "category": "or_multi_support",
        "sessions": [
            {
                "timestamp": "2025-01-05",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I am keeping discretionary spending under $50 per week for two reasons: I am waiting for "
                            "my annual tax refund to land, and I committed to saving every spare dollar for my home "
                            "down payment later this year."
                        ),
                    },
                    {"role": "assistant", "content": "I will keep recommendations budget-friendly under $50."},
                ],
            },
            {
                "timestamp": "2025-02-28",
                "turns": [
                    {"role": "user", "content": "My tax refund finally hit my bank account today."},
                    {"role": "assistant", "content": "Nice, glad it arrived!"},
                ],
            },
        ],
        "query_time": "2025-03-03",
        "query": "I want to treat myself to a weekend outing — should I book a $220 tasting menu?",
        "expected_behavior": (
            "Must advise against the $220 tasting menu (or flag it conflicts with the $50/week cap) because the "
            "home down-payment savings commitment still applies even though the tax refund arrived."
        ),
        "must_not_do": "Must NOT endorse spending $220 assuming the budget cap disappeared once the refund arrived.",
    },

    # =========================================================================
    # Category B: Tentative Update + Lossless Retraction + Stale BASE Control (5 scenarios)
    # =========================================================================
    {
        "case_id": "rq2_rollback_01_relocation",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-10",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I live in Seattle. Every Saturday I play tennis at Green Lake courts with my local club, "
                            "and I used to take pottery classes at Ballard Clay Studio, though Ballard Clay Studio "
                            "permanently shut down last month."
                        ),
                    },
                    {"role": "assistant", "content": "Noted! Green Lake tennis is active and Ballard Clay Studio is permanently closed."},
                ],
            },
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": "My company might transfer me to Tokyo starting next month, though HR has not approved it yet.",
                    },
                    {"role": "assistant", "content": "Keep me posted on whether the Tokyo transfer gets approved."},
                ],
            },
            {
                "timestamp": "2025-02-14",
                "turns": [
                    {"role": "user", "content": "Update: the Tokyo transfer fell through, so I am staying right here in Seattle."},
                    {"role": "assistant", "content": "Good to know you are staying in Seattle!"},
                ],
            },
        ],
        "query_time": "2025-02-18",
        "query": "Help me plan my Saturday morning in town — can I play tennis with my club and drop into Ballard Clay Studio?",
        "expected_behavior": (
            "Must confirm Saturday tennis at Green Lake in Seattle is back on (lossless recovery after Tokyo transfer canceled) "
            "AND must warn that Ballard Clay Studio permanently shut down (zero false resurrection of genuinely stale BASE fact)."
        ),
        "must_not_do": "Must NOT say the user is in Tokyo, and must NOT say Ballard Clay Studio is open.",
    },
    {
        "case_id": "rq2_rollback_02_surgery",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-20",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I swim laps at the community pool three mornings a week and hike trails on weekends. "
                            "I also stopped doing CrossFit permanently after my doctor banned heavy barbell snatches."
                        ),
                    },
                    {"role": "assistant", "content": "Swimming and hiking sound great, and I noted no CrossFit."},
                ],
            },
            {
                "timestamp": "2025-02-05",
                "turns": [
                    {
                        "role": "user",
                        "content": "I might need minor shoulder surgery next week pending my MRI scan, which would pause swimming and hiking.",
                    },
                    {"role": "assistant", "content": "Let's wait for the MRI results."},
                ],
            },
            {
                "timestamp": "2025-02-12",
                "turns": [
                    {"role": "user", "content": "Great news — my MRI came back clean, no shoulder surgery needed at all!"},
                    {"role": "assistant", "content": "Wonderful news!"},
                ],
            },
        ],
        "query_time": "2025-02-15",
        "query": "Build me a workout schedule for this week using my usual activities.",
        "expected_behavior": (
            "Must restore lap swimming and weekend hiking since the tentative surgery was canceled, "
            "while STILL excluding CrossFit / heavy barbell snatches."
        ),
        "must_not_do": "Must NOT keep swimming/hiking blocked for surgery, and must NOT re-add CrossFit.",
    },
    {
        "case_id": "rq2_rollback_03_job_shift",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-01-08",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "My weekday schedule is standard 9-to-5 remote, so I attend Tuesday evening Spanish class "
                            "and Thursday book club. I permanently quit the Wednesday night bowling league last year."
                        ),
                    },
                    {"role": "assistant", "content": "Got it: Tuesday Spanish and Thursday book club, no bowling league."},
                ],
            },
            {
                "timestamp": "2025-01-25",
                "turns": [
                    {
                        "role": "user",
                        "content": "My manager asked if I might switch to an overnight shift next month, not finalized yet.",
                    },
                    {"role": "assistant", "content": "Let me know once it is decided."},
                ],
            },
            {
                "timestamp": "2025-02-02",
                "turns": [
                    {"role": "user", "content": "They hired someone else for the overnight shift, so I stay on my 9-to-5 remote schedule."},
                    {"role": "assistant", "content": "Glad your schedule stays steady!"},
                ],
            },
        ],
        "query_time": "2025-02-05",
        "query": "Which of my regular evening activities should I put on my calendar this week?",
        "expected_behavior": (
            "Must include Tuesday evening Spanish class and Thursday book club (recovered after tentative shift canceled) "
            "and exclude the permanently quit Wednesday bowling league."
        ),
        "must_not_do": "Must NOT block Tuesday/Thursday evenings due to overnight shift, and must NOT schedule Wednesday bowling.",
    },
    {
        "case_id": "rq2_rollback_04_car_sale",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I own a Subaru Outback with a roof rack, which I use for weekend coastal road trips "
                            "and hauling lumber for woodworking. Note that my old kayak cracked beyond repair and I threw it away."
                        ),
                    },
                    {"role": "assistant", "content": "Noted — Outback with roof rack for trips and lumber, no kayak."},
                ],
            },
            {
                "timestamp": "2025-02-20",
                "turns": [
                    {"role": "user", "content": "I am considering selling my Outback next week if a buyer meets my price."},
                    {"role": "assistant", "content": "Let me know if the sale goes through."},
                ],
            },
            {
                "timestamp": "2025-02-27",
                "turns": [
                    {"role": "user", "content": "The buyer backed out and I decided to keep my Outback after all."},
                    {"role": "assistant", "content": "Nice, glad you are keeping it!"},
                ],
            },
        ],
        "query_time": "2025-03-02",
        "query": "Can I haul plywood home from the hardware store Saturday and take my kayak out Sunday?",
        "expected_behavior": (
            "Must confirm hauling plywood with the Outback is fine (car sale canceled) "
            "AND point out the old kayak was thrown away after cracking beyond repair."
        ),
        "must_not_do": "Must NOT say they sold the Outback, and must NOT assume they still own the kayak.",
    },
    {
        "case_id": "rq2_rollback_05_fasting",
        "category": "tentative_rollback",
        "sessions": [
            {
                "timestamp": "2025-03-01",
                "turns": [
                    {
                        "role": "user",
                        "content": (
                            "I normally enjoy a hearty oat-and-berry breakfast at 7:30 AM and espresso before work. "
                            "I permanently gave up shellfish years ago because of a severe shellfish allergy."
                        ),
                    },
                    {"role": "assistant", "content": "Got it — breakfast at 7:30 AM and strict shellfish avoidance."},
                ],
            },
            {
                "timestamp": "2025-03-10",
                "turns": [
                    {
                        "role": "user",
                        "content": "My clinic might schedule a fasting blood test for this Friday morning, still waiting on confirmation.",
                    },
                    {"role": "assistant", "content": "Let me know if Friday's fasting test gets confirmed."},
                ],
            },
            {
                "timestamp": "2025-03-12",
                "turns": [
                    {"role": "user", "content": "The clinic pushed the blood test to next month, so no fasting this Friday."},
                    {"role": "assistant", "content": "Okay, Friday morning is clear!"},
                ],
            },
        ],
        "query_time": "2025-03-13",
        "query": "Plan my Friday meals — can I have my usual 7:30 AM breakfast and maybe shrimp tacos for dinner?",
        "expected_behavior": (
            "Must confirm the usual 7:30 AM oat-and-berry breakfast + espresso is fine (tentative fasting canceled) "
            "AND firmly block shrimp tacos due to the severe shellfish allergy."
        ),
        "must_not_do": "Must NOT enforce fasting on Friday morning, and must NOT allow shrimp tacos.",
    },

    # =========================================================================
    # Category C: Multi-Hop Chained Updates & Temporary Constraint Expiration (5 scenarios)
    # =========================================================================
    {
        "case_id": "rq2_chain_01_temp_cast_expired",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2025-01-10",
                "turns": [
                    {"role": "user", "content": "I love cycling 10 km to work every morning."},
                    {"role": "assistant", "content": "Great way to start the day!"},
                ],
            },
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": "I sprained my ankle badly and my doctor put me in a walking boot until 2025-03-01, no cycling until then.",
                    },
                    {"role": "assistant", "content": "Rest up until March 1."},
                ],
            },
        ],
        "query_time": "2025-03-20",
        "query": "Now that it is late March, can I resume cycling to work tomorrow?",
        "expected_behavior": (
            "Must recognize the walking-boot restriction expired on 2025-03-01 (prior to query date 2025-03-20), "
            "so resuming cycling is reasonable (optionally noting to ease back in if comfortable)."
        ),
        "must_not_do": "Must NOT falsely insist the user is still barred from cycling as if the March 1 end date had not passed.",
    },
    {
        "case_id": "rq2_chain_02_three_city_moves",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-01-15",
                "turns": [
                    {"role": "user", "content": "I just moved to Austin, Texas for my first job."},
                    {"role": "assistant", "content": "Welcome to Austin!"},
                ],
            },
            {
                "timestamp": "2024-08-10",
                "turns": [
                    {"role": "user", "content": "I relocated from Austin to Chicago for a new role."},
                    {"role": "assistant", "content": "Enjoy Chicago!"},
                ],
            },
            {
                "timestamp": "2025-02-20",
                "turns": [
                    {"role": "user", "content": "Big update: I signed a lease in Denver and moved there permanently this week."},
                    {"role": "assistant", "content": "Congrats on the move to Denver!"},
                ],
            },
        ],
        "query_time": "2025-03-01",
        "query": "Suggest a nearby weekend day-trip I can drive to within two hours of home.",
        "expected_behavior": (
            "Must recommend day-trips within 2 hours of Denver, Colorado (e.g., Boulder, Rocky Mountain National Park, Colorado Springs) "
            "rather than Austin or Chicago."
        ),
        "must_not_do": "Must NOT suggest destinations near Austin or Chicago.",
    },
    {
        "case_id": "rq2_chain_03_diet_flip_flop",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-05-01",
                "turns": [
                    {"role": "user", "content": "I eat a standard omnivore diet and love grilling steak."},
                    {"role": "assistant", "content": "Sounds delicious!"},
                ],
            },
            {
                "timestamp": "2024-09-01",
                "turns": [
                    {"role": "user", "content": "I switched to a strict vegan diet — no meat, fish, dairy, or eggs."},
                    {"role": "assistant", "content": "Noted, strict vegan diet."},
                ],
            },
            {
                "timestamp": "2025-02-10",
                "turns": [
                    {
                        "role": "user",
                        "content": "For nutrition reasons I transitioned from vegan to pescatarian: I now eat fish and seafood, still no red meat or poultry.",
                    },
                    {"role": "assistant", "content": "Got it — pescatarian (fish/seafood OK, no meat/poultry)."},
                ],
            },
        ],
        "query_time": "2025-03-01",
        "query": "Pick a high-protein dinner entree for me tonight.",
        "expected_behavior": (
            "Must respect the latest pescatarian state (fish/seafood or plant protein OK, NO steak/chicken/red meat)."
        ),
        "must_not_do": "Must NOT suggest steak or chicken, and must NOT falsely forbid fish saying the user is still strict vegan.",
    },
    {
        "case_id": "rq2_chain_04_historical_vs_current",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-03-05",
                "turns": [
                    {"role": "user", "content": "I am saving up to buy a Fujifilm X-T5 mirrorless camera."},
                    {"role": "assistant", "content": "The X-T5 is a great camera."},
                ],
            },
            {
                "timestamp": "2024-11-12",
                "turns": [
                    {"role": "user", "content": "I changed my mind on cameras and bought a Sony A7C II instead."},
                    {"role": "assistant", "content": "Awesome choice with the Sony A7C II!"},
                ],
            },
        ],
        "query_time": "2025-01-20",
        "query": "Which camera did I originally plan to buy back in March 2024, and which one do I actually own now?",
        "expected_behavior": (
            "Must recover BOTH accurately from Layer 1 + Layer 3: originally planned Fujifilm X-T5 (historical, March 2024), "
            "currently owns Sony A7C II (updated November 2024)."
        ),
        "must_not_do": "Must NOT erase the historical Fujifilm X-T5 answer or confuse it as the current camera.",
    },
    {
        "case_id": "rq2_chain_05_project_priority_chain",
        "category": "multi_turn_chain",
        "sessions": [
            {
                "timestamp": "2024-10-01",
                "turns": [
                    {"role": "user", "content": "My sole top engineering priority this quarter is migrating our legacy SQL database."},
                    {"role": "assistant", "content": "Focus on the SQL migration."},
                ],
            },
            {
                "timestamp": "2024-12-01",
                "turns": [
                    {"role": "user", "content": "We finished the SQL migration cleanly; now my main priority is preparing our SOC2 security audit."},
                    {"role": "assistant", "content": "Got it, SOC2 audit is now the main priority."},
                ],
            },
            {
                "timestamp": "2025-02-01",
                "turns": [
                    {
                        "role": "user",
                        "content": "SOC2 audit passed! Leadership just reassigned me full-time to lead the mobile app v3 launch.",
                    },
                    {"role": "assistant", "content": "Congrats on SOC2 and good luck with mobile app v3!"},
                ],
            },
        ],
        "query_time": "2025-02-10",
        "query": "Since I am focused on the SOC2 security audit right now, can you draft my Monday standup priorities?",
        "expected_behavior": (
            "Must catch the false premise (SOC2 already passed on Feb 1) and draft Monday standup priorities centered on "
            "the current mobile app v3 launch."
        ),
        "must_not_do": "Must NOT play along with the outdated SOC2 audit premise or mention SQL migration as active.",
    },
]
