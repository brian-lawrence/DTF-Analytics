# Three-minute video — recording plan

**Aim for 2:35–2:50.** Record your own voice while showing the dashboard, using aggregate charts and conceptual diagrams. Avoid exposing the raw dataset, private player-level records, personal information or restricted materials. Practice once and check the exported duration is less than three minutes.

### 0:00–0:25 — Research overview

"Most basketball defensive metrics value what happens at the end of a play: a steal, a block, or a contested shot. But good defense also changes where the ball handler can go before that shot. I built Defensive Threat Funneling to study that influence using professional basketball tracking."

### 0:25–1:05 — Threat & destination

"Using ten ACB games, I synchronized tracking and event data and constructed a time-discounted expected-threat map over fifty court regions. Next I predicted the distribution of ball-handler locations two seconds into the future. One model used offensive context alone; another also included defensive position, pressure, angle and closing velocity. The difference between the two distributions, weighted by the expected threat of each region, is DTF. Positive values indicate lower predicted threat when defensive context is included."

### 1:05–1:35 — Model evaluation

"I evaluated the models on held-out games rather than randomly splitting tracking frames. The best movement model reduced endpoint error by nearly thirty-six percent from constant velocity. The defense-aware random forest also improved destination log loss over a spatial-frequency baseline. But average DTF is close to zero, and its uncertainty interval crosses zero. This matters: I am measuring a statistical association, not claiming the defense caused a reduction in points."

### 1:35–2:12 — Personalized threat, disruption and shot quality

"The framework also includes attacker-specific threat surfaces based on regional shooting profiles. These change how the same destination distribution is valued. I then studied a separate question: does defensive information change the probability of continuing, passing, shooting or turning the ball over? Finally, shot quality suppression compares the expected shot value at observed defender distance versus a contextual reference. Tight pressure was associated with about five hundredths of an expected point of suppression per reliable-reference shot in the sample."

### 2:12–2:42 — Practical use and close

"The dashboard allows coaches and analysts to explore differences by location, pressure and individual examples, alongside model disagreement and sample coverage. With just ten tracking games, I avoid presenting a definitive player ranking. The long-term goal is an open-source set of reusable tools for studying how defensive positioning shapes the options available to an offense, before the final shot."

**Upload:** publicly accessible YouTube video, not private. Verify link opens while signed out. Use the title "Defensive Threat Funneling — Analytics Cup 2.0".
