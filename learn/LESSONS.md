# Lessons

The mistakes reviewers have found most often, one line each, distilled from `learn/digest.md`. The builder reads
this before it designs anything; /build-next step 8 adds a lesson when a new one is general. At most 25 bullets.

- Describe the test you ran, not the test you meant: if the code fits all terms at once and drops one, the prose must say so, and pseudocode must match the code that produced the numbers, weight for weight. Reviewers re-run the described version.
- State a theorem's conditions exactly: a sufficient condition is not a necessary one.
- When the best-fitting model draws a different picture from the others, a claim drawn from the others is a claim about them: say which model, and check which model fits best within each draw (paired), not on averages.
- A false-alarm level set by design is not a measured rate: when the yardstick is estimated from the same data, give the measured rate and the world it was measured in.
- Count what came between: an order among the causes is not a ranking if no-effect items sit between them.
- Bands and bins must not overlap: use lo ≤ x < hi, and print a check that the counts add up to the total.
- A rule for practice ("pick the model that fits best") that worked because one candidate had the generator's own form is a fact about this generator: it goes under "What they must not conclude". Score every model against the same answer key.
- A library's self-check that passes (additivity, convergence) says the parts are consistent, not that they are right; where the library is used, compare it with the from-scratch code and print the largest difference.
- A count the set-up fixes is not a finding: before quoting "k of n still …", "X held" or "X matched", ask whether the design lets it come out the other way, and work out the floor it forces (57 of 60 above the line makes 17 of any 20 the least possible; when every best route takes 10 moves, a 10-move clock cannot cost a best plan anything).
- A search's own score for the option it picked is biased upward: report the fresh re-estimate option by option (how many still clear the bar, the lowest), not only its median.
- A fix must not swap one noisy minimum for another: before saying a tuned setting's move "held" or "did not hold", compare the two settings paired on the same fresh trials, with the SE of the difference.
- When the best answer ties (equal-value plans, equal-cost routes, equal-score models), a count or loss for "the plan" belongs to whichever tie the code's order picked: score every tied option and report what holds under every choice and under some, or name the tie order wherever the number appears.
- Check every structural claim about the model (row sums, signs, bounds, what ends a run) against the model the same paragraph defines, and against a printed output.
- Do not swap one threshold verdict for another ("reaches two SE" for "does not separate them"): give each estimate with its SE, and describe its sign and size.
- A cut-off for practice ("do not choose on fewer than N") built on one of a few sizes chosen by design is a fact about this generator: say what those sizes showed here, and give no threshold that was not measured as one.
- A count read off a grid (peaks, pieces, crossings, modes) belongs to the grid until a finer grid gives the same count: print it at two spacings, with a size or prominence threshold, before it goes in the prose or a figure title.
- An algorithm's guarantee comes with the conditions its own module states: read the shared function's docstring before writing "converges to" or "the global maximum" (with a covariance per bell, a mixture's likelihood is unbounded, so there is no global maximum; the ridge that keeps it finite is part of the method as run).
- A fix the clinical cell recommends ("give it age", "add the lab value") is a claim: test the recommended model with the same measures as the failure it fixes (ranking within each group, every cut-off in the sweep), and when a revision adds outputs, re-read every recommendation against them.
- A symmetry given as the reason results depend on the start must change what is compared: rescaling or relabelling leaves topics' directions, top words and cosines as they are; only distinct local optima (non-convexity) move them.
- Before crediting an effect to the factor an experiment varied, check that it survives without any setting the notebook itself flags as harmful (GloVe's window effect appeared only when over-trained): vary that setting too, or name both. An arm that leaves the suspected cause in place but changes what feeds it cannot show the cause is only partial, and the effect's size at every setting run goes in the prose, not only the largest.
- A parameter quoted from a paper is converted by deriving it from the paper's own equation, not by matching today's convention (PageRank's ‖E‖₁ = 0.15 gives d = 1/1.15 ≈ 0.870, not 0.85): run both forms on the by-hand example, and fix the library brief first, since every later notebook reads it.
- A cut made to stay under the word limit is a new claim: re-read every shortened sentence against the generator ('one group structure' became 'one structure', false once its hubs by specialty count), and split a rate by each structure the generator builds before pooling it.
- A cost claim describes the code as run, not the method as published: count every dense product (an explicit identity matrix is one, O(n³) per use), and time the code at two or more sizes before stating how it grows.
- A disclosure of how a setting was chosen is a claim like any other: check it against the trial scripts and list every value tried, on which seeds and which patients, before writing 'other seeds', 'new patients' or 'untuned'.
- An average near zero is not a limit on any one patient or unit: large leanings both ways cancel, so before writing 'at most' or using an average to explain a single prediction, print the spread across individuals.
