# The Little Book of Clinical ML

*One idea and one figure per page. Generated from 205 built notebooks; regenerated on every build.*

## 00 — Mathematical Foundations

### Vectors, Matrices & Operations

Think of a lab report as a set of coordinates. A patient with twelve test results is one point in a twelve-direction space, and the arrow from the "all results zero" point to that patient is their **vector**. A table of many patients, one row each, is a **matrix**. Two patients are alike if their arrows point the same way: the **dot product** multiplies their results test by test and adds the products up (big when both are high on the same tests), and the **cosine** divides out how long each arrow is, leaving only the angle, from 1 (same direction) through 0 (unrelated) to −1 (opposite). A section commander reading two patrol reports does the same thing: do both reports flag the same grid squares, regardless of how long each report is? Three warnings come with it. The answer changes if one test is written in different units, because that stretches one direction of the space. The cosine also changes if zero is moved, say by measuring every test from the average patient rather than from nought, because every arrow then starts from somewhere else; the straight-line distance between two patients (**Euclidean distance**) stays the same. And a test that is a copy of another adds no new direction, which the **rank** (the number of genuinely independent tests) counts.

> 📈 *Multiplying one biomarker by ten or a hundred\nlowers the AUC of both measures*

<sub>P1 · predict · `00_mathematical_foundations/01_linear_algebra/01_vectors_matrices_operations.ipynb`</sub>

### Eigenvalues & Decomposition

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `00_mathematical_foundations/01_linear_algebra/02_eigenvalues_decomposition.ipynb`</sub>

### SVD & Low-Rank Approximation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *{len(te)} test patches, stored as {H + W + 1} numbers each (rank 1): {A_.bits[1]:.3f} bits with the cut-off set on full patches, {B_.bits[1]:.3f} with it re-set at rank 1*

<sub>P1 · predict · `00_mathematical_foundations/01_linear_algebra/03_svd_low_rank_approximation.ipynb`</sub>

### Derivatives, Chain Rule, Jacobians & Hessians

Picture walking a hill path in thick fog, with only your feet to tell you about the ground. The *derivative*, or *slope*, is how steeply the ground rises under your feet. On a dose–response curve (response plotted against dose) it is how much a patient's response changes for each extra unit of dose, at the dose they are on now: a positive slope says more drug gives more response, a negative slope says less drug does. The *second derivative*, or *curvature*, says whether the path is getting steeper or flatter as you walk; near a hilltop it flattens and then tips downhill. The *chain rule* handles rates that pass through a middle step, as in a drug calculation: if the response rises by a set amount per unit of blood level, and each tablet raises the blood level by a set amount, each tablet raises the response by the two amounts multiplied together. When several inputs move several outputs at once, the table of all those rates is the *Jacobian*. The table of how each slope changes as each input changes is the *Hessian*. A hilltop curves down in every direction, a bowl curves up in every direction, and a *saddle*, like a mountain pass, curves up one way and down the other. Three warnings come with all of this. The slope describes only the ground just under your feet, so one long stride can carry you over the top and down the far side. A slope worked out from two readings with random scatter, taken close together, is mostly scatter. And one curve drawn through many patients gives them all the same hill: if one patient's best dose is really somewhere else, the curve can point that patient the wrong way.

> 📈 *(central figure)*

<sub>P2 · decide · `00_mathematical_foundations/02_calculus/01_derivatives_chain_rule_jacobians_hessians.ipynb`</sub>

### Probability Fundamentals & Bayes

Think of a smoke alarm in a large block of flats where real fires are rare. It rings for most real fires, but now and then it also rings for burnt toast. Toast burns far more often than flats catch fire, so most rings are toast. A screening test works the same way. Four terms carry the sums. *Prevalence* is the share of the people screened who have the disease. *Sensitivity* is the share of people with the disease whom the test calls positive. *Specificity* is the share of people without the disease whom the test calls negative. The *positive predictive value* (PPV) is what a patient with a positive result wants to know: of everyone who tests positive, the share who really have the disease. *Bayes' rule* is the sum that turns the first three into the fourth. The same sum can be done with counts of people, which the psychologist Gerd Gigerenzer calls *natural frequencies*. This notebook's patients are not real. A *generator*, a computer program, makes them up by fixed rules, so the truth about every patient is known. In one simulated clinic of 10,000 made-up patients at prevalence 0.01, 86 had the disease and the test caught 68 of them; it also flagged 2,161 of the 9,914 who were well. So 68 of the 2,229 positives were ill, 1 in 33, although the generator's rules make the test right for 0.788 of the ill and 0.788 of the well. The chance of disease before a test is the *prior*; the chance after it is the *posterior*. A second result updates the posterior again. Each positive multiplies the *odds* (the chance of having the disease divided by the chance of not having it) by 3.72, and each negative multiplies them by 0.269. That is right when the second result makes its own mistakes, independently of the first. Two alarms over the same toaster ring for the same burnt toast, so the second ring adds little. In this notebook the same blood sample run twice behaves like that, because the generator makes the second result nearly a copy; how near a real one comes is not tested here.

> 📈 *(central figure)*

<sub>P1 · explain · `00_mathematical_foundations/03_probability/01_probability_fundamentals_bayes.ipynb`</sub>

### Distributions & Sampling

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `00_mathematical_foundations/03_probability/02_distributions_sampling.ipynb`</sub>

### MLE & MAP Estimation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `00_mathematical_foundations/03_probability/03_mle_map_estimation.ipynb`</sub>

### Gradient Descent Variants

A *risk score* adds up a patient's age and test results, each multiplied by a weight, and turns the total into a chance between 0 and 1 of being high-need (in the complex or frail group). Fitting the score means finding the weights. The *loss* is the score's average penalty over the patients it is fitted to: small when it gives high chances to the patients who were high-need and low chances to the rest, and largest for confident wrong answers. Picture the loss as a valley floor in fog, with the best weights at its lowest point. You cannot see the bottom, but you can feel the slope underfoot. That slope is the *gradient*: which way the penalty rises fastest, and how steeply. *Gradient descent* takes a step the other way, downhill, and repeats. The length of each stride is the *learning rate*.

The variants differ in how many patients' records you read before each step. *Batch* gradient descent reads all 8,000 and takes one careful step: an exact direction, but only one step per *epoch* (one pass through every patient). *Stochastic* gradient descent (*SGD*) reads one patient and steps at once: 8,000 quick steps per epoch, but one patient's direction can point the wrong way for everyone else. *Mini-batch* reads a handful, here 64, and steps: a compromise. Too long a stride overshoots the valley floor and the fit bounces from side to side instead of settling. With a fixed stride the one-patient and handful versions never stop moving; they jitter near the bottom. A patient whose chance sits near the review cut-off (the chance at or above which a review is offered) can then be in or out of the review list depending on when the fitting stopped.

> 📈 *Same rate {LR1}, same {EP1} passes through the patients*

<sub>P2 · decide · `00_mathematical_foundations/04_optimisation/01_gradient_descent_variants.ipynb`</sub>

### Constrained Optimisation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `00_mathematical_foundations/04_optimisation/02_constrained_optimisation.ipynb`</sub>

### Entropy, Divergence & Mutual Information

Think of the question on a ward round: does this patient have the disease? Before any test there is already a chance, the share of patients like this one who have it (the *prevalence*). *Entropy* measures how much doubt a chance leaves, in *bits*. One bit is the doubt in a fair coin toss, a chance of one half; a chance of 0 or 1 leaves no doubt at all. Entropy is also the average *surprise* when the truth comes out: a patient called "probably well" who turns out ill is a big surprise, and one who turns out well is a small one. A test result changes the chance, and so the doubt. The *mutual information* between a test and the disease is how much doubt the test removes, averaged over everyone tested. That average is never below zero, yet for one patient a result can add doubt. This notebook's patients are made up by a *generator*, a computer program following fixed rules, so each patient's true chance is known. In its clinic 0.1525 of patients were ill: 0.616 bits of doubt. A positive result on one biomarker (a blood-test reading) moved a patient's chance to 0.433, close to a coin toss, with 0.987 bits of doubt; a negative moved it to 0.059. Averaged over everyone, the doubt fell to 0.489 bits. *KL divergence* measures how far a *risk model*, a formula giving each patient a chance of disease, puts its chances from the true ones, as the extra surprise per patient that trusting the model costs. It is zero only when the two agree, and it has no limit when the model says "certainly not" to a patient whose true chance is above zero.

> 📈 *(central figure)*

<sub>P1 · explain · `00_mathematical_foundations/05_information_theory/01_entropy_divergence_mutual_information.ipynb`</sub>

### Stability, Precision & Solvers

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `00_mathematical_foundations/06_numerical_methods/01_stability_precision_solvers.ipynb`</sub>

## 01 — Programming & Data Foundations

### Python Patterns for Health Data

The job is to count a feed of observation lines, pick out the red flags and add up the points. NEWS2 gives each vital sign 0 to 3 points by the band its value falls in, and a 3 on any single vital is a red flag that calls for urgent review. Think of a nurse asked to do this for the whole hospital. She could photocopy every chart onto a trolley first and count from the trolley: that is a **list**, everything held at once, and the trolley gets heavier with every chart. Or she could walk the wards, read each chart at the bedside, add it to a tally sheet and move on: that is a **generator**, each item made only when it is wanted, so all she carries is the tally and the sheet for the round she is on. Both give the same count. Writing "for each chart, do this" as a **loop** or as a **comprehension** (the same instruction squeezed onto one line) is a choice of wording, not of method. **NumPy** is like the lab analyser that takes a whole rack of samples at once instead of pipetting one tube at a time: very fast once the rack is loaded, but loading the rack is work too. A **dataclass** is a pre-printed chart with labelled boxes, instead of a blank sheet where everyone must remember that the sixth item on the line is the value. And a box the monitor left blank must be counted as missing, never given points: a computer that has not been told what a blank means may still produce an answer, and a wrong one.

> 📈 *Same counts in all {len(OK)} runs; the list held {MEM[*

<sub>P4 · predict · `01_programming_data_foundations/01_python_patterns/01_python_patterns_for_health_data.ipynb`</sub>

### NumPy — Arrays, Broadcasting, Linear Algebra & einsum

Think of a patch as a tray of 256 tubes in 16 rows of 16, each tube holding one brightness reading (one **pixel**). NumPy calls a block of numbers like this an **array**, and a stack of 4,000 trays is one array with three directions: patient, row, column. Working **vectorised** means giving one instruction for the whole stack, "take each tray's background off every tube in it", like a lab analyser that takes a full rack, instead of a **loop** that walks to each tube in turn. The reader does four things to every patch. **Windowing** is the viewing screen's brightness setting: readings below the window's floor show black, readings above its ceiling show white, and the range in between is stretched across the grey scale. The **background** is the patch's typical reading, its **median**: put the 256 windowed readings in order and take the point halfway between the middle two, the 128th and the 129th. A **3×3 average** lays a small frame on the patch at every position and averages the nine readings inside it, so one stray bright pixel counts for a ninth while a lesion filling the frame counts in full; **einsum** is NumPy's shorthand for writing that averaging as sums over named directions. The **score** is the brightest frame's average minus the background, and a patch scoring at or above the **cut-off**, a line drawn using a first group of patients, is called "lesion". Three habits decide whether an instruction does what was meant. An array's **shape** is its count of entries along each direction: the whole stack is 4,000 × 16 × 16. One background number per patient, kept as 4,000 trays of a single tube each, has shape 4,000 × 1 × 1; a direction that holds only one entry has **length 1**. **Broadcasting**: when two arrays of different shapes are combined, NumPy pairs their directions starting from the last one, and wherever one array has length 1 it reuses that single entry all along the other array's direction, as one row of drug-round times on a chart applies to every patient on it. If the shapes pair up by accident, say 16 backgrounds set against the 16 columns, it reuses them along the wrong direction and raises no error. **Views and copies**: part of the stack can be taken as a **view**, a window onto the same tubes, or as a **copy**, a second rack poured out. A view costs almost no memory, but whatever is poured into a view lands in the original rack. **Whole numbers in 8 bits** can only hold 0 to 255, so taking away more than a reading holds goes round like a car's mileometer: 70 take away 77 gives 249, not minus 7.

> 📈 *Dropping keepdims: {OUTCOME[K[0][0]]} at batch 1;\n{OUTCOME[K[1][0]]} (by up to {K[1][2]:.4f}) at 16; {OUTCOME[K[2][0]]} at {BATCH[2]}*

<sub>P1 · predict · `01_programming_data_foundations/02_numpy/01_numpy_arrays_broadcasting_linear_algebra_einsum.ipynb`</sub>

### pandas — DataFrames, GroupBy, Merge & Reshape

Picture the extract as a ward register: one line per admission, one column per kind of entry. pandas holds it as a **DataFrame**, a table in which every column has one **type**: whole numbers, decimals or text. Reading a file, pandas guesses each column's type from all of its entries, so one word such as "none" in a column of counts turns the whole column into text, and one blank box turns whole numbers into decimals. A blank is stored as **NaN**, "not a number". Three habits then decide what a blank does to a patient: an average leaves it out, as if the patient were not there; a question such as "are the points 7 or more?" asked of a blank gets the answer no; and a code such as 999 for "age unknown" is not a blank at all, just a very old patient. **Grouping** (`groupby`) sorts the lines into piles, one per department, and works something out for each pile: its **size** counts the lines, its **count** counts only the filled boxes, its **mean** averages the filled boxes. "cardiology" and "cardiology " with a trailing space make two piles, and a line whose label is blank goes in no pile unless pandas is told to keep it. A **left join** (`merge`) looks each admission's GP practice up in a second table, the directory of community nursing teams, and copies the team across. Every admission is kept: if the practice is not found, the team box stays blank; if it is listed twice, the admission is copied twice. **Reshaping** turns the long list into a grid (`pivot`, `pivot_table`), say one row per patient and one column per department, or a grid back into a list (`melt`); when two stays land in one square of the grid, `pivot` refuses, and `pivot_table` combines them, by averaging unless told otherwise. The admissions are made up by a program, a **generator**, that keeps the clean register, so every step can be checked against the list the register gives. Against that list, **sensitivity** is the share of patients due a call who get one, and **specificity** the share of the others who are not called.

> 📈 *(central figure)*

<sub>P2 · decide · `01_programming_data_foundations/03_pandas/01_pandas_dataframes_groupby_merge_reshape.ipynb`</sub>

### Matplotlib, Seaborn & Plotly

A chart is a handover written in ink. Like a handover, it decides what to keep before anything is drawn. "Bed 4's heart rate is 42.9 beats a minute higher on day 7 than on day 1" keeps who and when; "the ward's average heart rate crept up this week" keeps when but not who; "bed 4 averaged 97.8 beats a minute this week" keeps who but not when. Every kind of chart makes one of these choices. It first **reduces** the numbers (averages them over patients, over hours, or not at all), then turns each number that is left into a **mark**: a height read against an **axis**, the ruler at the chart's side, or a colour looked up in a **colour key**, a strip of colours running from low to high. A chart that drops who can name no patient; one that drops when can only compare whole weeks, in which a climb that started late is diluted. **matplotlib** is the Python library that draws whatever marks it is given; **seaborn** sits on top of it and does the reducing for you from a table; **plotly** writes the chart as a description that a web browser draws, so the chart can respond, for example to a **slider** that steps the display from one patient to the next. To score a chart, take the one number per patient that its most prominent mark shows (a bar's height, the right-hand end of a line) and ask: picking one deteriorating and one stable patient at random, how often does the chart put the deteriorating one higher? That chance is the **AUC** (area under the curve): a coin toss gives one half, and 1 means every deteriorating patient sits above every stable one. A screen is a grid of dots, **pixels**; when a chart has more patients than rows of pixels, several patients share a row and their colours are mixed. How different two colours look is measured as **ΔE** (delta E), a distance built to follow the eye: the smaller it is, the harder the two are to tell apart. Some readers, mostly men, see reds and greens as closer than others do (**colour-vision deficiency**), and a published formula shows how a colour looks to them. The **data ink** is the share of a chart's ink that is data rather than frame, grid, shading or labels, counted as the inked dots that change when the data are wiped off. The ward is made up by a program, a **generator**, which records who truly deteriorated, so every chart can be checked against it.

> 📈 *The same {W.size} heart rates, ten charts: the four that keep each patient\*

<sub>P4 · predict · `01_programming_data_foundations/04_visualisation/01_matplotlib_seaborn_plotly.ipynb`</sub>

### Missing Values, Outliers & Coercion

_(plain paragraph not yet written — teach-back pending)_

> 📈 *{mech}: deletion and mean × {S1.loc[(mech, *

<sub>P2 · decide · `01_programming_data_foundations/05_data_wrangling/01_missing_values_outliers_coercion.ipynb`</sub>

### SQL for Health Data

Think of a pharmacy's records as three boxes of cards. The patient box has one card per patient: age band, whether an adverse event (harm put down to their medicines) was recorded, and which group they are in: the **derivation** group the rates are learnt from, or the **held-out** group kept back to test on. The prescription box has one card per drug a patient takes, and the condition box one card per long-term condition. **SQL** (Structured Query Language) is a way of writing a request, a **query**, to the clerk who keeps the boxes, in steps.

**Filter** (`WHERE`): pull out only the cards wanted, here the derivation patients' drugs. **Join** (`JOIN`): lay together cards that share a patient number; laying the prescription box against itself lists every pair of drugs a patient takes. **Aggregate** (`GROUP BY`): sort those pairs into one pile per pair of drugs and count each pile: the patients holding the pair, and how many of them had an adverse event. That share is the pair's **rate**. **Window** (`ROW_NUMBER() OVER (PARTITION BY …)`): for each held-out patient, line their pairs up by rate and number them 1, 2, 3 without merging the cards, so pair number 1 is their riskiest. **CTE** (common table expression, `WITH`): give each step's result a name so the next step can use it, and send the whole chain as one request. A held-out patient's **score** is their riskiest pair's rate, or 0 if they hold no pair seen in enough derivation patients, and they are **flagged** when the score reaches a set cut-off.

The clerk is a program, called a database **engine**, and this notebook hands the same written request to two. SQLite works through the cards one at a time. DuckDB keeps each kind of entry (all the patient numbers, all the drug names) in its own drawer, works in batches, and can share the work among several helpers, called **threads**. An **index** is a sorted list of patient numbers that says where each patient's cards are, so the clerk need not search the box. The request says what is wanted, not how to find it. If it leaves a choice open, such as which of two equal rates goes first, two clerks may choose differently; a **tie-break** is the line in the request that settles it.

The trap: once cards are joined, a patient sits on as many lines as they hold drugs, so counting lines is not counting patients. pandas, Python's table library, can do the same steps, so one answer can check the other. To judge the score, **sensitivity** is the share of held-out patients with an adverse event who are flagged, **specificity** the share without one who are not, and the **AUC** the chance that a held-out patient with an event scores above one without (a coin toss scores one half, a perfect score 1). The records are made by a program, a **generator**, whose rule for adverse events is known, so the query can be checked against the truth.

> 📈 *Derivation: the 3 certain pairs rated {R.ae_rate.max():.3f}; {top0.pair}, no effect\nin the generator, {top0.ae_rate:.3f}; {sm.pair} ranked {sm[*

<sub>P4 · predict · `01_programming_data_foundations/06_sql/01_sql_for_health_data.ipynb`</sub>

### Git Workflows for Analysis

Think of git as a records office that never shreds anything. Each time an analyst **commits** (saves a snapshot of the project), the office files a copy of every file that changed under its **hash**: a 40-character fingerprint worked out from the file's exact contents, so the same contents always get the same fingerprint and changing even one character gives a different one. It then writes a slip listing the fingerprints, who saved it, when, and which slip came before. The chain of slips is the **history**; the office is the **repository**; a **clone** is a full copy of the office, history included. A **branch** is a bookmark on one slip, so two analysts can each try a change to the model without touching the other's work. A **merge** joins two branches by comparing each with the slip they both started from: a line only one of them changed takes that change; where both changed the same line, or lines next to each other, git stops, marks both versions (a **conflict**) and waits for a person. Deleting a file only means the next slip leaves it out; every earlier copy stays filed. So an **extract** (a file of patient records pulled from the hospital's database) committed once, with each patient's **NHS number** (the ten-digit number that identifies every NHS patient), stays in every clone. **DVC** (Data Version Control) works like a cloakroom: the extract goes into a separate store, the **cache**, filed under its own fingerprint, and git keeps only the ticket (fingerprint, size and file name), which names exactly which extract a model learned from and carries no patient's details. The model here predicts which patients will **deteriorate** (become seriously unwell) within 48 hours. It is judged on later weeks it did not learn from by its **AUC** (the chance it ranks a randomly chosen patient who deteriorated above one who did not: guessing scores a half, a perfect ranking 1), its **sensitivity** (the share of patients who deteriorated whom it alerted) and its **specificity** (the share of the others whom it left alone).

> 📈 *Code in git, data by its fingerprint: {in_git} NHS numbers in git, {in_cache:,} in the DVC cache*

<sub>P4 · predict · `01_programming_data_foundations/07_git/01_git_workflows_for_analysis.ipynb`</sub>

### Reproducible Clinical Analysis

An analysis is reproducible when anyone who runs it again on the same data gets the same numbers. Three things in this notebook stop that. *Chance inside the calculation.* The **effect** is the treated patients' average 12-week symptom score minus the control patients' (lower is better), in **SD**, the standard deviation: the typical spread of scores between patients. It uses no chance at all. The trial is made up: a program, the **simulator**, wrote its 800 patients and set how much the treatment changed each treated patient's score, so the right answer is known. The average of those changes is the **true effect**, the number the effect is an estimate of. The **p-value** comes from a **permutation test**: if the treatment did nothing, the labels "treatment" and "control" would be arbitrary, so the computer relabels the patients at random 2,000 times and counts the share of relabellings whose gap between the two averages is at least as large as the real one. That share is the p-value: how surprising the real gap would be if the treatment did nothing (small means surprising; it is not the chance the treatment works). Like a poll of 2,000 people, another 2,000 relabellings give a slightly different share; that wobble is the **Monte Carlo error**. The relabellings come from a **random-number generator**, a machine that deals numbers that look random, and its **seed** is its starting setting: the same seed, given to the generator that does the dealing, deals the same numbers every time. NumPy, the maths library used here, also keeps one shared generator, whose seed is the **global seed** (set by `np.random.seed`); the permutation test makes its own generator and never draws from the shared one, so setting the global seed alone leaves the test unseeded. *Memory.* A **notebook** (a document that mixes code with its results) runs in **cells**, boxes of code, and its **kernel** is its memory: a cell run again works on whatever the memory holds now, like recalculating yesterday's dose on a drug chart from today's weight: the line looks the same, but it now rests on a different number. Each cell shows a **run number** in square brackets; 1, 2, 3 … down the page means one run from the top. *Order.* The analysis takes the trial's five **sites**, its recruiting centres, one after another; when one seeded generator deals to them in turn, a different order can hand a site different numbers. That order can change unseen. A **process** is one fresh session of Python, the programming language the analysis is written in, and Python lists the members of a **set** (an unordered collection) of text in an order scrambled by a hidden **hash seed**, drawn afresh for each session unless it is fixed. This notebook holds the site codes as text ("site 1"), so their order is scrambled. The simulator wrote them as whole numbers, 1 to 5, and those Python does not scramble: they come out in the same order in every session. A database can also return the same 800 patients in a different row order: the seed deals the same numbers, but they land on different patients. An **md5 fingerprint**, a short code computed from a file's exact bytes, changes if even the row order changes. **ITT** (intention to treat) analyses every patient in the arm they were randomly assigned to; a **subgroup** analysis repeats it on a slice: **milder** patients (below-average severity at the start) and **more severe** ones. In all, the analysis reports eight p-values: all patients, milder, more severe, and each of the five sites on its own.

> 📈 *(central figure)*

<sub>P3 · explain · `01_programming_data_foundations/08_reproducibility/01_reproducible_clinical_analysis.ipynb`</sub>

### Testing, Modular Code & Packaging

A hospital laboratory runs quality-control samples every morning: samples whose right answer is known, so a wrong reading stops the analyser before it reaches a patient. A **test** is the same idea for code: a few lines that run one piece of the program on an input whose right answer is known, and fail loudly if the answer comes out wrong. **pytest** is the standard tool that runs every test and reports which passed. A **smoke test** checks only that a piece of code runs on one simple input and returns output of the right shape. A **unit test** checks one small piece, a **function** (a named step such as "clean the extract", the extract being the file of measurements the hospital system sends), on a hand-picked example. Splitting one long script into such functions is **modular code**; putting them in a **package**, a folder the Python language can load like any ready-made library of code, lets each step be tested on its own. How good is a set of tests? A laboratory can test its own checks by slipping in samples with deliberate errors, such as a swapped label, and counting how many the checks catch. **Mutation testing** does the same for code: it makes **mutants**, copies of a function each with one deliberate slip (a "times" turned into "divide", a 10 into an 11), and counts how many the tests catch; the share of all mutants caught is the **mutation score**. A slip matters to patients only if it changes their **flag** (a predicted stay of 7 days or more) or **crashes** the program (stops it with an error), so each mutant is also **shipped**: the score is retrained on the 500 **development** patients it learns from, with the slip in place, and then run on **unseen** patients, ones it never learned from. A **frozen** model is the other case: the numbers it learned before the slip are kept, and only the slipped code runs. Some slips change no flag, so the share that matters is the tests' **sensitivity** to harmful slips: of the mutants that change a flag or crash, the share the tests catch, just as a screening test's sensitivity is the share of ill patients it catches. It is not the mutation score, which also counts the slips that changed no flag. The tests' **specificity** is the share of correct code they let through. **Property-based testing**, here with the **Hypothesis** library, replaces hand-picked examples with rules that must hold for every input, such as "a measurement that is the same for every patient scores 0"; it invents hundreds of inputs to try to break a rule and **shrinks** any breaking input to a simpler one that still breaks it. Each run starts from a **seed**, a number that fixes which inputs it invents for as long as the code stays the same, so twenty seeds are twenty different hunts. A hunt that breaks nothing is not proof: it may never have met the input that would break a rule, or the fault may be one that no rule covers. The rules here are about **z-scores**, which put each measurement on one ruler: how many **standard deviations** (SD, the typical spread between patients) a patient sits above or below the average. A **type** is a label on an input saying what kind of value it must be (a number; one of two units for albumin, a blood protein; in these made-up patients a lower albumin goes with a longer stay); here it is checked as the data arrive. Scoring patients in a **batch** means scoring a group together, from a whole night's patients down to one patient on arrival. A **characterisation test** records what the old script outputs and checks whether the new code gives the same. Tests check the code, and a type only the kind of value, so a wrong number of the right kind passes both. A **daily average check** looks at the values themselves, as a laboratory's control chart does: from days when nothing was wrong it learns the usual average, and it **rings** when a day's average strays more than a set number of **standard errors** from it (one standard error is how far the luck of which patients came in typically moves a day's average).

> 📈 *(central figure)*

<sub>P4 · predict · `01_programming_data_foundations/09_software_engineering/01_testing_modular_code_packaging.ipynb`</sub>

## 02 — Statistical Foundations

### Central Tendency, Dispersion & Shape

Picture a year of one ward's discharges written on cards, one card per patient, laid in a line from the shortest stay to the longest. The **median** is the stay on the middle card: half the patients went home no later, half no sooner (with an even number of cards, it is halfway between the two middle ones, so it need not be anyone's actual stay). The **mean**, or average, is what every patient would get if all the **bed-days** (one bed occupied for one day) were pooled and shared out equally. One patient who stays four months adds as much to that pool as twenty who stay six days, so a few long stays pull the mean along the line past the middle card. Spread, too, can be measured around the mean or around the middle card. The **standard deviation (SD)** is the typical distance of a stay from the mean, built from squared distances so that the cards furthest out count most. The **interquartile range (IQR)** is the width of the middle half of the line once the shortest quarter and the longest quarter are set aside, and the **median absolute deviation (MAD)** is the middle one of the cards' distances from the middle card. A **trimmed mean** averages what is left after setting aside the shortest tenth and the longest tenth. **Shape** is how the cards bunch up. **Skewness** measures lopsidedness: 0 when stays straggle out equally on both sides, positive when a tail of long stays stretches to the right. **Excess kurtosis** measures how much of the spread comes from a few cards very far out. The **Normal curve**, the symmetric bell, scores 0 on both, and describing stays as "mean ± SD" quietly assumes it. Measures built from the order of the cards (median, IQR, MAD, and the trimmed mean once the far cards are among those set aside) form one family: they barely notice when the longest stay is rewritten as months. The family built from distances (mean, SD, skewness, kurtosis) moves with it, the mean and SD without limit. Neither family is right in general: the mean is the one that adds up to bed-days, and the median is the one that tells a patient where the middle is. Even the mean, times the number of patients to come, gives only the bed-days to expect, not the bed-days they will use. Their cards are not yet written, and a bed plan set exactly on the mean is **overrun** (they use more bed-days than planned) about half the time. The top of the mean's **95% interval**, its plausible range given which patients happened to be in the pile, makes room for this pile's mean being off, but not for the next patients being different people. A **1-in-20 plan** makes room for both, and is set to be overrun only 1 time in 20.

> 📈 *Mean stay exceeded the median in all 5 departments by {to(E[*

<sub>P2 · decide · `02_statistical_foundations/01_descriptive/01_central_tendency_dispersion_shape.ipynb`</sub>

### Hypothesis Testing — Parametric, Non-Parametric & Exact

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Same protocol, same true cut ({TRUE_CUT:.2f} days): p < 0.05 in {E2.iloc[0, 0]:.3f} of {T:,} trials at 10 per arm, {E2.iloc[-1, 0]:.3f} at 300*

<sub>P3 · explain · `02_statistical_foundations/02_inferential/01_hypothesis_testing_parametric_non_parametric_exact.ipynb`</sub>

### Discrete & Continuous Distributions

A **probability distribution** is a forecast written as a shape: for every possible count or length of stay, the share of days or patients expected to land there. Think of the nurse in charge at the start of a shift. Nobody can tell them how many patients the emergency department will send up, but they know the usual pattern (most days a handful, now and then a crush, rarely none) and staff to it. A distribution is that pattern written down, so that a computer can say how often a crush will come.

Two of the shapes here forecast counts. The **Poisson** forecasts a count of arrivals, such as admissions in a day, that come at a steady average **rate** and are **independent**: one patient coming makes another neither more nor less likely. It needs only that average, the **mean**. Its tell-tale is that, over many days, the **variance** (the average squared distance of each day's count from the mean: a measure of spread) equals the mean. The **Binomial** forecasts how many of a fixed number of patients have an event when each has the same chance, independently of the rest, such as deaths among the next 50 admissions. When the chance is small the two give almost the same answers, so the simpler Poisson can stand in for the Binomial; when it is not small, they part. Both take their rate or chance as steady: if it shifts from day to day, or from one group of patients to the next, real counts spread wider than the shape forecasts.

The other five forecast stays. A stay need not be a whole number of days, so each of these shapes is a smooth curve. Under the **exponential**, the chance of going home is the same every day; under the **gamma** and the **Weibull**, it can rise or fall the longer a patient stays. Under the **Normal**, stays follow a bell curve: most near the middle, fewer and fewer further out, alike on both sides. Under the **log-normal**, they follow a bell curve only when marked on a **log scale**, a ruler on which every doubling is one equal step, so 2, 4, 8 and 16 days sit evenly apart. Read in ordinary days, most of those stays bunch together, with a long tail of very long ones.

Each shape has one or two settings to adjust, its **parameters**; the Poisson's is its rate. To fit a shape, **maximum likelihood** picks the settings under which the records we have were most likely. Those settings earn the shape a score, its **log-likelihood**: each record is marked, on a log scale, by how high a chance the shape gave it, and the marks are added up. Higher is better. The same marks averaged over days or patients the fit never saw are its **log score**.

To choose between shapes, **AIC** (Akaike's information criterion) and **BIC** (the Bayesian information criterion) each take minus twice the log-likelihood, so that lower is better, and add a charge for every parameter. The charge makes each parameter earn its place: giving a shape one more lets it bend closer to the records in hand, even when it forecasts new patients no better. AIC's charge is set so that the total roughly estimates how well a shape will forecast patients it has not seen; BIC's charge grows with the number of patients. Neither says whether any shape is right; each only ranks the shapes tried.

> 📈 *(central figure)*

<sub>P4 · predict · `02_statistical_foundations/03_distributions/01_discrete_continuous_distributions.ipynb`</sub>

### CLT Intuition & Implications

Ask one patient in the trial how many days passed before their event and the answer could be 22 or 365: single patients' values are lopsided, come in only two values (event or not), or pile up at the end of follow-up. Now take the average of 30 patients, write it down, and repeat with another 30, many times over. Inside each average the big and small values partly cancel, so the averages crowd around the true average in the shape of a bell, the *Normal curve*, whatever shape single patients have. That is the *central limit theorem* (CLT). How widely those averages spread is the *standard error*: the spread of single patients divided by the square root of how many were averaged, so four times the patients halve it. A trial's *95% interval* is its average plus or minus about two standard errors, and it is only as good as the bell shape it assumes and the standard error it estimates. An outcome with only a few possible values, such as an event that most patients never have, needs many more patients before the bell arrives than a smooth score does: its averages can only move in steps, and the rarer the event, the bigger each step compared with their spread. Two conditions must hold. Patients must not lean on each other: patients at one hospital site who share that site's ways count for less than their number. And no value may be so extreme that it swamps all the rest: for the *Cauchy curve*, rare values are so huge that the average of ten thousand values is as unsettled as a single one.

> 📈 *Single patients sat {K1.KS.min():.3f} to {K1.KS.max():.3f} from the Normal curve (KS); averages of 30 sat {K30.KS.min():.3f} to {K30.KS.max():.3f}, *

<sub>P3 · explain · `02_statistical_foundations/04_clt/01_clt_intuition_implications.ipynb`</sub>

### Measuring Relationships

Two measurements on the same patients are *correlated* when patients high on one tend to be high on the other. Picture each patient as a dot on a chart, one measurement across and the other up, and draw a cross through the average of each. A dot in the top-right or bottom-left box votes for "rising together"; a dot in the other two boxes votes against; each vote counts more the further the dot sits from the cross. The *Pearson correlation*, *r*, is that tally scaled to run from −1 to +1: +1 when every dot lies on a rising straight line, 0 when the votes cancel, −1 on a falling line. The *Spearman correlation*, *ρ* (rho), first replaces each value by its place in the queue (lowest 1, next 2, and so on) and then votes the same way, so any pattern that always rises, straight or curved, scores +1. Both can miss a strong link that falls and then rises, a U shape. Neither says why two measurements move together: one may drive the other, or both may follow a *shared cause*, a third thing that raises both, as a disease can raise two blood tests. *Partial correlation* takes a third measurement out, rather like comparing wards after allowing for their case mix: for each of the two measurements, work out what a straight-line rule based on the third would expect, keep only how far each patient sits above or below that expectation, and correlate those leftovers. It removes only what the third measurement accounts for along a straight line. Taking out a measurement that both of the things being compared push up, a *shared effect*, can make a link appear that is not there. *Simpson's paradox* is a link that runs one way inside every group, say in women and in men separately, and the other way when the groups are pooled; it needs the groups to differ, on average, in both measurements. A correlation from 2,000 patients is an estimate; its *95% interval* is the range of true values those patients fit. The usual formula for it assumes the dots form a bell-shaped (Normal) cloud; when they do not, it can be wrong either way: too narrow, making *r* look surer than it is, as when *r* hangs on a few dots far from the cross, or too wide.

> 📈 *Pearson r was {E1.r.iloc[2]:.3f} for a U-shaped reading fixed by bm_01 (r {E1.iloc[2, 4]:.3f} with its formula) and {E1.r.iloc[3]:.3f} for bm_02, which no formula ties to bm_01; *

<sub>P1 · explain · `02_statistical_foundations/05_correlation/01_measuring_relationships.ipynb`</sub>

### Designing, Running & Interpreting Experiments

An **A/B test** sends half the patients the old reminder and half the redesign, chosen at random (a coin toss for each patient, in effect), so the two groups differ only in the reminder. It then compares their **DNA rates**: the share of each group who did not attend. Even with identical reminders the two rates would differ a little, just as two nurses each seeing patients from one waiting room will not count exactly the same number of no-shows. The **p-value** asks: if the reminders made no difference, how often would luck alone give a gap at least this big? The usual rule acts on the gap when p is under 0.05. That rule promises that a useless redesign is flagged as different, a **false alarm**, in only about one test in twenty. An **A/A test**, with both groups on the old reminder, checks the promise: every gap it flags is a false alarm. **Power** is the other side: the chance the test flags an improvement that is really there. A small improvement in an uncommon event such as a missed appointment needs thousands of patients, so the number is worked out before the test starts. The promise also needs the result read once, on a day fixed in advance. Checking every evening and stopping at the first good-looking result is like re-taking a blood pressure until one reading comes out high and charting only that one: given enough tries, luck obliges. Last, the test treats every appointment it counts as a separate, independent piece of evidence. A patient who misses one appointment is more likely to miss the next, so counting all of a patient's appointments pretends to more evidence than there is.

> 📈 *(central figure)*

<sub>P4 · predict · `02_statistical_foundations/06_ab_testing/01_designing_running_interpreting_experiments.ipynb`</sub>

### Bootstrap, Permutation & Jackknife

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P3 · explain · `02_statistical_foundations/07_resampling/01_bootstrap_permutation_jackknife.ipynb`</sub>

### MLE in Practice

Every estimate in this notebook answers one question: of all the values a quantity could take, which one makes what we actually saw most likely? That value is the **maximum-likelihood estimate** (MLE). A ward sister guessing the usual number of admissions a shift can try a guess, ask "if this were the true rate, how likely would the counts in the book be?", and try another. The **likelihood** is that "how likely" score, and the guess with the highest score wins. Drawn against the guess, the scores make a hill, and the MLE is its top. In practice we add up the logarithms of the chances (a logarithm turns multiplying into adding) instead of multiplying many tiny chances together; that total is the **log-likelihood**, and its top is in the same place.

Sometimes the top has a formula: the best guess of the average number of cases a session is the average seen. Often there is none. A **risk score** turns a patient's reading on a blood marker into a chance of disease, and its two weights (where the risk starts and how fast it rises with the reading) have no formula. Then the computer climbs the hill by **Newton's method**: stand at a guess, feel how steep the ground is and how it bends, and jump to where the top would be if the hill were a perfect dome. A few jumps usually reach the top. Like a patrol feeling for a ridge line in fog, a jump from too far away can overshoot off the map, so where a formula exists it is the check on the climb.

The shape of the top says how sure to be. A sharp peak means only a narrow range of values explains the patients well; a flat one means many do. The width of the dome that fits the peak gives the **standard error** (SE): if the shape assumed is right, how far the estimate would typically move if the study were repeated on the same number of new patients. Two warnings. With few patients the hill may have no top at all: if every patient with the disease reads higher than every patient without it, a steeper score always fits better, and the computer heads for "certain". And the hill belongs to the shape assumed. Fit a bell curve (the **Normal**, or Gaussian, curve) to readings that are lopsided (**skewed**, with a longer tail on one side) and the MLE finds the closest bell curve: it gets the average and the spread right, but not the lopsided tails. More patients make it surer, not righter.

> 📈 *Experiment 2: the fitted risk at bm_01 = 2.0 narrowed from {T2.risk_p05[50]:.4f}–{T2.risk_p95[50]:.4f} at 50 patients to {T2.risk_p05[1000]:.4f}–{T2.risk_p95[1000]:.4f} at 1000; only {T2.finite_fit[10]:.4f} of 10-patient clinics had a finite score*

<sub>P1 · predict · `02_statistical_foundations/08_mle/01_mle_in_practice.ipynb`</sub>

### Two Philosophies, One Trial

A trial gives one number for the drug: the average symptom score of the patients given it minus the average of those not given it. Call it the **effect**; here, below zero means the drug helped. The number wobbles: a different handful of patients would give a different one. The **standard error** (SE) is the size of that wobble, the typical distance between a trial's number and the true effect. It comes from how spread out the patients' scores are, and it shrinks as patients are added. Over many trials the numbers would pile up in a bell-shaped curve around the true effect. There are two ways to turn the number and its wobble into a range.

The **frequentist** way gives a **95% confidence interval**: the number plus or minus a multiple of the SE, about two for a trial of fair size and more for a tiny one. Think of a fisherman casting a net of fixed size: the recipe catches the fish in 95 of every hundred casts. Any one cast either caught it or did not; the 95% belongs to the casting, not to this cast. Its companion, the **p-value**, asks: if the drug did nothing, how often would a trial show a number at least this favourable?

The **Bayesian** way starts before the trial, with a **prior**: a belief about the effect, written as a best guess and how sure it is. A triage nurse's first impression of how ill a patient is works like this, and a set of observations then revises it. The trial's patients revise the prior into a **posterior**, which sits between the prior's guess and the trial's number, nearer whichever is surer. Its **95% credible interval** is the range that holds the effect with a 95% chance, given that prior and these patients, and the posterior gives what a clinician usually wants: the chance that the drug helps. A prior can be counted in patients: a prior as sure as a trial of forty patients outweighs a trial of ten, and is a fifth of the weight of a trial of two hundred. With no prior belief at all (a **flat** prior) the credible interval is the number plus or minus 1.96 SEs, and the chance the drug helps is one minus that p-value worked out from the same bell-shaped curve: the frequentist's numbers, read as a different claim.

Two warnings. A credible interval is only as good as its prior: a confident prior centred in the wrong place carries its error into the answer, most of all in a small trial. And both ranges are about "the" effect, one number assumed for every patient; if the drug helps some patients more than others, neither says how much it helps the patient in front of you.

> 📈 *Experiment 3: same patients, five priors (number = P(drug helps)): the posterior means spread over {SPREAD.iloc[0, 0]:.2f} SD at 10 patients and {SPREAD.iloc[3, 0]:.4f} SD at all 800*

<sub>P3 · explain · `02_statistical_foundations/09_bayes_vs_freq/01_two_philosophies_one_trial.ipynb`</sub>

### Practical vs Statistical Significance

A thermometer that reads to a thousandth of a degree can pick up a rise of a hundredth of a degree that a coarser one would miss. Picking up the rise does not make it matter. A trial is that kind of instrument, and the number of patients is how finely it reads.

A trial compares patients given a drug (the **drug arm**) with patients not given it (the **control arm**). Its **gap** is the control arm's average symptom score minus the drug arm's; lower scores are better, so a gap above zero means the drug helped. Other patients would have given another gap, so the trial also reports a **95% interval**, made by a recipe that catches the true gap in 95 of every 100 trials. The gaps inside it fit the data best, and the fit fades gradually past its ends: a gap just outside fits only slightly worse than one just inside, so the ends are not walls. The **p-value** asks: if the drug did nothing at all, how often would chance alone give a gap at least this far from zero? A small p says the data would be surprising if there were no effect at all; **statistical significance** is the name usually given to a small p, most often one below 0.05. A small p is not the chance that the drug works, and it does not say how big the effect is. Add patients and p keeps shrinking even when the gap stays put, so with enough patients any real gap, however small, earns a tiny p.

**Practical significance** asks whether the gap is big enough to matter, and three measures answer it. **Cohen's d** is the gap divided by the usual spread of scores between patients (the **standard deviation**, SD): at d 0.5 the average patient on the drug sits half a spread better. The **minimal clinically important difference** (MCID) is the smallest gap patients would call worth having, set on the score's own scale before the trial, ideally by asking patients; here it is assumed. The **number needed to treat** (NNT) counts patients rather than averaging them: if 3 of 5 patients on the drug reach a good outcome (here, a score below zero) against 2 of 5 without it, the drug adds one good outcome for every 5 patients treated, so the NNT is 5. Smaller is better.

Two traps follow. If only trials with a small p get published (**publication bias**), the published gaps are the ones that happened to land high, and the small trials that get through overstate the benefit most. And d and NNT belong to the trial as well as the drug: d changes with how varied the patients enrolled were, and the NNT with where the line for a good outcome is drawn.

> 📈 *Experiment 1: a {TS[*

<sub>P3 · explain · `02_statistical_foundations/10_effect_sizes/01_practical_vs_statistical_significance.ipynb`</sub>

## 03 — Data Engineering Essentials

### ETL, Validation & Contracts

Think of the night nurse who builds the morning handover sheet from every monitor's chart. The charts do not agree on how to write things: one model of monitor writes temperature in Fahrenheit, another writes oxygen saturation (**SpO2**, the share of the blood's oxygen carriers that are loaded, normally in the high nineties) as a fraction, so 0.978 means 97.8%. Some readings never reach the sheet, and now and then an oximeter, the clip that reads SpO2, writes 127, a fault code, in place of a reading. The nurse works in three steps, and so does a **pipeline**, the program that does this every day: **extract** (copy every chart's numbers onto one sheet, one row per patient per hour), **transform** (rewrite every number in the ward's units, and where a reading is missing write "as before", the last reading, for up to two hours, no longer), and **load** (file the sheet where the ward reads it). Together these are called **ETL**.

Before filing, the sheet is checked against a **contract**: a written list of what every column must hold. Here it says no patient has two rows for one hour and each reading, when present, lies in a range a living patient can have; SpO2, for instance, can never be above 100%, and here must be at least 50%. A blank is allowed: missing is not wrong. Everything that breaks the contract is written in a **failure log**, and then one of three things happens: nothing (**off**), the reading is crossed out and the rest filed (**quarantine**; a sheet with two rows for one hour, or a column of the wrong kind, missing or not on the list, is refused whole), or the whole day's sheet is refused, even for a single failure (**reject**). The contract can only ask "is this possible?", never "is this the reading the monitor took?": a wrong number inside the range passes.

The sheet is filed by patient and hour. If the same day is filed twice (the computer retried, or the hospital re-sent it), filing must not double it. A step that gives the same result however many times it runs is **idempotent**. Three ways of filing are compared: **append** (add every row, so a second filing doubles the day), **insert** (add only rows for a patient and hour not yet filed, so a correction to a filed row is ignored) and **upsert** (update or insert: a new row replaces the filed row for the same patient and hour). None of them takes a row away. If a patient was first written up under the wrong name, and the corrected sheet leaves that name out, the rows under the wrong name stay filed, even with upsert.

The morning sheet feeds the warning score. Each hour scores points for how far each vital sign is from normal; the hour is **flagged**, an **alert**, at 5 points or more, or when one sign scores 3 (a red flag). The feed carries five of the score's seven items. The pipeline is judged against what the monitors actually **measured**: of the hours the score would flag on the measured readings (**alert hours**), the share it still flags on the delivered sheet is the **sensitivity**; of the hours it would leave quiet (**quiet hours**), the share still quiet is the **specificity**. So missed alerts are counted per 1,000 alert hours and false alerts per 1,000 quiet hours. Most hours are quiet, so the same rate means many more false alerts than missed ones.

> 📈 *Extract alone raised a false alert in {md.false[1]:.0f} of every 1,000 quiet hours; conversion took it to {md.false[2]:.1f}*

<sub>P4 · predict · `03_data_engineering/01_pipelines/01_etl_validation_contracts.ipynb`</sub>

### Feature Engineering — Transforms & Interactions

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Age×severity: the age gap grew {gap.iloc[0]:.2f}→{gap.iloc[4]:.2f} days, its ratio stayed ×{rat.min():.2f}–{rat.max():.2f}; the product helped only in days*

<sub>P2 · decide · `03_data_engineering/02_feature_engineering/01_feature_engineering_transforms_interactions.ipynb`</sub>

### Standardisation, Normalisation & Robust Scaling

Think of a triage nurse matching a new arrival to the earlier patients they most resemble, by adding up how far apart two patients are on each measurement. If age is left as recorded (*raw*) and written in days, a single year's gap counts in the hundreds while a large difference in a blood marker counts as one or two, so the sum is really an age comparison and the marker is never heard. Scaling rewrites every measurement on a shared ruler, the *scaler*, before the adding-up. *Standardisation* gives each value as a number of standard deviations from the average; a standard deviation (SD) is the typical distance of a patient from the average. *Min-max normalisation* gives where the value sits between the lowest and the highest seen, from 0 to 1. *Robust scaling* gives a number of interquartile ranges from the middle patient (the median); the interquartile range (IQR) is the width of the middle half of patients, so a handful of wild values barely stretch it. Each of these rulers has a zero (the average, the lowest value or the median) and a unit. A model that only compares patients with each other, like this nurse, never sees where zero sits, since it drops out of every gap between two patients; it sees the unit. The ruler is set from the *training patients*, those the model learns from, then used unchanged for every new patient. To check a model, some patients are held back from learning and scored as if they were new; here *test patients* means these held-back patients, not people who had a screening test. Setting the ruler from the test patients as well is *leakage*: something of the very patients used for the check seeps into the model, so the check no longer measures how the model does on patients it has never seen, and may look better (or worse) than it should. A model that asks one yes/no question at a time about one measurement ("is this marker above a cut-off?"), such as a random forest, gives the same answers on any of these rulers, rounding aside.

The results are read with a few more words. The *AUC* is the chance that an ill patient scores above a well one (0.5 is a coin toss). *Sensitivity* is the share of ill patients flagged, *specificity* the share of well patients cleared. *Cross-validation* (CV) holds back each fifth of the patients in turn and scores it with a model that learned from the rest. A support vector machine (SVM) lets past patients pull on a new patient's score, nearer ones harder; its dial *γ* sets how fast that pull fades with distance. A *standard error* is the uncertainty of an average.

> 📈 *(central figure)*

<sub>P1 · predict · `03_data_engineering/03_scaling/01_standardisation_normalisation_robust_scaling.ipynb`</sub>

### Encoding Strategies

A model, here a formula that turns a patient's details into a risk of a long stay, can only do arithmetic, but the admission record answers some questions in words: which department, which GP practice, what kind of admission. *Encoding* is the rule a ward clerk would follow to copy each word onto a spreadsheet that only takes numbers, and the rule decides what the model can learn from the word. *One-hot* encoding gives each department its own yes/no column, a row of tick-boxes with at most one ticked; one department, the *reference*, gets no box, so its patients tick none, and every other department is compared with it. *Integer codes* number the departments alphabetically (cardiology 0, general medicine 1, orthopaedics 2, and so on); the numbers suggest an order and spacing that departments do not have. *Frequency* encoding writes down how common the patient's department is among past patients, so two departments of the same size get the same number. *Target* encoding writes down the share of past patients from the same department or practice who stayed long (7 days or more): one column, however many practices there are. A practice with few patients can have its share pulled towards the hospital-wide share, as if a few average patients (*m*) were added to it.

Target encoding has a trap called *leakage*. The *training patients* are those a model learns from; *test patients*, here 20,000 others made up by the same program, are held back and only ever scored, to check the model on patients it has not seen. If a training patient's practice share is worked out from the training patients themselves (*in-sample*), the patient's own stay is part of their own number, like marking an exam with the answers in view: the model looks better on its training patients than it will on new ones. Leaving out only the patient's own stay (*leave-one-out*) removes it from their number, but within a practice the patients who stayed long then get a slightly lower number than those who did not, and a model that can tell the practices apart, or split on very fine differences, can partly read that back. Splitting the training patients into five groups and giving each group shares worked out from the other four (*out-of-fold*) keeps every patient's own stay out of their number. A *linear* model (here logistic regression, which turns the sum into a risk between 0 and 1) multiplies each number by a weight and adds them up, so it reads a code as a straight-line scale. A *tree* model (here boosted trees: many small trees, each correcting the last) asks yes/no questions such as "is the code above this value?", so two questions can pick out one code from the middle of the list.

One-hot has a trap of its own. A linear model learns a separate weight for every yes/no column, so with 5,000 training patients and 400 practices each practice's weight rests on about a dozen people. If most of them happened to stay long, the model takes their luck for a fact about the practice and passes it on to the next patient who comes from there. This is *overfitting*: the model does better on its training patients than it will on new ones. The more patients stand behind each weight, the less luck it holds.

> 📈 *(central figure)*

<sub>P2 · decide · `03_data_engineering/04_encoding/01_encoding_strategies.ipynb`</sub>

### Leakage, Stratification & Temporal Splits

A *model* here is a formula that reads what is known about a patient on the day of admission (age, how ill they are, their other conditions, past admissions) and gives a *risk*: the chance they will be back in hospital within 30 days of going home, *readmitted*. The team refers every patient whose risk is one in five or more. Before trusting it, they check it on patients whose outcome is already known: some past admissions are *held back* (the *test* patients), the model learns from the rest (the *training* patients), and its referrals among the held-back patients are counted. That count is a promise about what will happen on the ward. It works like a mock exam: it predicts the real exam only if its questions are like the real ones and the student cannot see the answers.

A *split* is the rule for choosing who is held back. A *random* split holds back a random fifth of admissions, so one admission of a patient can be held back while their others are in training. A split *by patient* holds back whole patients. A *temporal* split holds back the most recent fifth, so the model is tested on patients who arrived after everyone it learned from, as it will be in use. A *stratified* split holds back the same share of readmitted patients as in all past admissions, so luck cannot leave the test with more or fewer readmissions. *Leakage* is a column that would not be known when the decision is made, such as the *discharge destination* (home, care home, rehabilitation, or the mortuary if the patient died), filled in when the patient leaves. It is the answer sheet stapled to the mock: it flatters the promise and is blank on the day.

Besides referrals per 100 patients, the promise is counted three ways. *Sensitivity*: of the patients who were readmitted, the share referred. *Specificity*: of those who were not, the share not referred. *AUC*: the chance that a readmitted patient was given a higher risk than one who was not; one half is a coin toss, 1 a perfect ranking. Every patient here is made up by a *generator*, a program that draws patients from fixed rules, so each patient's true risk is known.

> 📈 *Destination raised the promised AUC by a mean {dif(*

<sub>P2 · decide · `03_data_engineering/05_splitting/01_leakage_stratification_temporal_splits.ipynb`</sub>

### Resampling & Cost-Sensitive Learning

A sentry who has seen two real attacks in a hundred nights can be right on almost every night by always calling "all clear", and be useless on the two that matter. A triage model, a formula fitted to the records of past casualties, feels the same pull. It gives each casualty a *risk*, its estimate of the chance that they are *T1* (need immediate treatment), and flags them when the risk reaches a *cut-off*. When only about 2 in 100 are T1, a model that hardly ever flags anyone scores well on *accuracy*, the share of its calls that are right. There are four ways to stop that. *Weights*: count each T1 in the records as many casualties, so that the T1 and the rest weigh the same. *Undersampling*: learn from every T1 and an equal number of the others, picked by lottery; the rest are thrown away. *SMOTE*: invent extra T1 casualties, each part of the way between two real T1 casualties who are alike, until the two groups are equal. *The cost rule*: leave the records as they are and move the cut-off instead. If missing a T1 costs as much as ten *over-triaged* casualties (sent to the immediate team when they did not need it), flag anyone whose risk is 1 in 11 or more.

The first three methods teach the model that half of everyone is T1, so its risks come out far too high. Cut at the usual halfway mark of 0.5, such a model flags roughly as if a miss cost as many over-triages as there are other casualties for each T1. Shifting its risks back to the real share of T1 brings them roughly back to chances. Three yardsticks judge any rule. *Sensitivity* is the share of T1 casualties flagged. *Specificity* is the share of the others not flagged. *Cost* is ten for every missed T1 plus one for every over-triage, counted per 1,000 casualties. Two summaries slide the cut-off through every value. *ROC-AUC* is the chance that a T1 casualty gets a higher risk than one who is not T1: 0.5 is a coin toss and 1 is perfect. *PR-AUC* averages *precision*, the share of the flagged who really are T1, as the cut-off comes down. A model with no skill scores the T1 share itself on PR-AUC, not 0.5.

> 📈 *(central figure)*

<sub>P5 · decide · `03_data_engineering/06_imbalance/01_resampling_cost_sensitive_learning.ipynb`</sub>

### Systematic Exploration

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `03_data_engineering/07_eda/01_systematic_exploration.ipynb`</sub>

## 04 — Regression

### Simple Linear Regression — OLS & Diagnostics

The *severity score* runs from 1 (mildest) to 10 (sickest) and is given on admission. Picture every past patient as a dot on a chart: across, their severity; up, how many days they stayed, their *length of stay*. *Least squares* lays a straight ruler through the dots, tilting and lifting it until the *misses* (each dot's distance above or below the ruler, called *residuals*) are as small as they can be overall; each miss is squared first, so a miss twice as big counts four times as much. The ruler's tilt, the *slope*, is how many days it rises per severity point. Read at a new patient's severity, the ruler gives a best guess of their stay.

Around the ruler the method draws two corridors. The *confidence interval* is narrow: where the average stay of all patients with that severity probably lies, if those averages do follow a straight line. The *prediction interval* is wide: where one new patient's stay will probably fall. At 95% it is meant to hold 95 of every 100 new patients, with 2.5 running past its top and 2.5 ending below its bottom (an *early end*). Those counts assume the misses are shaped like a symmetric bell; when they are not, the counts can be off, and fitting more patients does not mend them. A ward that books each bed up to the top pays two ways: an *overrun*, when a stay runs past the top and the bed is still full after its booking ends, and *booked-empty days*, from the day a shorter stay ends to the top, when the bed is held but empty. A higher top means fewer overruns and more booked-empty days.

The straight-line method makes this corridor almost the same width at every severity, as if a mild patient's stay were as hard to guess as a severe one's. It widens a little with distance from the patients' average severity, but only for doubt about where the ruler lies, and that doubt shrinks as more patients are added. If the misses *fan out*, small for mild patients and large for severe ones, the corridor is too wide at the mild end and too narrow at the severe end.

A *log scale* measures stays in "times as long" rather than "days longer": 2 to 4 days is the same step as 10 to 20 days, both a doubling. If stays grow with severity by a share rather than by a fixed number of days, and patients miss the ruler by the same shares at every severity, the misses measured this way no longer fan out, and the corridor, turned back into days, fans out as the stays do.

One patient can tip the ruler, like a child on a seesaw whose pivot is the patients' average severity. *Leverage* measures that patient's lever: it grows with the distance between their severity and the pivot, on either side, and shrinks as more patients are added. A patient at the pivot can lift or lower the ruler but not tilt it; a big miss there still widens the corridor for everyone. *Cook's distance* measures how far the whole ruler moves if that one patient is left out; it grows with both the lever and the miss.

> 📈 *Overruns per 100 across the six severity bands: straight line {M1.loc[*

<sub>P2 · decide · `04_regression/01_simple_linear/01_simple_linear_regression_ols_diagnostics.ipynb`</sub>

### Multiple Linear Regression & Multicollinearity

A patient's *length of stay* (days from admission to discharge) depends on many things at once: their age, how sick they are on arrival (the *severity score*), how many other long-term conditions they have, whether they came in as an emergency. Here stays are measured on a *log scale* (the *log stay*), where equal steps mean "times as long" rather than "days longer". *Multiple linear regression* writes the log stay as a starting value plus one weight for each feature, all fitted together so that the misses between predicted and actual log stays, each squared and then added over every patient, are as small as possible. Each weight, a *coefficient*, answers one question: between two patients who match on every other feature in the model and differ by one unit on this one, how different are their log stays? To read it as a multiplier on the stay itself, undo the log by taking the exponential of the coefficient: a coefficient of zero gives ×1, no difference; a positive one, a longer stay; a negative one, a shorter stay.

How can the method pull features apart when every patient differs on all of them at once? For severity, it first predicts each patient's severity from their other features and keeps what is *left over*: the part of their severity the other features could not predict. Severity's coefficient is the *slope* of the log stay against that leftover (how much the log stay rises per point of leftover), and nothing else.

*Multicollinearity* is when that leftover is tiny, because a feature can be predicted almost exactly from the others. Picture two nurses who always work the same shifts: if the ward runs better on their shifts, the rota cannot tell you which nurse to thank; it can only credit the pair. Here the pair is severity and an *acuity score* the ward adds up from severity, rounded to the nearest whole point, and the number of conditions. With the score in the model, severity's leftover is made only of the fractions of a point the rounding threw away. The *variance inflation factor* (VIF) is a feature's full spread divided by its leftover spread: one when the other features predict none of it, large when only a sliver is left to learn from.

A coefficient learned from a sliver is unsteady. Its *standard error*, the typical distance between the coefficient from one set of records and its average over many sets, grows by the square root of the VIF, other things equal, and so does its *confidence interval*, a range built so that, when the model's assumptions hold, 95 in 100 such ranges over many sets of records would hold the true value. The *bootstrap* shows the unsteadiness directly: make a new set of records of the same size by picking patients at random from the ones you have, putting each back after picking, so some appear twice and some not at all; fit again (a *refit*); repeat a thousand times. When severity and the score trade weight from refit to refit while their sum holds still, the records know how much the pair goes with the stay, not how to split it between them.

> 📈 *Severity: SD {w0[*

<sub>P2 · explain · `04_regression/02_multiple_linear/01_multiple_linear_regression_multicollinearity.ipynb`</sub>

### Ridge, Lasso & Elastic Net

A *biomarker* is one blood-test result. The clinic wants one number per patient, a *score*, that is higher the more likely the patient is to have the disease. The score adds up the tests, each multiplied by a *weight*. The weights are learned from past patients whose diagnosis is known. *Least squares* picks the weights that make the gaps between each past patient's score and their diagnosis (1 for the disease, 0 for none) as small as possible, with each gap squared and the squares added. Each test is first measured in *SDs* (standard deviations: the typical distance of a result from the test's average), so every weight is per SD and the charge described below falls on every test alike.

Picture the 50 tests as 50 sentries reporting on one stretch of ground, most of whom cannot see it. Least squares listens to every sentry. So it also picks up the chance mutterings of the blind ones about these particular patients, and those mutterings mislead it about the next patients. A *penalty* charges for every weight: a sentry is heard only if what they add pays the charge. *Ridge* charges by the square of each weight; it turns every sentry down, but none to silence. The *lasso* charges by each weight's size. Any sentry whose contribution does not cover the charge is silenced: their weight is exactly zero. Two sentries standing side by side report the same thing; call them *near-twins*. Ridge splits the credit between them. The lasso tends to keep one, and which one can turn on a chance difference in a few patients. The *elastic net* charges a blend of the two, so it can silence sentries yet keep twins together. How hard to charge, the *penalty strength*, is chosen by *cross-validation*. Hide a fifth of the past patients, fit at each strength on the rest, and score the hidden fifth. Repeat until every patient has been hidden once, and keep the strength that scored best.

To judge a score we use new patients. The program that made up every patient, the *generator*, also fixes the *true score*: the best any weighted sum of these tests can do. An input whose true weight is 0 is a *null*. *Relative risk* is the yardstick of the study this notebook follows; it is not the risk ratio of epidemiology. It is how far a fitted score sits from the true score over new patients, on a scale where 0 is the true score and 1 is giving everyone the same average score. The *AUC* is the chance that a randomly chosen patient with the disease scores above a randomly chosen patient without it. A cut-off on the score flags patients. *Sensitivity* is the share of patients with the disease whom it flags; *specificity* is the share of patients without it whom it leaves unflagged. Here the cut-off keeps specificity at 0.90: one healthy patient in ten is flagged. The *signal-to-noise ratio* (SNR) compares how much the true score varies between patients with how much the diagnoses scatter around it. This generator fixes it, so the number of past patients is varied instead, as a rough stand-in.

> 📈 *(central figure)*

<sub>P1 · predict · `04_regression/04_regularised/01_ridge_lasso_elastic_net.ipynb`</sub>

### Uncertainty Quantification

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Experiment 2: the band was narrowest near the pilot\*

<sub>P3 · explain · `04_regression/05_bayesian_linear/01_uncertainty_quantification.ipynb`</sub>

### Conditional Quantiles

Think of booking a bed for a new admission. Every day the patient stays past the booking costs 0.9 of a point, because the next patient waits for the bed; every booked day the bed stands empty because the patient left early costs 0.1. If one booking had to serve a hundred similar patients, the cheapest is the stay that about 9 in 10 of them are discharged within and 1 in 10 outstay: the *90th centile* of their stays. A *centile* is the stay that a given share of patients are discharged within; the *median* is the 50th centile, the stay half the patients outstay. The *mean* is the average: all the stays added up and divided by the number of patients.

*Quantile regression* finds that booking for every kind of patient at once. A *regression line* turns what is known at admission (age, severity score, long-term conditions, how the patient was admitted, which department) into a predicted stay. The usual line, *least squares*, is chosen to make the squared gaps between predicted and actual stays small, and so it predicts the mean stay. Quantile regression is chosen to make the booking cost above, called the *pinball loss*, small, and so it predicts each patient's 90th centile, as far as a straight line can follow it; with equal prices for the two kinds of day it predicts the median. Stays are lopsided: most last about a week and a few run to many weeks. So the line is fitted to the *logarithm* of the stay, a scale on which doubling a stay always adds the same step, and each prediction is turned back into days; a centile survives that round trip exactly, a mean does not. A booking *overruns* when the patient is still in hospital on the planned day.

> 📈 *40 other wards\*

<sub>P4 · predict · `04_regression/06_quantile/01_conditional_quantiles.ipynb`</sub>

### RANSAC & Huber

A *regression line* turns what is known at admission (age, severity score, long-term conditions, whether the admission was an emergency, whether the patient is orthopaedic) into a predicted stay. It is fitted to the ward's *extract*, its 5,000 past admission records. Every line here is drawn on the *log* of the stay, a scale on which multiplying a stay by 3 always adds the same step, wherever the stay starts. The usual line, *least squares*, makes the squared gaps between each recorded stay and the line, added over every patient, as small as possible. Squaring makes a big gap count hugely. In the ten records worked by hand below, one 9.2-day stay typed in hours, so that it reads 220.8 days, changed the line's *slope*, the rise in predicted log stay per severity point, from 0.0409 to 0.1783. *Robust regression* draws the line so that a few wrong stays cannot drag it far. This notebook teaches two ways. Neither guards against a wrong admission detail: a record whose severity score was mistyped can still swing the line (Where it breaks).

*Huber regression* caps the pull of a stay that sits far from the line. Picture every record tied to the line by a rope. Under least squares a rope pulls harder the farther its record's stay sits above or below the line. Huber's ropes pull as least squares does up to a length of ε (epsilon) *typical gaps*, and then no harder, however long the gap. The cap is on the gap, not on how unusual a record's admission details are. The typical gap, the *scale*, is set from the middle-sized gap, so a few wild records barely move it. A far record stays in the fit but counts for less: its *weight*, how much it counts against an ordinary record, falls below 1. A large ε gives back least squares; a very small ε gives the *median line*, with about as many records above it as below.

*RANSAC* (random sample consensus) holds a vote instead. It picks a handful of records at random (6 here, the fewest that fix the line), draws the line through them, and counts the records within an agreed distance of it, the *threshold*: here, a recorded stay no more than 3 times the line's and no less than a third of it. It repeats this 2,000 times, keeps the line most records agree with, and redraws it by least squares from those records alone, the *inliers*. The rest, the *outliers*, are set aside entirely. The list of which records were kept is the *inlier mask*. Because the picks are random, the answer can change with the *seed*, the number that starts the random draws.

The ward refers a patient when the line's *median stay* for them is over 10 days. A *missed referral* is a patient whose true median stay is over 10 days who is not referred; a *needless referral* is a patient referred whose true median is 10 days or less. *Sensitivity* is the share of patients needing referral who are referred; *specificity* is the share of those not needing it who are not.

> 📈 *(central figure)*

<sub>P2 · decide · `04_regression/07_robust/01_ransac_huber.ipynb`</sub>

### Monotonic Constraints & Calibration

A *risk model* turns a patient's blood markers into a *score*, and the score into a *risk*: the chance that this patient has the disease. A risk is *calibrated* when it can be taken at its word: of 100 patients told 0.20, about 20 have the disease. A model can put patients in the right order and still give the wrong risks. This one was built where half the patients had the disease, so it starts every patient at about even odds; in this clinic 15 in 100 have it. It also counts one marker twice.

*Isotonic regression* ("isotonic": only ever going up) redraws the link from score to risk using the clinic's own patients whose diagnosis was confirmed, under one rule: a higher score may never mean a lower risk. Picture those patients standing in a line from lowest score to highest, each holding a card: 1 if they had the disease, 0 if not. Walk along the line. Wherever a group holds a bigger share of 1s than the group just after it, the rule is broken: the two groups merge and share their combined rate. Keep merging until the shares only rise. This is *pooling adjacent violators*. What is left is a *staircase*: each step is a run of neighbouring scores, and its height is the share of its patients who had the disease. A later patient gets the height of the step their score lands on, or a value on the short ramp between two steps.

The staircase assumes no shape. The price is that each height is a share counted from a limited number of patients, and the step at either end of the line can be exactly 0 or exactly 1. *Platt scaling* is the usual alternative: a smooth S-shaped curve set by two numbers. It cannot bend any other way, but when that shape is right it needs fewer patients.

The measures used below. *Calibration error* (ECE): sort later patients by the risk they were given, cut them into ten equal groups, and average the gap between each group's average risk and the share of it with the disease. *AUC*: the chance that a patient with the disease scores above one without it; 0.5 is guessing, 1 is perfect order. The clinic sends a patient for the confirmatory test when the risk is 0.20 or more (an assumption). *Sensitivity* is the share of patients with the disease who are sent; *specificity*, the share without it who are not. The *generator* is the program that made these patients; it knows each one's true risk.

> 📈 *On 200,000 later patients the staircase cut the calibration error\nfrom {T2.loc[*

<sub>P1 · predict · `04_regression/08_isotonic/01_monotonic_constraints_calibration.ipynb`</sub>

### Gaussian Process Regression — Kernels & Posterior

A *Gaussian process* (GP) draws a curve through noisy readings and says, hour by hour, how sure it is. Picture a nurse who has watched a patient for two days and is asked to sketch tomorrow's heart rate. Before looking at the chart she already believes two things: the rate drifts smoothly (this hour is like the last one), and it follows the day (three in the morning is like three in the morning yesterday). A GP writes such beliefs down as a *kernel*, a rule for how alike two hours should be. The *smooth* kernel says hours close together are alike, and the likeness fades over a span called the *lengthscale*. The *daily* kernel says hours one whole cycle apart are alike, however far apart they are. *Kernel arithmetic* combines beliefs: adding two kernels says "a smooth drift plus a daily cycle"; multiplying them says "a daily cycle whose shape slowly changes".

Each reading then pulls the curve towards itself, harder the closer it is and the less the monitor scatters (the *noise*: how far a reading lands from the true rate by chance). What is left is the *posterior*: a best guess (the *mean*) and a *band*, the mean plus or minus two *standard deviations* (a standard deviation is a typical distance from the mean). If the kernel and its settings are right, the true rate sits inside the band about nineteen times in twenty. There are two bands: a narrow one for the true heart rate (sd_f) and a wider one for the next reading, which adds the monitor's scatter (sd_y). Near readings the band is narrow; far from them it widens back to what the kernel alone believes, except that a daily cycle carries the pattern forward.

The kernel's settings (how far the curve wanders, its lengthscale, the cycle's length, the scatter) are chosen by the *evidence*: how probable the readings are under those settings. It rewards fitting the readings and penalises settings so loose they could fit anything.

A GP compares every reading with every other, so its work grows with the cube of the number of readings: ten times the readings, a thousand times the work. A *sparse* GP lets the readings speak only through a few anchor hours (*inducing hours*); its work grows with the readings times the square of the anchors. With the number of anchors fixed, the work grows only in step with the readings, but the answer stays close to the exact GP's only while the anchors sit close enough together to follow the exact GP's curve, and that curve may itself be following the monitor's scatter. If a longer record needs more anchors at the same spacing, the work grows with the cube of its length again, only a roughly fixed number of times smaller. *Evidence lost* measures how far the shortcut has moved from the exact answer, not from the true heart rate, in units called *nats*: each nat lost means the shortcut puts the chance of these readings about e times (a little under three times) lower than the exact GP does. So a few hundredths of a nat is a few per cent, ten nats is a factor of over twenty thousand, and zero means nothing was lost. The *generator* is the program that made these patients; it knows every hour's true heart rate.

> 📈 *(central figure)*

<sub>P4 · predict · `04_regression/09_gaussian_process/01_gaussian_process_regression_kernels_posterior.ipynb`</sub>

## 05 — Classification

### Logistic Regression — Sigmoid, Boundary & Regularisation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `05_classification/01_logistic/01_logistic_regression_sigmoid_boundary_regularisation.ipynb`</sub>

### k-Nearest Neighbours — Distance, k & Scale

A new patient arrives. You pull the files of the k past patients whose blood results are most like theirs and count how many had the disease: 3 files of 10 gives a *share* of 3/10, kNN's risk (its estimate of the chance of disease) for this patient. k is how many files you pull. Pull one and you copy whatever happened to that one person. Pull a hundred and the count steadies, but the hundred reach further from the new patient; for unusual results they reach into patients less like them. Nothing is learned in advance: the past patients are the model. To choose k, treat each past patient in turn as new, score them from the others, and keep the k whose shares came closest to what actually happened.

"Most like" is measured as a *distance*, as on a map: take the gap on each measurement, square it, add the squares and take the square root. So units matter. Put age in years beside markers that vary by about one unit, and a five-year age gap counts as much as a five-unit marker gap: the nearest files become "same age", not "same blood". *Standardising* fixes the units: each measurement is re-expressed as how many *standard deviations* (SDs, its typical spread around the average) it sits from the past patients' average, so each has a spread of one. It does not fix relevance: every measurement you add counts as much as the others, useful or not.

> 📈 *k = 1 copies one past patient (gap {G[0]:.4f}); k = {K1} tracks the generator (gap {G[K1 - 1]:.4f}) but gives its above-0.95 patients {CAL.iloc[-1, 4]:.3f}*

<sub>P1 · predict · `05_classification/02_knn/01_k_nearest_neighbours_distance_k_scale.ipynb`</sub>

### Naive Bayes — Gaussian, Multinomial, Bernoulli & Complement

Picture each word of a triage note as a witness. Naive Bayes asks every witness the same question: in past notes, how often did you turn up when the patient was urgent, and how often when the patient was routine? A word that turned up mostly in urgent notes points to urgent; one that turned up mostly in routine notes points the other way. The method starts from how common urgent patients are before any note is read (the *prior*: about 44 in 100 here), multiplies in every witness's answer, and ends with a *probability*: a chance between 0 and 1 that this patient is urgent.

*Naive* names the shortcut: every witness is treated as if they had never spoken to the others. Notes like these break that. Symptoms come in packs (a stroke story brings "slurred speech", "confusion" and "weakness one side" together), and one symptom can be several words ("shortness of breath" is three). Each is counted as fresh evidence, so the more of a pack the nurse writes, the surer naive Bayes becomes, although the patient's real chance has not changed. It can still put patients in the right order while the chances it states sit too close to 0 or 1.

The four variants differ in what counts as a witness and how it is heard. *Gaussian*: a measurement on a scale, such as age, summed up by its average and spread among urgent and among routine patients. *Multinomial*: a word tally, how many times each word appears. *Bernoulli*: a tick-box checklist of symptoms, where an empty box is evidence too. *Complement*: judges "urgent" by how badly the note fits the routine notes, and makes no allowance for how common each group is.

> 📈 *AUC {TAB.AUC.iloc[1]:.4f} from words, {TAB.AUC.iloc[0]:.4f} from age; generator {TAB.AUC.iloc[-1]:.4f}*

<sub>P1 · predict · `05_classification/03_naive_bayes/01_naive_bayes_gaussian_multinomial_bernoulli_complement.ipynb`</sub>

### Decision Trees — Splitting, Pruning & Gain Ratio

A decision tree is a flowchart of yes/no questions, each about one measurement, as in the Ottawa ankle rule: "Is bm_12 above 1.88?" A patient answers, goes left or right, answers the next question, and ends in a final group, a *leaf*. The tree's *risk* for that patient is the share of past patients in the same leaf who had the disease: 17 of 17 gives 1.00.

The tree is grown one question at a time, each time picking the question that best separates patients with the disease from those without. That needs a measure of how mixed a group is. *Gini impurity* is the chance that two patients picked at random from the group differ in diagnosis: 0 when everyone shares one. *Entropy* measures the same mix in *bits*, the number of yes/no answers needed on average to learn a patient's diagnosis: 1 bit for a half-and-half group. A question's *gain* is how much it lowers the mix. Gain has a blind spot: a question with many answers, such as "what is your exact age?", puts each patient in a group of one, and a group of one is never mixed, so the question scores top while saying nothing about the next patient. *Gain ratio* divides the gain by how finely the question chops the group, so chopping alone scores little.

Keep asking and every leaf ends up pure. The tree has then learned its past patients by heart, flukes included, like a trainee who memorises every past case and still misjudges the next one. This notebook tests two ways to stop that. A *depth limit* caps how many questions are asked. *Pruning* grows the full tree, then charges a fee, α (alpha), for every leaf, and cuts back each branch whose extra purity is not worth its fees; the higher the fee, the shorter the rule. *Cross-validation* (CV) chooses the depth or the fee from past patients only: split them into ten parts, build on nine, score the tenth, and rotate. The score is the *Brier score*, the average squared gap between the risk given and what happened (1 for disease, 0 for none): lower is better.

> 📈 *Grown to purity: Brier {E1.past[DF]:.4f} on its own past patients, {E1.later[DF]:.4f} on later ones, {*

<sub>P1 · predict · `05_classification/04_decision_trees/01_decision_trees_splitting_pruning_gain_ratio.ipynb`</sub>

### Support Vector Machines — Margin, Dual & Kernels

Plot each patient as a dot by their two marker values, one colour per diagnosis, and imagine laying a road between the two groups. A *support vector machine* (SVM) lays the widest road it can. The road's centre line is the *boundary*: a patient on one side is called diagnosis 1, on the other diagnosis 0. The road itself, kerb to kerb, is the *margin*, called the corridor here. Only the patients standing on a kerb, on the road or across the centre line set the road's direction; they are the *support vectors*. Take away any other patient and the road keeps its direction, and its place too, unless no patient stands exactly on a kerb: then the road's place is a midpoint between limits that other patients help set, and it can shift.

Real groups overlap, so a road with no one on it may not exist. The *soft margin* lets patients onto the road at a price, *C*: a fine for every step a patient stands short of their own kerb. Raising C never widens the road and never adds to the patients' total shortfall; lowering C does the reverse, and usually lets more patients on. Each support vector's say in where the road goes is a weight, *α* (alpha), which can never exceed C. Finding these weights, rather than the road itself, is called solving the *dual*.

A straight road cannot separate a ring of patients from the patients round it. A *kernel* is the rule the SVM uses to say how alike two patients are. The *linear* kernel keeps the road straight. The *polynomial* kernel of degree 2 judges likeness as if each patient also had made-up measurements (each marker squared, and the two multiplied), so the road can bend into circles, ellipses and crossing curves. The *RBF* (radial basis function) kernel judges likeness by distance alone, 1 for identical patients and falling towards 0 as they move apart, so the road can bend round clusters of almost any shape; *gamma* sets how fast that likeness falls.

An SVM's *score* for a patient says which side of the road they are on and how far, with the kerbs at −1 and +1. It is not a probability, and the same score can mean very different chances. *Accuracy* is the share of later patients put on the right side. *Sensitivity* is the share with the condition who are flagged; *specificity*, the share without it who are cleared. *AUC* is the chance that a patient with the condition scores higher than one without (0.5 is a coin toss). *Cross-validation* (CV) picks C from past patients alone: fit on four fifths, score the fifth, rotate.

> 📈 *{sh}, {k}: later accuracy {acc:.3f} (generator {best:.3f});\n{len(m[*

<sub>P1 · predict · `05_classification/05_svm/01_support_vector_machines_margin_dual_kernels.ipynb`</sub>

### LDA & QDA

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `05_classification/06_discriminant/01_lda_qda.ipynb`</sub>

### Online Linear Classifiers — Perceptron, SGD & Passive-Aggressive

Picture a nurse learning to read a chart of two blood tests. She draws a straight line across it: patients on one side she calls likely to have the condition, those on the other side unlikely. The rule's *score* for a patient is a number that is 0 on the line and grows the further the patient sits from it, positive on the "likely" side and negative on the other. A patient far from the line gets a confident answer; one close to it gets a hesitant one. Each time a confirmed diagnosis comes back, she checks it against her line and nudges the line. That is an *online* classifier: it learns from patients one at a time, in the order they arrive, and never goes back over old ones. Before it learns from a patient it must give that patient an answer, so every answer is an honest test on someone it has not yet learned from.

The three rules differ only in how they nudge.

- The *perceptron* moves the line only when it got the patient wrong, always with the same step size, however wrong it was.
- *Passive-aggressive* (PA) moves the line whenever the patient was wrong or only just right (on the correct side but with a small score), and moves it exactly far enough that this patient would now be clearly right (a set score onto the correct side), however many patients came before. A cap, called C, limits the largest move.
- *Stochastic gradient descent* (SGD) moves the line after every patient, by a small step: more after a confident wrong answer (a large score on the wrong side), less after a hesitant right one (a score near 0 on the correct side). The step size, written η (eta), sets how far. SGD also turns its score into a *risk*, a chance between 0 and 1.

The size of the nudge is the key choice. A big nudge follows a real change quickly, for example when a new analyser starts reading a marker higher (a *drift*: the link between markers and diagnosis shifting over time). But a big nudge also follows a single wrongly recorded diagnosis, and some of the next patients then get the wrong answer. A small nudge shrugs off one wrong record but needs many patients to catch up with a real change.

*Accuracy* is the share of patients the rule gets right. *Sensitivity* is the share of patients with the condition that it catches; *specificity* is the share without the condition that it clears. A *snapshot* is the line as it stands after a given patient. None of the three rules can bend its line, so, given only the two markers, a condition that shows when exactly one of them is high (an either-or pattern, called *XOR*) defeats all three.

> 📈 *Patient {t:,}*

<sub>P1 · predict · `05_classification/07_online/01_online_linear_classifiers_perceptron_sgd_passive_aggressive.ipynb`</sub>

### Centroid Classification

Picture a ward sister who keeps two "typical patients" in her head: the average blood results of every past patient who turned out to have the disease, and the average of every past patient who did not. Each average is a *centroid*, the centre of its group. When a new patient's results arrive she asks, marker by marker, how far they sit from each typical patient. Markers are measured on different scales, so each gap is counted in units of that marker's usual spread within a group (its *standard deviation*, SD: roughly how far a patient sits from their own group's average). The gaps are squared and added into one *distance*, and the nearer typical patient wins. That is the whole rule.

Two additions. The disease is uncommon, so she can also count how common it is (its *prevalence*): a patient must then sit clearly nearer the disease centroid before she calls it, and the distances turn into a *risk*, a chance between 0 and 1. And *shrinkage*: by chance a marker's two averages differ a little even when it carries no signal, so every marker's gap is pulled towards zero by a fixed amount, the threshold. A gap smaller than the threshold vanishes, and that marker stops counting.

How well the rule can do is set by *overlap*: how far apart the two centroids sit compared with the spread of patients around them. Far apart, few patients sit in between; close together, many do, and no rule calls all of them right. The rule's blind spot: it adds markers up as if each brought separate news, so a marker that repeats another is counted twice.

> 📈 *Counting prevalence:\nsensitivity {Q_.sens.iloc[0]:.2f} up to separation {Q_.sep[Q_.sens == 0].max():.2f}, {Q_.sens.iloc[-1]:.2f} at {Q_.sep.iloc[-1]:.2f}*

<sub>P1 · predict · `05_classification/08_nearest_centroid/01_centroid_classification.ipynb`</sub>

### Probabilistic Classification

Picture a map with one marker across and the other up, and a pin for every past patient, coloured by the recorded diagnosis. The method shades each point of the map with a *chance* of diagnosis 1: a number from 0 (surely not) to 1 (surely). Under the shade sits a *score*, the log-odds: 0 means even chances, and each step up multiplies the odds of diagnosis 1 by the same factor. Before any pin goes in, the score is 0 everywhere, give or take a spread called *sd*. Each pin pulls the score near it towards its own diagnosis, and the pull fades over a distance called *ell*, so patients with similar markers get similar scores. Far from every pin the pull has faded, and the map returns to even chances with the full spread: the map's way of saying "no past patient here". The pins never pin the score down exactly, so the method keeps a range of plausible scores at each point, and from them a *range* for the chance. Working that out exactly is slow, so the usual shortcut, the *Laplace approximation*, pretends the plausible scores form a symmetric bell around the single most likely score (the *best guess*). The chance it reports is the chance averaged over that bell, and averaging pulls it towards one half wherever the bell is wide. The sd and ell themselves are chosen as the pair under which the past patients' recorded diagnoses were most probable (the *evidence*). A slower route, *sampling*, draws thousands of plausible score maps with no bell assumed. A chance can be taken at its word (it is *calibrated*) if, of the patients given about 0.8, about eight in ten have the diagnosis; a 90% range is honest if it holds the true chance for about nine patients in ten.

> 📈 *Laplace averaged, top tenth: given {b[*

<sub>P1 · predict · `05_classification/09_gp_classification/01_probabilistic_classification.ipynb`</sub>

## 06 — Ensemble Methods

### Bootstrap Aggregating

A ward wants to know, on the day a patient arrives, whether they will probably stay a week or more, so that discharge planning can start early. A *regression tree* makes that guess as a flowchart of yes/no questions about the admission ("severity above 7?", "emergency?"), each answer leading to the next question, until it ends in a small group of similar past patients; the group's average stay is the guess. Grown until its groups hold only a handful of patients (five or more here), a tree learns the quirks of the exact patients it saw as well as the real pattern: had a few different patients come through the door, many of its guesses would change. How much one patient's guess changes from one set of past patients to another is the tree's *variance*; how far its guesses sit from the truth on average, over many such sets, is its *bias*.

*Bagging*, short for bootstrap aggregating, tames the variance. Make a new pile of 1,000 admissions by drawing from the ward's 1,000 at random and putting each back after it is drawn (a *bootstrap resample*): some admissions land in the pile twice, about a third not at all. Grow a tree on each of many such piles and average their guesses. It is like asking many colleagues who each read a different selection from the same box of case notes: their quirks partly cancel. They cannot cancel completely. Every pile came from the same box, so whatever those 1,000 admissions happen to share is in every tree, and past a point more trees change nothing. Averaging also leaves the guesses' long-run average where a single tree's would be, so bagging does not remove bias.

The third of admissions each tree never saw give a free test. Guess each past patient's stay using only the trees that never saw that patient (*out of bag*), and compare with what happened: like marking a student only on the questions they did not revise. The usual alternative, *cross-validation*, sets aside a fifth of the past patients in turn, refits on the rest and tests on that fifth, at the cost of five more bags.

The trees work on the *logarithm* of the stay, a scale on which 2 to 4 days is the same step as 7 to 14, so that one very long stay cannot swamp a group. The guess converts back to a *typical stay*: the stay that half of similar patients exceed. The ward refers a patient when their predicted typical stay is 7 days or more.

> 📈 *(central figure)*

<sub>P2 · decide · `06_ensembles/01_bagging/01_bootstrap_aggregating.ipynb`</sub>

### Random Forest — Feature Subsampling, OOB & Tuning

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P2 · decide · `06_ensembles/02_random_forest/01_random_forest_feature_subsampling_oob_tuning.ipynb`</sub>

### Extreme Randomisation

Picture a ward that phones patients after discharge when their severity score is high enough. If every nurse used the same cut-off, a patient just below it would get no call and one just above it a call from everyone: the decision jumps at one point. Now let each nurse pick her own cut-off at random, anywhere between the lowest and highest score she has seen, and count how many would call. The count climbs steadily as severity rises, with no single cliff. That is the idea of this notebook.

A *decision tree* is a flowchart of yes/no questions ("severity above 6.75?") that sorts patients into final groups, called *leaves*. A tree's *risk* for a patient is the share of past patients in their leaf who were readmitted; a forest's risk is the average over its trees. A *random forest* grows many trees, each on its own random redraw of the past patients, in which some appear twice and some not at all. At each question it draws a few *items* (recorded facts such as age or severity) at random and searches every possible cut-off on them for the one that best separates readmitted patients from the rest. *Extra trees* (short for extremely randomised trees) skip that search. At each question they draw a few items at random and one cut-off for each, anywhere in its range, and keep whichever ready-made question separates best. Every tree uses all the past patients. The best question is judged by *Gini impurity*, which measures how mixed a group is: the chance that two patients drawn from it had different outcomes (0 when all had the same). One extra tree is cruder than one searched tree. Averaged over hundreds of them, though, the risk changes in many small steps rather than a few big ones. The price is that a random cut-off seldom lands exactly where risk changes most, so very high and very low risks can be pulled towards the middle.

> 📈 *(central figure)*

<sub>P2 · decide · `06_ensembles/03_extra_trees/01_extreme_randomisation.ipynb`</sub>

### Adaptive Boosting

Picture a ward sister training a new nurse on a stack of past case cards. Each card shows one patient's test results and whether they turned out to have the disease. The nurse writes one simple rule, such as "bm_02 above 1.08 means disease", and the sister clips a paperclip to every card the rule got wrong. In the next round the cards are weighed, not counted: a card with clips counts for more, so the nurse's next rule is pushed to get those cards right, even at the cost of a few easy ones. After many rounds every rule votes on a new patient, and a rule that got more of the weighted cards right gets a louder vote. That is AdaBoost, short for *adaptive boosting*.

Each rule here is a *stump*: one yes/no question about one test, with an answer, disease or no disease, for each side. A *depth-2 tree* asks a second question on each side. A patient's *weight* is how much their card counts; all the weights add up to 1. The vote total is turned into a *risk*, a number between 0 and 1, by a fixed S-shaped curve.

There is a catch. These patients were made up by a computer program, the *generator*, which knows each patient's true chance of the disease from their tests. Some patients have the diagnosis their tests made unlikely: a patient with the disease whose markers look normal, or one without it whose markers look high. This notebook calls them *against the odds*. Any rule that calls them right also calls wrong the larger number of patients with similar tests and the other diagnosis, so their cards keep collecting clips.

Four scores judge the result on later patients. The *Brier score* is the average squared gap between the risk given and what happened (1 for disease, 0 for none): lower is better. The *AUC* is the chance that a patient with the disease gets a higher risk than one without: 0.5 is a coin toss, 1 is perfect. *Sensitivity* is the share of patients with the disease who are flagged; *specificity* is the share without it who are not. The *calibration slope* asks whether a risk can be taken at its word: it is 1 when the risks are spread out as far as the outcomes bear out, and below 1 when they are too extreme, too close to 0 and 1. How many rounds to run is chosen by *cross-validation* (CV): split the past patients into five parts, build on four, score the fifth, and rotate.

> 📈 *After 400 rounds the {ODDS.sum()} patients against the odds ({ODDS.mean():.4f} of 2,000) hold {W[-1][ODDS].sum():.2f} of the weight*

<sub>P1 · predict · `06_ensembles/04_adaboost/01_adaptive_boosting.ipynb`</sub>

### Gradient Boosting — Function-Space Descent & Early Stopping

A ward wants each patient's likely stay on the day they arrive. The method works with stays on a *log scale*, on which doubling a stay is always the same step, so that one very long stay counts for less. An average taken on that scale and turned back into days is called a *typical stay* here: about half of similar patients stay longer. It is shorter than the ordinary average in days, which a few very long stays pull up.

Gradient boosting builds each patient's estimate the way a team titrates a drug: a little at a time, checking after each change. It starts by giving every patient the same estimate: the typical stay of all the ward's past patients together. Here that is under 7 days, the cut for referral, so before the first correction nobody is referred. Then it looks at the *residuals*: each past patient's actual stay minus their current estimate, both on the log scale, positive for those it guessed too short and negative for those it guessed too long. It finds the single yes/no question about the admission ("severity above 4.05?") that best separates the too-short from the too-long. This one-question rule is called a *stump*. It then shifts every patient's estimate by a fraction of the average residual on their side of the question, so too-short guesses go up and too-long ones come down. That fraction is the *learning rate*: at 1 the estimate takes the whole average residual, at 0.1 a tenth of it. One question and one move make one *round*, and the next round asks a fresh question about what is still wrong. Each round lowers the error on the past patients a little. Each move is a step downhill on the total error, taken directly in the patients' estimates (in *function space*, the space of all possible estimates), rather than in the numbers of a formula. That is where the method gets its name.

There is a catch. Past patients' stays also contain chance: some patients stayed long for reasons no admission item records. After enough rounds the questions start chasing that chance, and the estimates for new patients get worse even while those for past patients keep improving. *Early stopping* guards against this. Set some past patients aside (*held out*), for example 200 of 1,000, fit the model on the rest, and after every round check how wrong it is about the held-out patients. Once that check has gone a set number of rounds (the *patience*, here 50) without reaching a new low, stop, and keep the model as it was at the low. A smaller learning rate takes more rounds to reach its best; once the rate is small, halving it roughly doubles them.

When the rounds end, each patient's estimate is turned back into days. The ward refers a patient when that typical stay is 7 days or more.

> 📈 *Lowest {LOW[1.0][1]:.4f} at rate 1; {LOW[0.3][1]:.4f} to {LOW[0.03][1]:.4f} at rates 0.3 to 0.03*

<sub>P2 · decide · `06_ensembles/05_gradient_boosting/01_gradient_boosting_function_space_descent_early_stopping.ipynb`</sub>

### XGBoost — Regularised Boosting & Constraints

Picture a discharge team refining a readmission checklist one round at a time. They start by giving every patient the ward's overall readmission rate as their *risk*, a number from 0 to 1. Each round they ask which past patients the current risks get most wrong, write one short flowchart of yes/no questions about the patient's recorded *items* (age, severity and so on), and add a tenth of the correction each resulting group seems to need. The flowchart is a *tree*, here at most 3 questions deep; each finishing group of patients is a *leaf*. Corrections are added on the *log-odds* scale, which runs over all numbers and turns back into a risk between 0 and 1. Round after round the corrections add up. That is *gradient boosting*; the version in scikit-learn, a free library of model-fitting code, is called *sklearn GBM* here.

XGBoost changes three things. It weighs each past patient by how far from settled their current risk is: most at a risk of one half, almost nothing near 0 or 1. It brakes: a small group's correction is shrunk (a penalty called λ, lambda), and a question is asked only if it improves the fit by more than a fee (γ, gamma). And when an item is blank, each question learns from the past patients which side a blank should join.

A *monotone constraint* is a rule set in advance, such as: more comorbidities may never lower a risk. XGBoost then refuses any question whose answer would break it.

How many rounds to run is chosen on a quarter of the past patients *set aside*: the round where their log loss is lowest. *Log loss* is the average surprise at what happened: a high risk for a patient who was readmitted scores well, a low one badly; lower is better. *Sensitivity* is the share of readmitted patients who were followed up; *specificity* is the share of the others who were left alone. *Cost* adds 3 for every missed readmission and 1 for every unneeded follow-up, per 1,000 discharges. *AUC* is the chance that a readmitted patient got a higher risk than one who was not; 0.5 is a coin toss. The patients were made up by a computer program, the *generator*, which knows each one's true risk.

> 📈 *(central figure)*

<sub>P2 · decide · `06_ensembles/06_xgboost/01_xgboost_regularised_boosting_constraints.ipynb`</sub>

### LightGBM & CatBoost

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `06_ensembles/07_lightgbm_catboost/01_lightgbm_catboost.ipynb`</sub>

### Binned Features (sklearn)

Picture a discharge team refining a readmission checklist one round at a time. Every patient starts at the ward's overall readmission rate as their *risk*. Each round the team asks which past patients the current risks get most wrong, writes one short flowchart of yes/no questions about their recorded *items* (age, severity, comorbidities and so on), and adds a tenth of the correction each group at the flowchart's ends seems to need. The flowchart is a *tree*, here at most 3 questions deep. Round after round the corrections add up: that is *gradient boosting*.

To choose a question such as "severity 4 or less?", the slow way, *exact search*, lines the patients up by severity and tries a cut-off between every two neighbouring values. The fast way is like a pigeonhole rack for the ward's notes. Before any tree is grown, each item is sorted once into ordered pigeonholes, the *bins*. To choose a question it only adds up, pigeonhole by pigeonhole, how wrong the risks of the patients inside are (that table of totals is a *histogram*), then tries cut-offs between pigeonholes. *max_bins* is the most pigeonholes an item may have, at most 255. If an item takes no more different values than that, every value gets its own pigeonhole and nothing is lost; if it takes more, each pigeonhole holds about the same number of past patients, and a cut-off can only fall between them.

A *blank* item, nothing recorded, goes in a pigeonhole of its own. At every question the method tries the blanks on each side and keeps whichever fits the past patients better, so it learns what a blank tended to mean: this is *native* handling of blanks (NaN, "not a number", is how the computer writes a blank). The alternative is *filling*: writing the past patients' *median*, their middle value, into every blank, sometimes with a yes/no *flag* item that says "this was blank". If no past patient had the item blank, there was nothing to learn, and scikit-learn sends a later blank, without a warning, to whichever side held more past patients.

*Fitting* a model is letting it learn its questions and corrections from past patients. A quarter of them are *set aside*; the other three quarters, which it learns from, are the *fitted* patients. How many rounds to run is chosen on the quarter set aside: the round where their *log loss* is lowest. Log loss is the average surprise at what happened: a high risk for a patient who was readmitted scores well, a low one badly; lower is better. *Sensitivity* is the share of readmitted patients who were followed up; *specificity* the share of the others who were left alone. *Cost* adds 3 for every missed readmission and 1 for every unneeded follow-up, per 1,000 discharges. *AUC* is the chance that a readmitted patient got a higher risk than one who was not; a coin toss scores one half. The patients were made up by a computer program, the *generator*, which knows each one's true risk.

> 📈 *(central figure)*

<sub>P2 · decide · `06_ensembles/08_hist_gb/01_binned_features_sklearn.ipynb`</sub>

### Stacking, Blending & Voting

Picture three consultants on a ward round, each giving a patient a *risk*, their chance that the patient is readmitted within 30 days. Here the three are computer models, called *members*: a *random forest* (many flowcharts of yes/no questions, called *trees*, each grown on past patients drawn at random, some twice, and averaged), *gradient boosting* (small trees added one after another, each correcting the last) and *logistic regression* (a weighted sum of the recorded items turned into a risk). There are four ways to turn three opinions into one decision. A *hard vote* asks each member "follow up or not?" at the agreed cut of 0.25 and goes with the majority. A *soft vote* averages the three risks and then applies the cut. A *stack* learns from past patients how far to trust each member. The past patients are split into 5 groups (folds); each member is *fitted* on four groups (learns its questions or weights from them) and gives risks to the fifth, until every past patient has three risks from members that never saw them (*out of fold*). A second, small model, the *combiner*, then weighs the three risks so that the combined risk best matches who was in fact readmitted; a weight can be large, near zero, or negative, pulling the combined risk the other way. It works on *log-odds*, a stretched scale for risk (the logarithm of risk ÷ (1 − risk)) on which a risk of 0.5 sits at 0 and risks near 0 or 1 are pulled far out. A *blend* does the same with a single quarter of past patients set aside for the combiner, instead of 5 rounds. Why not let the combiner learn from risks the members give their own past patients? A member that has memorised its patients looks nearly perfect on them, and the combiner would trust it for the wrong reason. How the combinations are judged: the patients are synthetic, made by a program (the *generator*) whose true risk for every patient is known; *cost* counts 3 for each missed readmission and 1 for each unneeded follow-up, per 1,000 discharges; *lift* is the cost of the member that did best on past patients (out of fold) minus the combination's; *expected cost* (cost *priced at the generator's risk*) charges each call at the generator's true risk instead of at the one outcome it drew (what happened), a follow-up costing 1 minus the risk and leaving a patient 3 times the risk; *sensitivity* is the share of readmitted patients followed up, *specificity* the share of the rest left alone; and *AUC* is the chance that a readmitted patient gets a higher risk than one who was not.

> 📈 *(central figure)*

<sub>P2 · decide · `06_ensembles/09_stacking/01_stacking_blending_voting.ipynb`</sub>

### Isolation Forest & Rotation Forest

Picture a stack of admission records and a game of twenty questions played at random. Pick one recorded *item* at random (age; *severity*, a 1-to-10 rating of how ill the patient was on admission; *comorbidities*, the number of other long-term conditions; prior admissions; or *stay*, the days spent in hospital) and a cut-off anywhere between its smallest and largest value in the stack, and split the stack in two. Keep splitting each pile with new random questions until every record sits alone or a set number of questions (8 here, for piles of 256) has been asked. A record whose stay reads 1,550.4 "days" is soon cut off by a question about stay; an ordinary record sits in a crowd and needs many questions. The number of questions it took (plus, for a record still sharing its pile, the typical number a pile that size would need) is the record's *path length*. One such set of random questions is a *tree*. An *isolation forest* grows many trees (100 here), each on a small random handful of the past records (256 here), and averages each record's path length over them. Its *anomaly score* turns that average into a number between 0 and 1: 0.5 for a record that needed the typical number of questions for a handful of 256 records (called c(256), about 10.24), nearer 1 for one cut off quickly. It learns from past records, faulty ones included, but is never told which ones are faulty; it only learns what is easy to single out. A record scoring above a chosen cut is *held* for a person to check. *Contamination* is the share of past records the analyst tells the forest to expect to be faulty; it only decides where that cut falls. The code here is checked against *scikit-learn*, a widely used free software library for machine learning.

A *random forest* predicts a patient's chance of an outcome, here a stay of 7 days or more, from a committee of *decision trees*: flowcharts of yes/no questions about one item each ("severity above 6.1?"). Each tree learns its questions from a *resample* of the past patients (drawn at random, some twice, some not at all), is offered only 3 of the 8 items at each question, and stops splitting where a final group, a *leaf*, would hold fewer than a set number, the *leaf limit* (1, 5, 20 or 50 here). That limit counts draws, so a patient drawn twice counts twice. The forest's answer is the average over trees of the share of long stays in the patient's leaf. A question about one item draws a boundary straight along that item, so where the true dividing line slopes across several items (here, the older the patient, the less severity it takes to make a long stay likely), a tree can only follow it as a staircase. A *rotation forest* changes what each tree sees. It first *standardises* the items (subtracts each item's average and divides by its spread, so that age in years and a yes/no for emergency admission count alike), shuffles them into small groups (3 here), and within each group builds new items that are weighted sums of the old ones, pointing in the directions in which a random three quarters of the past patients (at random, of the long stays only, the short stays only, or both) vary most: *principal components*. Every tree sees all the past patients, once each, and every item, but through its own *rotation* (its own set of weighted sums), so one question can be about "age and severity together". Its leaf limit therefore counts different patients, and at the same limit its leaves hold more of them than a random forest's; a *matched* random forest, its limit raised to make up for that, is compared as well. The rotation forest's answer is again the trees' average.

How they are judged. *Sensitivity* is the share of faulty records held (or of long stays flagged); *specificity* the share of clean records let through (or of short stays not flagged). *AUC* is the chance that a randomly chosen faulty record, or long stay, gets a higher score than a randomly chosen clean record, or short stay: 0.5 is guessing, 1 is perfect. The patients are synthetic, made by a program (the *generator*) that fixes each one's true chance of a long stay; *AUC at the generator's risk* scores a model against those true chances instead of against the one stay each patient happened to draw. A *microsecond* is a millionth of a second.

> 📈 *(central figure)*

<sub>P4 · predict · `06_ensembles/10_other_ensembles/01_isolation_forest_rotation_forest.ipynb`</sub>

## 29 — Evaluation & Metrics

### Diagnostic Accuracy — Sensitivity, Specificity, PPV, NPV, ROC, MCC & κ

Picture a sentry at a gate where very few vehicles carry anything dangerous. A sentry who waves every vehicle through is right about almost all of them, and stops nothing. A screening test can fail the same way. Here the test is a blood test: a patient is called *positive* when a substance in the blood, the biomarker bm_01, reads above a *cut-off* of 1.0, and *negative* otherwise. The patients are not real. A *generator*, a computer program, makes them up by fixed rules, so the truth about each one is known and every score below can be checked against it. The *development patients* are the 2,000 the test is first assessed on; *unseen patients* are new ones drawn afterwards. *Prevalence* is the share of those screened who have the disease. Every result falls in one of four boxes, the *2×2 table*: ill and positive (*true positive*), ill and negative (*false negative*, a miss), well and positive (*false positive*, a false alarm), well and negative (*true negative*). From that table: *sensitivity* is the share of the ill whom the test calls positive; *specificity* is the share of the well whom it calls negative; *PPV* (positive predictive value) is the share of positives who are ill, which is what a patient holding a positive result wants to know; *NPV* (negative predictive value) is the share of negatives who are well; *accuracy* is the share of all patients called right. When almost everyone is well, accuracy is almost all specificity, and *flagging nobody*, calling every patient negative, scores the share who are well. Moving the cut-off trades sensitivity against specificity. The *ROC curve* (receiver operating characteristic, a name from radar) plots sensitivity against the share of the well flagged, at every cut-off. The *ROC area* (often written AUC, area under the curve) is the chance that a randomly picked ill patient reads higher than a randomly picked well one: 0.5 is guessing, 1 is perfect. *MCC* (Matthews correlation coefficient) scores all four boxes at once, from 1 (every call right) through 0 (no better than chance; flagging nobody gets 0) to −1 (every call wrong). Cohen's *κ* (kappa) asks how far two *raters*, two people or two tests calling the same patients, agree beyond the agreement chance alone would give them from how often each says positive: 1 is full agreement, 0 is chance. On this generator, sensitivity, specificity and the ROC area belong to the test: they do not move when only the prevalence changes. PPV, NPV, accuracy, MCC and κ belong to the test and the population together, and they do move. Whenever fewer than half the positives are ill, flagging nobody is more accurate than the test.

> 📈 *(central figure)*

<sub>P1 · predict · `29_evaluation/01_classification_metrics/01_diagnostic_accuracy_sensitivity_specificity_ppv_npv_roc_mcc_κ.ipynb`</sub>

### MSE, RMSE, MAE, MAPE & R²

_(plain paragraph not yet written — teach-back pending)_

> 📈 *25 stays (1%) re-recorded at 90 days: MSE ×{at(*

<sub>P2 · decide · `29_evaluation/02_regression_metrics/01_mse_rmse_mae_mape_r².ipynb`</sub>

### Silhouette, ARI, NMI, NDCG & MAP

Think of two pieces of work a practice nurse might be asked to mark.

The first is a seating plan. Someone has sorted the patients in a waiting room into groups by how alike their records are, and nobody knows their diagnoses. The **silhouette** marks the plan without diagnoses. For each patient it compares the average *distance* (how different two patients' records are) to the others in their own group with the average distance to the patients of the nearest other group. A patient deep inside their group scores near 1, one on the border between two groups near 0, one nearer another group than their own below 0; the plan's score is the average over patients. It is an *internal* score: it can tell whether the groups are tight and far apart, not whether they are real. The **adjusted Rand index (ARI)** and **normalised mutual information (NMI)** mark the plan against the true diagnoses, so they are *external* scores, and they need a truth a real practice rarely has. ARI looks at every pair of patients and asks whether the plan and the truth agree on keeping the two together or apart, then takes off the agreement a random plan with the same group sizes would get: 1 is the same grouping, 0 no better than luck. NMI starts from doubt: how unsure you are which group a patient is in before you are told, and likewise which true group. It takes the doubt about one that is removed by learning the other, and divides it by the average of the two doubts. It is 0 when neither tells you anything about the other and 1 only when each gives the other away exactly, so a plan that splits a true group in two, or merges two, scores below 1. Nothing is taken off for luck.

The second is a worklist, the patients in the order a nurse will call them, top first. Each patient on it is worth a *gain* set by their grade of need, here 0 (healthy) to 4 (frail), and a place lower down counts for less, as the nurse may not get that far. Add up the reduced gains of the first k places (k is how far down the nurse gets, say 20), divide by the best total any order of the same patients could reach, and you have **NDCG** (normalised discounted cumulative gain): 1 for the best order. With *binary* gain a complex or frail patient is worth 1 and anyone else 0. With *linear* gain a frail patient is worth 4 and a complex one 3; with *exponential* gain they are worth 15 and 7, so a frail patient left low on the list costs far more. **Average precision (AP)** only asks yes or no (complex or frail, or not): walk down the first k places, and at each patient who should be on the list note the share of the places so far that hold such patients. Add those shares and divide by the number of patients who should be on the list, or by k if that is smaller: a patient in need who misses the first k places adds nothing. **MAP** (mean average precision) is AP averaged over several lists, here one per practice. NDCG and AP both need one fixed order: when two patients share a score, the list still has to put one of them first.

> 📈 *The silhouette peaked at k = {PICK[*

<sub>P1 · predict · `29_evaluation/03_clustering_ranking/01_silhouette_ari_nmi_ndcg_map.ipynb`</sub>

### Cross-Validation, Nested CV & Model Comparison

A *model* here is a formula that reads what is known about a patient (age, how ill they were, their other conditions, past admissions, how deprived their area is) and gives a *risk*: the chance they will be *readmitted*, back in hospital within 30 days. The ward calls every patient at a risk of 0.2 (one in five) or more, and judges a model by its *cost per 100 patients*: 4 for each readmitted patient not called, 1 for each patient called who was not readmitted. To learn that cost before using the model, it is tested on past patients it did not learn from. *Cross-validation* (CV) uses every patient for this: deal the 1,000 admissions into 5 piles, the *folds*; teach the model on 4 piles (800 admissions), count its cost on the fifth (200 it never saw), repeat until each pile has been tested once, and average the 5 costs. It works like mock exams marked by someone holding the answers. The piles can be dealt at random (*K-fold*); with the same share of readmitted patients in each (*stratified*); by date, always testing on admissions later than any taught on, so early rounds are taught on fewer (*temporal*); or with all of a patient's admissions in one pile (*by patient*), so no one is tested who was also taught on. Temporal piles would show a *drift*, a change in patients or risks over time. A *record set* is one made-up ward's 1,000 admissions; the experiments repeat everything on 500 of them.

There are two traps. If the team tries seven models and keeps the one with the lowest CV cost, that cost is the best of seven mock-exam marks: part of the win is luck, so it flatters the winner (the *winner's own CV*). *Nested CV* marks the way of choosing instead: in each of the 5 rounds the choice is made again using the 800 alone, the chosen model is taught again on all 800 (*refitted*), and only it is tested on the 200, which played no part in the choice. And to ask whether one model really costs less than another, both are tested on the same folds and the difference is taken each time: a *paired test*. It weighs the average difference against its wobble and gives a *p-value* (how often a difference this large would turn up by chance if the two cost the same; below 0.05 is called *significant*) and a *95% interval* (a range built to hold the true difference 95 times in 100). Repeating the folds with fresh shuffles (*10 × 10-fold*: ten shuffles of 10 folds) feels like more evidence but reuses the same 1,000 patients. The *naive t* test counts every fold as new evidence; the *corrected t* widens the wobble for what the folds share; *5 × 2-fold* splits the patients in half five times, teaching on one half and testing on the other, then the other way round. *SD* (standard deviation) is the typical distance of a value from its average; *SE* (standard error) is the SD of an average; *r* (correlation) runs from −1 to 1, with 0 meaning two quantities do not rise and fall together. Every patient here is made up by a *generator*, a program that draws patients from fixed rules, so each model's *true cost*, its cost per 100 on 200,000 later patients worked out from their true risks, is known, and every estimate is checked against it.

> 📈 *(central figure)*

<sub>P2 · decide · `29_evaluation/04_validation/01_cross_validation_nested_cv_model_comparison.ipynb`</sub>

### Calibration — Reliability, Platt, Isotonic

A forecaster who says "a 7-in-10 chance of rain" can be checked: collect the days she said it and count how often it rained. If it rained on about 7 in 10 of them, her chances can be taken at their word: they are *calibrated*. A risk model is checked the same way. A *risk* is a patient's chance of having the disease, from 0 (certainly not) to 1 (certainly). The model turns a patient's blood markers into a *score*, its *log-odds* (the risk rewritten as log(risk ÷ (1 − risk)), which stretches risks near 0 and 1 apart), and the S-shaped *sigmoid* curve turns the score back into a risk.

The check is a *reliability diagram*: sort the patients by the risk they were given, cut the list into ten equal groups (*tenths*), and plot each tenth's average risk against the share of it that had the disease. Calibrated risks lie on the diagonal, where average risk equals share. Four numbers sum it up. *Calibration in the large*: the average risk given against the share with the disease. The *calibration intercept*: that comparison on the log-odds scale; 0 is right, below 0 the risks ran too high. The *calibration slope*: 1 is right; below 1 the high risks were too high and the low ones too low, so the model was too sure of itself. *ECE* (expected calibration error): the average gap, over the tenths, between the risk given and the share with the disease. Even risks that are exactly right show a small ECE, because each share is counted from a limited number of patients.

A model can put patients in the right order and still give the wrong chances, for instance when it was developed where the disease was commoner. It can then be *recalibrated*: its risks *re-mapped*, each replaced by a corrected one with the patients kept in the same order, using patients from the new clinic whose diagnosis was confirmed. *Platt scaling* fits an S-shaped curve with two settings: one slides every risk up or down, the other spreads the risks apart or squeezes them together. Platt first softens each outcome a little (a patient with the disease counts as slightly less than 1, one without as slightly more than 0), so that a small sample cannot push the curve to "certain". *Isotonic regression* ("isotonic": only ever rising) fits a staircase: line the patients up by score; wherever a group has a higher share with the disease than the group just above it, merge the two and give both their combined share; repeat until the shares only rise. Each step's height is the share of its patients who had the disease. The staircase assumes only that risk never falls as the score rises, but its bottom step can be exactly 0 and its top step exactly 1. Neither re-mapping knows anything the model did not read: two patients with the same score get the same new risk, whatever else differs between them.

*AUC*: the chance that a patient with the disease was given a higher risk than one without; 0.5 is guessing, 1 is perfect order. *Brier score*: the average squared gap between the risk given and what happened (1 for disease, 0 for none); lower is better. The *generator* is the program that made these patients. It knows each one's *true risk*, which no real clinic can know, so every re-mapping here is checked against the truth.

> 📈 *Recalibrated on 1,000 clinic patients, *

<sub>P1 · predict · `29_evaluation/05_calibration_bias/01_calibration_reliability_platt_isotonic.ipynb`</sub>

### Science About This Repo — the Ledger and the Digest as Data

Think of a ward audit of incident forms. Each form is sorted into a kind (a fall, a drug error) and tagged with where it happened, and the audit compares how often each kind turned up on each ward. This notebook audits the building of this curriculum the same way. Its modules fall into three *tiers*, built roughly in turn: tier 1 the foundations, regression, classification, ensembles and evaluation; tier 2 clustering, dimension reduction, association rules, anomaly detection, first neural networks, image networks and time series; tier 3 the rest, from transformers to reinforcement learning. Here the *notebooks* play the part patients play elsewhere: each is one unit counted. Each notebook was checked by automatic rules, the *gates* (is every part present, is every number in the text printed by the code), and then read by an AI *reviewer*, which listed its faults, its *findings*. A notebook sent back was revised and read again, a second time for all but one, which was read three times; what the last reading still found *stands*, printed at the notebook's end. Each notebook explains its method three times, in three *registers*: Plain, for a first-time reader; Developer, in code; Technical, in mathematics. Every finding names the *check* it broke: DOMINGOS, for instance, is a pattern read as a cause or chance read as a real effect; the Technical-register check (Technical, for short) is a false piece of mathematics or an assumption passed off as a result; the Plain-register check (Plain) is a plain explanation a nurse would not follow first time. LEVEL is a claim that a result holds in clinical practice; GOAL a claim beyond what the notebook set out to do (predict, explain or decide); AMRHEIN a result read only as significant or not, instead of by its size; FIGURES a figure that argues nothing or whose title misreports it. The first reading, *round 1*, could list at most three findings until the rules changed on 22 December and at most six after, when the second reading also narrowed to the cells the revision changed: that limit is the *cap*. A notebook may decline an experiment its data cannot support with a line starting "⛔ Abstention"; the figure gate asks for five figures, one fewer for each abstention, up to two.

Three tools compare groups of notebooks. The *mean* is the total count divided by the number of notebooks. A *bootstrap interval* shows how much a mean could wobble: pick as many notebooks as the group holds, at random and putting each back after picking, work the mean out again, repeat 2,000 times, and keep the middle 95% of the answers. A *permutation test* asks whether a gap between two groups could be luck: if the labels meant nothing, every way of dealing the notebooks into two groups of the same sizes would be as likely as the real one, and the *p-value* is the share of deals giving a gap at least as large. A small p-value says the labels go with the counts; it does not say why. When a share is 0 of 36, every re-draw is 0 again, so a third tool, the *exact interval*, gives the range of true shares that would make 0 of 36 unsurprising. A list of faults can also follow the checklist's order by luck: two different faults written in random order fall in checklist order half the time, three one time in six; adding these chances over the lists gives the number in order *expected by chance*.

> 📈 *(central figure)*

<sub>P4 · explain · `29_evaluation/06_meta/01_science_about_this_repo_the_ledger_and_the_digest_as_data.ipynb`</sub>

### Demographic Parity, Equalised Odds & Calibration Across Groups

Two wards share one falls rule: put a sensor mat beside any patient whose *risk* (chance) of a fall is 1 in 5 or more. On the older ward most patients pass that line; on the younger ward few do. Same rule, so is it fair? That depends on which of three questions you ask.

- *Calibration*: does a risk mean the same on both wards? If a group of patients is told 1 in 5, about 1 in 5 of them should fall, on either ward.
- *Demographic parity*: does the same share of each ward get a mat?
- *Equalised odds*: are the rule's mistakes shared equally? Of the patients who do fall, the same share had a mat on each ward (*sensitivity*), and of those who do not fall, the same share were left without one (*specificity*).

When falls are commoner on one ward, these collide. A rule that is any use cannot give both wards the same share of mats and also make its mistakes equally: the ward with more fallers needs more mats. And if the mistakes are equal, a mat tells you less on the ward where falls are rare, because more of its mats are beside patients who will not fall. Only a rule that never gives a needless mat escapes that second clash.

To force equality, you can give each ward its own line. Equal shares: the same share of each ward gets a mat. Equal sensitivity: each line is set to catch the same share of fallers. Equalised odds: falls may be harder to foresee on one ward, so the other ward has to be brought down to its level, and the standard way is to ignore the risk for some patients there and toss a weighted coin.

An *audit* is this marking, group by group. It needs an answer sheet: who really had the condition. If the record misses more patients in one group than another, calibration and sensitivity can look right for an unequal model and wrong for an even one. Two more terms: *AUC* is the chance that a patient with the condition was given a higher risk than one without (0.5 is guessing, 1 is perfect), and the *generator* is the program that made these patients, so here the true answer sheet, and each patient's exact *true risk* given their record, are known.

> 📈 *Calibration: average risk within {ga.calibration:.3f}\nof the share with the condition in every age band*

<sub>P1 · explain · `29_evaluation/07_fairness/01_demographic_parity_equalised_odds_calibration_across_groups.ipynb`</sub>

## 07 — Clustering

### K-Means Family — Lloyd, k Selection & Variants

Picture a practice nurse sorting patient cards into five piles, one per care plan. She lays five cards on the table as the first pile tops. Every other card goes on the pile whose top it most resembles. Then each pile's top is replaced by a made-up "average patient" of that pile, its *centre*. She re-sorts every card against the new centres, re-averages, and repeats until no card moves. That is *Lloyd's algorithm*, the usual way of doing *k-means*; *k* is the number of piles, chosen before she starts.

"Resembles" means *distance*: the straight-line separation between two patients across all the items at once. Items come in different units (years, mmHg, counts), so each is first *standardised*: written as how many *standard deviations* (SDs, the typical spread around the average) it sits from the practice's average. A yes/no item such as smoking becomes two values, one per answer.

To score a sorting, add up, over every patient, the squared distance to their pile's centre. That total is the *inertia*, J: lower means tighter piles. Each step can only lower J or leave it alone, so the sorting always stops. Where it stops depends on the first cards laid down: it can stop at a sorting that no single step improves but that is not the tightest possible. So k-means is run from several starts and the lowest J kept. *k-means++* chooses the starting cards by a raffle in which a card's tickets grow with its squared distance from the nearest card already chosen, so the starts spread out; *random* starts draw k cards blind.

Four rules are used to choose k. The *elbow*: J falls as piles are added; pick the bend where it stops falling steeply. The *silhouette*: for each patient, how much nearer they sit to their own pile than to the next-nearest pile, from −1 to 1 (near 0 is on a border); pick the k with the highest average. The *gap statistic*: work out J again for made-up patients spread evenly over the same ranges, with no piles at all. The *gap* is how many times bigger that J is than the real patients' J, put on a log scale and averaged over several made-up sets. Pick the smallest k beyond which one more pile does not widen the gap by more than its wobble from one made-up set to the next. *Calinski–Harabasz* (CH): how far apart the pile centres sit against how tight the piles are, with an allowance for the number of piles; pick the highest.

These patients were made by a computer program, the *generator*, which put each one in one of five *segments*: healthy, rising risk, chronic stable, complex and frail. k-means never sees the segment; this notebook calls what k-means finds *groups*. The *adjusted Rand index* (ARI) compares groups with segments: for every pair of patients, do both put the pair together, or both keep them apart? It is 1 for perfect agreement and about 0 for groups dealt at random.

> 📈 *The tightest five groups found (J = {LOW:,.0f}) are not the true segments (J = {J_TRUE:,.0f})*

<sub>P1 · explain · `07_clustering/01_kmeans/01_k_means_family_lloyd_k_selection_variants.ipynb`</sub>

### Hierarchical Clustering — Linkage, Cutting & BIRCH

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `07_clustering/02_hierarchical/01_hierarchical_clustering_linkage_cutting_birch.ipynb`</sub>

### Density-Based Clustering — DBSCAN, OPTICS, HDBSCAN & Mean Shift

Picture each patient as a dot on a chart of two markers. A *phenotype* here is a crowd of dots: patients who sit close together, with emptier ground between one crowd and the next. Density-based clustering finds the crowds the way you might spot groups in a busy waiting room. Pick a reach, the *radius* (written *eps*), and imagine a circle of that radius round each patient. A patient whose circle holds at least a set number of patients, themselves included (*min_pts*), is a *core* patient: they stand in a crowd. Core patients within one radius of each other are in the same group, so a group can bend like a queue round a corner. A patient who is not core but stands within one radius of a core patient joins that group at its edge (a *border* patient). Everyone else is *noise*: the method gives them no group, which here means "no phenotype found". That recipe is *DBSCAN*, and everything rests on the radius. The *k-distance curve* is one way to choose it without knowing the answer: line the patients up by how far each must reach to touch their fourth-nearest neighbour; patients in crowds need a short reach, stragglers a long one, and the bend between the two (the *knee*) is a candidate radius. *OPTICS* avoids choosing: it walks from patient to patient, always stepping next to the one easiest to reach from where it has been, and writes down the length of each step (the *reachability*). Drawn in walking order, crowds show as valleys and the empty ground between them as walls, and any radius can be tried by drawing a horizontal line across. *HDBSCAN* reads the same kind of picture by itself and keeps the groups that hold their patients together longest as the radius shrinks, so a loose crowd and a tight one can both be kept. *Mean shift* works differently: put a circle on each patient, move it to the average position of the patients inside, and repeat until it settles on the most crowded spot nearby (a *peak*); patients whose circles settle on the same peak are one group, and everyone gets a group. To check a grouping against the true phenotypes we use the *adjusted Rand index (ARI)*: for every pair of patients, do the groups and the phenotypes agree on keeping them together or apart? 1 means exact agreement, about 0 no better than chance; patients called noise count as one more group. For the noise call itself, *sensitivity* is the share of patients with no phenotype who were called noise, and *specificity* the share of patients with a phenotype who were not.

> 📈 *(central figure)*

<sub>P1 · predict · `07_clustering/03_density/01_density_based_clustering_dbscan_optics_hdbscan_mean_shift.ipynb`</sub>

### Gaussian Mixtures — EM & Model Selection

Picture each patient as a dot on a chart of two markers. Patients of one subgroup crowd round a centre and thin out away from it, like people round a bandstand: most close in, fewer further out. A *Gaussian mixture* says each subgroup's dots form a *bell*: a cloud densest at its centre and fading evenly outwards, its outline a circle or an oval. The mixture is a few bells (their number is written *k*), each with a size (how common its subgroup is), laid on one chart. For one patient, each bell is weighed by its size and by how typical the patient's readings are of it; a bell's share of the total is the patient's *membership probability* for that subgroup. Deep inside one bell it is near 1; where two bells overlap it splits between them. The bells are found by *EM*, a loop like a triage nurse sorting in pencil: guess the bells; give every patient membership probabilities from the guess (the *E-step*); redraw each bell's size, centre and spread from all the patients, each counted by their probability for it (the *M-step*); repeat. The *log-likelihood* scores how well the bells explain the readings (higher is better; averaged per patient, it is the *mean log-likelihood*). Each round should raise it or leave it, and EM stops when it barely moves. Where it stops depends on the first guess (the *start*): *random* gives every patient made-up probabilities; *points* centres the bells on patients picked at random; *k-means++* picks them at random but favours patients far from those already picked; *kmeans* starts from a k-means grouping (each patient joined to the nearest of k centres). The *covariance type* sets the outlines allowed: *full*, a tilted oval for each bell; *tied*, one tilted oval shared by all; *diag*, an oval for each bell lined up with the marker axes; *spherical*, a circle for each. A type *fits* when the generator's own outlines are among those it allows. *BIC* and *AIC* choose the number of bells, k, and the type: each adds a charge for every number the mixture estimates (a *parameter*) to minus twice the log-likelihood, and the lowest total wins; AIC charges 2 per number and BIC 6.9 at 1,000 patients, so BIC prefers fewer. To check against the truth: the generator's own bells give each patient a true membership probability, and the *gap* is the average, over patients, of half the summed differences between the mixture's probabilities and those, after pairing each bell with a subgroup (0 identical, 1 no overlap). A patient is *sure* when one subgroup gets at least 0.9; the mixture *states* how often its sure patients should be wrong (the average of 1 minus that probability), and we count how often they are (*found*). The *adjusted Rand index (ARI)* asks, for every pair of patients, whether the mixture's likeliest subgroups and the true ones agree on keeping them together or apart: 1 means exact agreement, about 0 no better than chance.

> 📈 *(central figure)*

<sub>P1 · predict · `07_clustering/04_gmm/01_gaussian_mixtures_em_model_selection.ipynb`</sub>

### Spectral Clustering

Picture each patient as a dot on a chart of two markers, and a *phenotype* as a set of dots that belong together. Spectral clustering starts by tying a string between patients who resemble each other: the closer two dots, the stronger the string. A string's strength, from 0 to 1, is the two patients' *similarity*; the web of patients and strings is a *graph*; and a patient's strings added together are their *degree*, a measure of how well connected they are. The strings can be tied in several ways. The *fully connected* graph ties every pair, with a strength that fades with distance at a rate set by a width, *σ* (sigma): two patients one σ apart keep about three-fifths of full strength, three σ apart almost none. σ can be set without knowing the answer: the *10th-nearest rule* takes the median (middle value) of each patient's distance to their 10th-closest patient; the *median-pair rule* takes the median distance between any two patients; *local scaling* gives each patient their own σ, their distance to their 7th-closest patient, and a string between two patients uses both their σ values. The *eps-neighbourhood* graph ties full-strength strings only between patients within a fixed radius, *eps*. In the *nearest-neighbour* (kNN) graph each patient names their 10 closest patients (always 10, whatever the number of groups) and a string is tied if either named the other; in the *mutual* kNN graph, only if both did. A sparse graph can fall apart into *pieces* with no string between them, and a patient with no string at all is *isolated*.

The method is told how many groups to make, *k* (here always the true number of phenotypes, 2, 3 or 5; not the kNN graph's 10), and looks for the way to cut the web into k pieces that snaps as little string as possible without being lopsided. One score for this, *Ncut*, divides the string each group loses by the group's own total string; another, *RatioCut*, divides it by the group's number of patients. Trying every possible cut is hopeless, so the method solves an easier problem: give every patient a number so that patients joined by strong strings get nearly the same number. The table that scores how much the numbers jump across strings is the *Laplacian*. Its best numberings (its *eigenvectors*: the first gives everyone the same number, or for the symmetric version a number set by their degree; the next ones change mostly where few strings cross between parts of the web) become each patient's new coordinates, the *embedding*. Patients joined by a chain of strong strings land close together in it even if the chain curved round the chart. *k-means* then groups them there: each patient joins the nearest of k centres, each centre moves to the average of its patients, and the two steps repeat.

The *unnormalised* Laplacian counts every string at face value and goes with RatioCut. The two *normalised* ones, *random-walk* and *symmetric*, first scale by each patient's degree, so that a crowded patient and a lonely one count alike, and go with Ncut; the symmetric one also gives every patient's coordinates the same length before k-means. A *new* patient is placed without refitting: their coordinates are the average of the coordinates of the past patients they are tied to, stronger strings counting more, with a small correction per coordinate (the *Nyström rule*), and they join the nearest centre. A new patient tied to no one is left unplaced. *Past* patients are the half the method is fitted on, *later* patients the half placed afterwards. To check a grouping against the true phenotypes we use the *adjusted Rand index (ARI)*: for every pair of patients, do the grouping and the phenotypes agree on keeping them together or apart? 1 means exact agreement and about 0 no better than chance.

> 📈 *(central figure)*

<sub>P1 · predict · `07_clustering/05_graph_based/01_spectral_clustering.ipynb`</sub>

### Affinity Propagation

Picture a practice meeting where every patient may put forward one other patient as "the one most like me", and the patients put forward become the representatives, the *exemplars*, of their groups. An exemplar is a real patient, not a made-up average, so a clinician can open that one record and read it. Affinity propagation chooses the exemplars by letting patients and candidates pass notes back and forth, like an election held by letter.

It needs two things. *Similarity*: how alike two patients are, scored as minus the squared straight-line distance between them across the routine items (age, blood pressure, eGFR, a measure of kidney function, GP visits and so on). Each item is first *standardised*: written as how many *standard deviations* (the typical spread around the average) it sits from the average, so years and mmHg count alike. Identical patients score 0; the further apart, the more negative. And the *preference*: each patient's score for putting themself forward. It is the one dial. A preference near 0 lets many patients stand, so there are many small groups; a very negative one lets few stand, so there are a few large groups. Two common settings are the *median* (middle value) of all the pairwise similarities and their *minimum* (lowest value).

The notes come in two kinds. Each patient sends each candidate a *responsibility*: "this is how much better you suit me than my best other option". Each candidate replies with an *availability*: "this is how much support I have from the other patients"; a reply to another patient can discourage but never adds encouragement beyond neutral. A patient whose note to themself plus reply to themself comes to more than 0 is, for now, an exemplar. The notes go back and forth until the set of exemplars has stayed the same for a fixed number of rounds in a row. If a round limit comes first, the run has *not converged*, and what it returns is wherever it stopped. *Damping*, λ (lambda), keeps a share λ of each old note and takes only the rest from the new one, to stop the notes swinging back and forth. A resting point at one damping is a resting point at any other, but whether the notes reach one, and which, can depend on the damping. Finally every patient joins the exemplar most like them. The score the notes aim to raise is the *net similarity*: each patient's similarity to their exemplar, added up, minus the preference's charge once for every exemplar.

Here, the *segment* (healthy, rising risk, chronic stable, complex, frail) is the hidden label the computer program that made the patients, the *generator*, gave each one; the method never sees it. Each exemplar is *named* by its own segment, as a clinician reading that one record might name it, and a *later* patient, one the method never saw, takes the name of the exemplar most like them. *Accuracy* is the share of later patients named right. For frailty, *sensitivity* is the share of frail later patients named frail, and *specificity* the share of the others not named frail. The *adjusted Rand index* (ARI) asks whether the groups match the segments: for every pair of patients, do both keep the pair together, or both apart? 1 is exact agreement, about 0 no better than chance.

> 📈 *The preference set K: {mm(few.K)} at 4–10× the minimum,\n{mm(mn.K)} at the minimum, {mm(md.K)} at the median*

<sub>P1 · predict · `07_clustering/05_graph_based/02_affinity_propagation.ipynb`</sub>

### Self-Organising Maps

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Draw 42 U-matrix: borders between names (white)\nare {R1[*

<sub>P1 · predict · `07_clustering/06_other_clustering/01_self_organising_maps.ipynb`</sub>

### CURE & CLARANS

Picture each patient as a dot on a chart of two *markers* (routine measurements). A *phenotype* here is a group of dots that belong together, made by a computer program (the *generator*) that hides each patient's phenotype from the methods. Some groups are round (*blobs*), some curve like two interlocking crescents (*moons*), one ring sits inside another (*rings*), some are tight and others loose (*variable density*), some are stretched (*anisotropic*), two are interleaved spiral arms (*spirals*), and in one set scattered patients belong to no phenotype (*with noise*). Comparing every patient with every other gets slow quickly: twice the patients means four times the pairs. Both methods here are shortcuts, and both are told the true number of phenotypes.

*CURE* works on a random *sample* of *past patients*, those the method learns from. Think of a parade ground with several crowds on it. To describe each crowd's outline, post a few stewards round its edge: the first where the crowd reaches farthest from its middle, each next one as far as possible from the stewards already posted, up to *c* stewards. Then walk each steward a share *α* (alpha, the *shrink*) of the way towards the crowd's middle. These stewards are the group's *representative points*. Every patient starts as a crowd of one; again and again the two crowds whose nearest stewards stand closest are joined and given new stewards, until the wanted number of groups remains. With α = 0 the stewards stay on the edge, so a group can grow along a curve, but a trail of stray patients can also join two groups. With α = 1 every steward stands on the middle, so groups are compared only by their middles. Part-way through, CURE's *outlier step* sets aside every group still holding only one or two patients once the groups have fallen to a third of the sample, as likely strays (*outliers*). Afterwards each *later patient*, one the method never saw, joins the group of their nearest steward: one distance per steward, however many patients the groups came from.

*CLARANS* chooses *medoids*: real patients, one per group, each standing for their group; every patient joins the nearest medoid. The *cost* adds up how far every patient is from their medoid; lower is tighter. The thorough way, *PAM*, tries every possible *swap* (one medoid out, one other patient in), makes the best one, and repeats until no swap helps; each round tries every swap, so its work grows with the square of the number of patients. CLARANS starts from medoids picked at random and tries swaps picked at random, taking any that lowers the cost. After *maxneighbor* misses in a row it stops, and it repeats all this *numlocal* times from fresh random starts, keeping the cheapest result. Each *swap examined* touches every patient once, so swaps examined count the work. A later patient joins the nearest medoid. Medoid groups are always divided by straight borders halfway between medoids, so a group cannot bend round another group.

To score a grouping against the phenotypes we use the *adjusted Rand index (ARI)*: for every pair of patients, do the groups and the phenotypes agree on keeping them together or apart? 1 means exact agreement, about 0 no better than chance; patients with no phenotype count as one more group. Treating "set aside as an outlier" as a test for "has no phenotype", *sensitivity* is the share of no-phenotype patients set aside and *specificity* the share of patients with a phenotype kept. A *draw* is one freshly generated practice; results give the *median* (middle value) and the lowest and highest over 5 draws.

> 📈 *Median later-patient ARI over 5 draws (cell colour and number): rings and blobs both above 0.9 at {both} of 28 settings; best worst-of-six (spirals aside) {W6.loc[bc, ba]:.2f} at c {bc}, α {ba}*

<sub>P4 · predict · `07_clustering/06_other_clustering/02_cure_clarans.ipynb`</sub>

## 08 — Dimensionality Reduction

### Principal Component Analysis — Variance, Reconstruction & Variants

An *item* is one routine measurement, such as age or blood pressure. Picture the practice's patients as a cloud of points in a room with one direction per item: 15 directions, more than anyone can see at once. PCA turns the cloud the way you would turn a rugby ball in your hands until its longest stretch lies left to right. That longest stretch is the first *principal component*, or *axis*; the second axis is the longest stretch at right angles to the first; and so on, one axis per item. A patient's *score* on an axis is how far along it they sit from the average patient. The 2-D map plots every patient's scores on the first two axes, which together span a flat sheet, the *plane*; *k* is the number of axes kept.

First every item is *standardised*: written as how many *standard deviations* (SD, the typical distance from the average) the patient sits from the average, so that years, mmHg and visit counts weigh alike. *Spread* (the *variance*) is the average squared distance from the average patient; once standardised, each item brings one unit of spread. An axis's *eigenvalue* is the spread along it, so an eigenvalue of 1 is one item's worth. Each axis is a recipe that mixes the items, and an item's *loading* is its weight in that recipe, between −1 and 1.

From their scores alone a patient can be *rebuilt*: the nearest record to theirs that lies flat on the map. The *share kept* is 1 minus the rebuilt records' squared error divided by the patients' total spread. Axes can only save effort where items rise and fall together, measured by their *correlation*: −1 (one up, the other down), 0 (unrelated), 1 (in step). If the 15 items were unrelated, every axis would carry about one item's worth and two axes would keep about 2 in 15. *Parallel analysis* shuffles each item's values among the patients on its own, which keeps each item's spread but breaks every link between items, and asks which axes beat what the shuffled copies give by chance: here, an axis must carry more spread than in 95 of 100 shuffled copies (their *95th percentile*).

*Sparse PCA* is a variant whose axes use only some of the items. An item joins an axis only if it moves with the axis by more than a cut-off, α (alpha), on the correlation scale (exactly so for the first axis; later axes work on what the earlier ones left); the rest get a loading of exactly 0. Raising α is meant to leave fewer items per axis, easier to read, at the cost of less spread kept. But the method's answer depends on where its search starts, and at a new α it can settle on different items, so a larger α need not give fewer items or less spread kept.

The patients here come from a computer program, the *generator*, which gives each one a segment that PCA never sees. Their differences split into *between-segment* spread (segment averages differ: frail patients are older than healthy ones) and *within-segment* spread (patients in one segment still differ); the two add up to the whole. *Segment spread* is short for the between-segment spread, and an item's *between-segment share* is the part of its own spread that comes from segment averages differing. A segment's *centre* on the map is the average position of its past patients. A *draw* is one freshly generated practice of 10,000: PCA is fitted on 2,000 *past* patients and judged on the other 8,000, the *later* patients. Two maps from different draws *overlap* 1 if they show the same plane and near 0 if they share no direction. Item names: eGFR (kidney function), LDL (cholesterol), HbA1c (average blood sugar over months), BMI (weight for height), sbp (systolic blood pressure), GP and ED (emergency department) visits, and IMD, a deprivation score from 1 to 5.

> 📈 *k = 2 keeps {G1.between.min()[2]:.3f}–{G1.between.max()[2]:.3f} of segment spread, {G1.within.min()[2]:.3f}–{G1.within.max()[2]:.3f} of within*

<sub>P1 · explain · `08_dimensionality_reduction/01_pca/01_principal_component_analysis_variance_reconstruction_variants.ipynb`</sub>

### Truncated SVD, Factor Analysis & ICA

Each *note* here is one templated sentence: an age, two to four symptoms of one *complaint* (cardiac, respiratory, neurological, abdominal, musculoskeletal or minor), a *duration* ("for two days") and a *closing remark* ("no red flags"). A computer reads it as a row of *TF-IDF weights*, one per word: how often the note uses the word, boosted when few notes use it (rare "slurred" says more than "presents", which every note has), then scaled so long and short notes weigh alike. With 72 words, a note is a point in a space with 72 directions.

*Truncated SVD* (singular value decomposition), called *latent semantic analysis* (LSA) when used on words, squeezes the 72 columns into *k* new ones, the *axes*: like describing every patient on a ward by a handful of summary scores instead of the whole chart. Each axis is a recipe of word weights, chosen so that the k axes rebuild the table as closely as any k could; words that turn up together tend to share an axis. It does not subtract the average note first, so axis 1 is roughly "what every note shares". An axis's *singular value* says how much of the table it carries, and k is set where the singular values drop most sharply (after the first).

Any k axes can all be turned together, like the hands of a clock, without losing anything: the flat space they span, every note's position in it, and any risk predicted from all k together stay the same. Only what each single axis means changes. Varimax, below, is one way of choosing the turn. ICA, below, is not just a turn: it first stretches or squeezes the axes, then turns them. Notes then sit closer together or further apart than before, but in the same flat space, and any risk predicted from all k together still stays the same, since the old k numbers can be worked back from the new ones.

*Factor analysis* (FA) assumes k hidden *factors* drive the words: each word mixes the factors in fixed amounts (its *loadings*) plus a private wobble of its own (its *uniqueness*). A word whose wobble is driven to zero, so that the factors explain it completely, is a *Heywood case*; words that always come together can end up that way, as "shortness of breath" did here. *Varimax* turns the factors so that each uses a few words strongly and the rest hardly at all, which is easier to read. FA is a different model from LSA, so its k factors need not span LSA's space.

*Independent component analysis* (ICA) assumes each note is a blend of separate *sources* that vary independently, like two people talking at once into two microphones. It first stretches or squeezes LSA's k axes until the notes spread out equally in every direction (*whitening*), then turns them until each is as unlike a bell curve as it can be, because blending independent sources pulls the result towards a bell curve, so the least bell-shaped directions are the unblended sources. It recovers sources only up to their order and sign.

The patients come from a computer program, the *generator*, which draws each note's complaint, duration and closing remark independently: the three *template parts*. An axis's *spread* is how much notes differ along it; an axis is *mostly one part* when, of the spread that the three parts explain together, one part explains 0.9 or more. A *correlation* runs from −1 to 1 and says how closely two things rise and fall together; |correlation| is its size, sign ignored. *Urgent* is the condition to flag: the generator sets its chance from the complaint alone, times 1.3 above age 70. *Logistic regression* turns the k numbers into each patient's *risk*, a predicted chance of urgent; a patient is *flagged* at a risk of 0.5 or more. *Sensitivity* is the share of urgent patients flagged, *specificity* the share of the others not flagged, and the *AUC* the chance that a random urgent patient gets a higher risk than a random non-urgent one (0.5 a coin toss, 1 perfect). The yardstick is the *red-flag rule*: flag any note naming chest pain, pain radiating to the arm, weakness on one side, slurred speech, confusion or shortness of breath. A *draw* is one freshly generated set of 5,000 notes: every method is fitted on the first 3,000 (*past* patients) and judged on the other 2,000 (*later* patients).

> 📈 *Draw 42, {name}: {one(E)} of {K[SEED]} mostly one part*

<sub>P1 · predict · `08_dimensionality_reduction/02_linear_other/01_truncated_svd_factor_analysis_ica.ipynb`</sub>

### NMF & LDA (Supervised)

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Later patients: one LDA axis scored AUC {R2.later.median():.3f}, the first PCA axis {R2.pc1.median():.3f}; PCA needed k = {kk} axes to match LDA (medians of 5 draws)*

<sub>P1 · predict · `08_dimensionality_reduction/02_linear_other/02_nmf_lda_supervised.ipynb`</sub>

### t-SNE & UMAP

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Draw 42, perplexity {p}: lesion spread\n{g[1] / g[0]:.2f}× clear on the map ({px:.2f}× in the pixels)*

<sub>P1 · predict · `08_dimensionality_reduction/03_manifold/01_t_sne_umap.ipynb`</sub>

### Isomap, LLE, Spectral Embedding & MDS

Picture a long paper strip with every patient sitting at one spot on it. How far along the strip they sit is how far their disease has gone (their *stage*); across the strip runs a second trait that has nothing to do with the disease. Now roll the strip up like a Swiss roll. The three measurements show only where each patient sits in the rolled-up space, so an early patient and an advanced one, a turn of the roll apart, can sit close together. A *map* here is a flat picture with one dot per patient, drawn from the measurements alone, in the hope that it unrolls the strip. There are four ways to draw it.

- **MDS** (multidimensional scaling) is given nothing but a table of distances between patients, and places the dots so that distances on the map match the table as closely as it can. Hand it straight-line distances and it faithfully draws the roll still rolled up, with patients on neighbouring turns drawn close together.
- **Isomap** first swaps each straight-line distance for a *walking distance*: hop from patient to patient, each hop only to one of the k patients nearest to where you stand, and add up the hops, the way you would measure a coastline by walking it. The walks follow the strip, so MDS on the table of walks unrolls it. One hop across the gap between two turns (a *short-cut*), and every walk that can use it comes out too short.
- **LLE** (locally linear embedding) writes each patient as a recipe of their nearest neighbours, "mostly like this one, partly like that one", and then draws a flat map on which every patient is, as nearly as it can be, the same recipe of the same neighbours. A setting called the *regulariser* (reg) decides how freely the recipes may be chosen; a larger reg pushes every neighbour's share towards equal.
- **Laplacian eigenmaps** (also called spectral embedding) link each patient to their nearest neighbours like beads on elastic, and let the beads settle so that linked beads sit close together. The links can all pull equally, or pull more weakly the farther apart the patients are (a *heat kernel*, whose reach is set by σ).

A new patient is placed on a finished map from their distances to the past patients, without redrawing it. A map is read with a straight-line rule (logistic regression) fitted to past patients' positions on it. The *AUC* is the chance that a randomly chosen patient with the condition is given a higher risk than one without (0.5 is a coin toss, 1 is perfect). *Sensitivity* is the share of patients with the condition who are flagged, *specificity* the share without it who are not. A *Shepard diagram* plots, for every pair of patients, their distance on the map against their true distance along the strip. *Stress* measures how far those pairs stray from a single straight line (0 is perfect, 1 is no agreement). Two maps' *alignment* is the share of each patient's 10 nearest neighbours that both maps agree on (1 is all of them).

> 📈 *Draw 42, {nm}: stress {sh[*

<sub>P1 · predict · `08_dimensionality_reduction/03_manifold/03_isomap_lle_spectral_embedding_mds.ipynb`</sub>

### Random Projections

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Experiment 2, later patients: of {len(rk):,} random matrices ({len(KS)} k × {len(DRAWS) * N_MAT}), {bk} kept more neighbours than PCA in its draw and {bo} more own-segment patients*

<sub>P4 · predict · `08_dimensionality_reduction/03_manifold/04_random_projections.ipynb`</sub>

### Autoencoders & VAEs for Reduction

Picture a handover by radio. One nurse looks at a picture and may read out only a few numbers; a colleague who cannot see it redraws it from those numbers. The first nurse is the *encoder*, the numbers are the *code*, the colleague is the *decoder*, and the limit on how many numbers is the *bottleneck*. They practise on past patients. After each try, every dot (*pixel*) of the redrawn picture is compared with the real one; the gaps are squared and averaged, and that average is the *rebuild error*. Each then changes their habits a little to shrink it. The pair is an *autoencoder*. Nobody tells them which pictures hold a lesion.

If both may only add up weighted numbers, the autoencoder is *linear*. With enough practice it ends up redrawing as PCA does, though its own numbers need not be PCA's: the same information can be shared out among them in many ways. If both may also *bend*, so that a number's effect changes with its size, they may redraw better from the same count of numbers, but they can also learn the practice pictures by heart. So some past patients are kept aside, and the version that redraws those best is the one used.

In a *variational autoencoder* (VAE) the first nurse reads out each number as a smudge, "about this, give or take that": a *cloud* with a centre and a width. Every cloud pays a *price* for differing from one standard cloud, centred on 0 with width 1, and a number that does not earn its price goes unused. That keeps all patients' codes around the same place, so we can hold every number but one still, slide that one, and watch the redrawn picture change. This is a *traversal*. It shows what the decoder does with a number, not what causes anything in a patient.

To see whether a code still shows a lesion, we fit a *rule* on past patients whose answer is known. A *straight* rule adds up weighted code numbers into a lesion score; a *curved* rule also weighs their squares and products.

> 📈 *Rebuild error at 8 numbers: {a8.later:.2f}, PCA {p8.later:.2f}*

<sub>P1 · predict · `08_dimensionality_reduction/04_neural/01_autoencoders_vaes_for_reduction.ipynb`</sub>

### Feature Selection — Filter, Wrapper & Embedded

Picture packing a response bag with limited room. The bag is the *panel*: the set of tests a clinic will use. It exists to feed a *risk score*: one number per patient, worked out from their readings on the panel, higher for those more likely to be ill. There are three ways to choose what goes in.

A *filter* rates every item by itself, on the table. It is quick, but it has two blind spots. Two identical torches both get top marks, although the second adds nothing. And a battery, useless by itself, gets no marks, although it makes the torch work. For a medical test, the rating is how strongly its readings go with the disease: *correlation* (0 for no straight-line link, 1 for a perfect one) or *mutual information*, the average amount of doubt about the disease that a reading removes, counted in *bits* (one bit settles a fifty-fifty question). Correlation misses a test that goes wrong in both directions, too high and too low; mutual information can see it.

A *wrapper* packs a bag and runs a drill. The drill is a try-out on past patients: work out a risk score from some of them, using only the tests in the bag, then see how well it puts the ill above the well among others who were held back. The wrapper starts with an empty bag, adds the test that improves the drill most, and repeats. The second torch now waits and the battery gets its turn. But a drill with few patients can favour the wrong test by luck, and the best drill result tends to look better than the bag really is.

An *embedded* method chooses while the risk score is being worked out: each test is charged for the weight the score gives it, and only tests that earn their charge go in.

*Shadow features* answer a different question: is this test better than a dud? Each test's results are shuffled among the patients, so the shuffled copy cannot know who is ill. Real tests and shuffled copies are rated side by side, and a real test is kept only if it keeps beating the best shuffled copy.

Drills and finished panels are both marked by the *AUC*: the chance that the risk score puts a randomly chosen ill patient above a randomly chosen well one (0.5 is guessing, 1 is perfect).

> 📈 *(central figure)*

<sub>P1 · predict · `08_dimensionality_reduction/05_feature_selection/01_feature_selection_filter_wrapper_embedded.ipynb`</sub>

## 09 — Association Rules

### Apriori — Support, Confidence, Lift & Itemsets

_(plain paragraph not yet written — teach-back pending)_

> 📈 *High-confidence rules with lift near 1 pointed at what most patients already had:\n*

<sub>P2 · explain · `09_association_rules/01_apriori/01_apriori_support_confidence_lift_itemsets.ipynb`</sub>

### FP-Tree & Vertical Formats

Which medicines turn up together? The slow way is to propose a combination, go through everybody's notes to count it, and repeat. Here are two ways that go through the notes once or twice and then put them away.

*The tree (FP-tree).* Think of bus routes from one depot. Write every patient's medicines in the same order, commonest first, and treat each list as a route. Patients whose lists open the same way share that stretch of road, with a tally of how many passed along it. To see what goes with ibuprofen, visit every ibuprofen stop and look back along the road to the depot. When many patients share routes the map is small. When everybody's route is their own, it saves nothing. The map keeps tallies, not names.

*Lists of patients (tidsets).* For each medicine, keep a list of the patients on it. Who takes both of two medicines? Whoever is on both lists. For three, check a third list. You finish with names to call, not only a number.

You choose how common a combination must be to count as common. Set the bar too high and you miss a rare one that matters; too low and the list is too long to read. All three ways give exactly the same list for the same bar. The new ones are other routes to one answer: they do not make it truer, and none of them says that a combination does harm.

> 📈 *(central figure)*

<sub>P2 · decide · `09_association_rules/02_fp_eclat/01_fp_tree_vertical_formats.ipynb`</sub>

### Conviction, Leverage & Zhang

A *rule* here is a sentence about a group: "patients on these medicines have an adverse event". A search returns thousands of them. To choose which to read first, you give each rule a score and sort by it. There are five common scores.

Picture a camp where some soldiers fall ill, and you have time to inspect only a few groups. A group might be a platoon, or just the members of that platoon who wear glasses.

- *Confidence*: what share of this group fell ill?
- *Lift*: that share divided by the whole camp's share. 1 means no different from the camp; 2 means twice as many.
- *Conviction*: how much rarer than usual is it to find somebody in this group who stayed well? If the whole group fell ill, nobody stayed well, and the score is infinite.
- *Zhang's metric*: compare the group with everybody *outside* it. Take the gap between the two shares and divide by the larger. 0 means no difference, 1 means nobody outside fell ill, −1 means nobody inside did.
- *Leverage*: how many more in this group fell ill than the camp's usual share would give, counted as a share of the whole camp? This one counts people, so a big group with a middling problem can beat a small group with a severe one.

The first three all ask how ill the group is, in different units. For one illness they always sort the groups the same way, so three high scores are one opinion, not three. They also ignore how many people are in the group. If the whole platoon fell ill, so did its members who wear glasses, and the two tie. Zhang's metric and leverage put the whole platoon ahead of the piece.

No score says that the medicines did the harm. The group may share something else.

> 📈 *Confidence, lift and conviction gave one order; Zhang and leverage each moved ssri+mirtazapine up the list*

<sub>P2 · decide · `09_association_rules/03_metrics_sequential/01_conviction_leverage_zhang.ipynb`</sub>

### GSP & PrefixSpan

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P2 · decide · `09_association_rules/03_metrics_sequential/02_gsp_prefixspan.ipynb`</sub>

## 10 — Anomaly Detection

### Random Partitioning & Scoring

A *reading* here is one patient's five vital signs (heart rate, breathing rate, oxygen level, blood pressure, temperature) at one hour. Picture 256 soldiers on parade, each standing for one reading. A sergeant picks one *item* at random (say, heart rate) and calls a random cut-off somewhere between the lowest and the highest on parade: everyone above it steps right. The sergeant does the same within each smaller group, for at most 8 calls. A soldier with a heart rate of 140 among ordinary ones soon stands alone; an ordinary one stays in a crowd for many calls. The number of calls it takes is the *path length* (a soldier still in a group at the end is given the extra calls such a group would typically need). An *isolation forest* repeats the parade 100 times with different soldiers and averages. Its *score* is near 1 for a reading singled out in few calls, 0.5 for one that took the typical number, and lower for one deep in the crowd. Nobody tells it which readings are faulty, and the past readings it learns from include faulty ones.

Readings with the highest scores are *held*: set aside for a person to check. *Contamination* is a number the analyst sets: the share of past readings that should count as odd. It decides only where the line is drawn.

The catch is that the sergeant picks the item at random. A reading that is wildly odd on one item out of ten is missed every time another item is called. A reading that is odd on many items is picked out by any of them, and one is usually called. So the score says "odd overall", not "broken".

A reading is *faulty* if a number in it is wrong. Two checks of the result are used throughout. *Sensitivity* is the share of faulty readings that were held. *Specificity* is the share of genuine readings let through.

> 📈 *(central figure)*

<sub>P4 · predict · `10_anomaly_detection/01_isolation/01_random_partitioning_scoring.ipynb`</sub>

### LOF

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Same neighbours, two scores: LOF flagged more of the hidden illness and fewer ordinary frail patients than distance did*

<sub>P1 · predict · `10_anomaly_detection/02_density_based/01_lof.ipynb`</sub>

### One-Class SVM & Elliptic Envelope

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `10_anomaly_detection/02_density_based/02_one_class_svm_elliptic_envelope.ipynb`</sub>

### Fast Statistical Outlier Scores — Z-Score, IQR, Grubbs, HBOS, COPOD & ECOD

An *outlier* is a reading unlike the rest. Picture a nurse reading down an observation chart, one number at a time, asking of each: how often do we see one like this? All six methods ask that, and differ in how they answer.

- **Z-score.** How far is the number from the average of past patients, counted in typical distances (the *standard deviation*, SD)?
- **IQR.** Line up the past numbers and mark the middle half; its width is the *interquartile range*. How many of those widths outside the middle half is this number?
- **Grubbs' test.** In this one round of patients, is the furthest one too far out for a group of this size? The furthest of a thousand is further out than the furthest of ten, so the line moves out as the group grows.
- **HBOS.** Draw a bar chart of past numbers. How short is the bar this one lands in?
- **COPOD and ECOD.** What share of past numbers were this low, or this high? The smaller the share, the bigger the *surprise*. Add up the surprises of the five vital signs.

Each answer takes a few sums per patient. But this nurse never asks whether two numbers fit together, or whether the screen has shown the same number for hours. And odd is not the same as ill: it means rare among the patients we learnt from.

> 📈 *(central figure)*

<sub>P4 · predict · `10_anomaly_detection/03_fast_methods/01_fast_statistical_outlier_scores_z_score_iqr_grubbs_hbos_copod_ecod.ipynb`</sub>

### Autoencoder Reconstruction Error

Two nurses play a game. The first looks at the last 12 hours of a patient's chart and may pass on only five numbers. The second, who has not seen the chart, redraws it from those five. They practise on the charts of patients who stayed well, over and over, until the copies are close.

Then they are given a new patient. If the chart looks like the ones they practised on, the copy is close. If the patient has begun to get worse, the newest hour on the copy does not match the newest hour on the chart. The size of that mismatch is the score, the *reconstruction error*. Choose a *line*: above it, the patient is flagged.

An *autoencoder* is this game played by a computer. The two nurses are the two halves of a *network* (a long list of adjustable sums), the *encoder* and the *decoder*; the five numbers are the *code*; the practice charts are the *past ward*.

The score says "I have not practised this", not "this patient is ill". A broken monitor is redrawn badly too. And if ill patients were among the practice charts, illness may be redrawn well, and then nothing is flagged.

> 📈 *One patient: the network missed the heart rate by {miss[-11, 0]:.0f} beats on average\nin the 12 hours before deterioration, by {miss[7, 18]:.0f} in hours 7 to 18 of it*

<sub>P4 · predict · `10_anomaly_detection/04_learned/01_autoencoder_reconstruction_error.ipynb`</sub>

### SUOD & Method Comparison

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Past ward: {p}. Readings flagged, five vitals worsening:\nteam {v.loc[TEAM, ILL[0]]:.2f}, HBOS alone {v.loc[*

<sub>P5 · predict · `10_anomaly_detection/04_learned/02_suod_method_comparison.ipynb`</sub>

## 15 — Neural Network Foundations

### Perceptron to MLP — Hidden Layers & Universal Approximation

Picture a triage desk with a points score: a point for each raised marker, refer above a set total. That works when every raised marker makes the condition likelier. It cannot work here, where one raised marker means yes and two mean no. A score that only climbs cannot say no, then yes, then no.

A *neuron* is that kind of clerk. It weighs each marker, adds them up and answers with a number between 0 (no) and 1 (yes). Alone, it can only split patients with one straight line across a chart of the two markers.

A *neural network* puts a row of clerks between the markers and the decision. One might ask "is marker 1 raised but not marker 2?", another the reverse. The senior at the end never sees the markers, only the clerks' answers, and says yes if either clerk does. The row in the middle is the *hidden layer*.

Nobody tells the clerks what to ask. They start with random opinions. We show them past patients whose diagnosis is known, and each clerk then changes their weights a little, according to their share of the blame for the mistakes. This is repeated many times. The clerks must start with different opinions: two who start the same get the same blame, stay copies of each other, and count as one.

More clerks can draw more complicated patterns. Take any pattern without sudden jumps, over a fixed range of marker values: some large enough team comes as close to it as you like. That promises only that such a team exists. It does not promise that training will find it, or that your past patients are enough to teach it.

> 📈 *400 patients, 1,000 sweeps: {T2.error[400, 2]:.3f} with two\nneurons, {T2.error[400, 8]:.3f} with eight*

<sub>P1 · predict · `15_neural_foundations/01_neurons/01_perceptron_to_mlp_hidden_layers_universal_approximation.ipynb`</sub>

### Chain Rule on a Computational Graph

A network turns a patient's two marker readings into a chance of the condition through a chain of small steps. A hidden *neuron* weighs each marker, adds them up and squeezes the total into a number between 0 and 1; the output neuron does the same with the hidden neurons' answers. *Training* nudges every weight so that the network is less wrong about past patients. For that it needs, for each weight, a *slope*: if this weight goes up a little, how much does the error go up or down?

Think of a referral chain: GP letter, registrar, consultant, decision. Each person knows only how strongly their own view moves when the note they were handed moves: the consultant's view moves four times as much as the registrar's note, say. To find how much the decision hangs on one line of the GP's letter, start at the decision and walk back, multiplying those strengths as you go; where a note went to two people, add the two routes. That is the *chain rule*. The chain drawn as boxes and arrows is a *computational graph*, and walking it back once, from the error to every weight at the same time, is *back-propagation*.

The slopes can come from formulas someone derived on paper and typed in (*the hand formulas*), or the computer can record every box as it calculates and walk them back by itself (*automatic differentiation*, or *autograd*). If both are right, they agree. A third check uses no chain rule at all: nudge one weight up and down and watch the error (*finite differences*). It is slow, one weight at a time, but independent of the other two.

Because the chain rule multiplies, long chains shrink. Each squeeze passes back at most a quarter of the slope it receives; only large weights can make up for it. In a *deep* network, one with many hidden layers, the slopes reaching the first layers can become too small to move them: the *vanishing gradient*.

> 📈 *(central figure)*

<sub>P1 · predict · `15_neural_foundations/02_backprop/01_chain_rule_on_a_computational_graph.ipynb`</sub>

### Optimisers & Learning-Rate Schedules

The model has two dials. The *weight* sets how fast a patient's chance climbs as the reading rises; the *intercept* slides the whole curve along, so that it crosses one half at a different reading. The model *flags* a patient when the chance is above one half. Every pair of dial settings can be scored for how wrong it is on the past patients: the *loss*, which punishes a confident wrong chance far more than a hesitant one. Score every pair and draw the result as a contour map, like the height lines on a walking map: that is the *loss surface*, and the best pair sits at the bottom of its one valley.

Training is navigation in fog. You cannot see the valley floor, only the slope under your boots (the *gradient*). *Gradient descent* steps straight downhill, and the stride length is the *learning rate*: too short and you crawl, too long and you overshoot the floor and climb the far side. *Momentum* is a loaded sledge: it keeps nine-tenths of its last movement, so it gathers speed down a long gentle valley but swings past the floor. *Adam* sets each dial's stride by how steep that dial's own slope has recently been, so both dials move at about the same pace.

The map's shape depends on the units. In lab units the readings sit around 40, so turning the weight dial also moves the reading at which the chance crosses one half, a long way: the two dials fight, and the valley becomes a long, narrow gorge running at a slant. Subtracting the average reading (*centring*) and dividing by the readings' spread (*scaling*; both together, *standardising*) turns the gorge into a near-round bowl. The *condition number* κ says how many times more sharply the valley curves across than along; 1 is a round bowl. The best model is the same on every version of the map, only the walk changes.

When each step looks at only a handful of past patients (a *minibatch*), the slope underfoot is a noisy guess, and with a fixed stride the walk never stops jittering near the floor: how high it hovers grows with the stride and with the *noise*, how much the handful's slope varies from draw to draw (roughly stride × noise / 4). A *learning-rate schedule* shortens the stride as training goes on: in *steps* (cut to a tenth at set points), along a *cosine* curve (smoothly down to nothing), with or without a *warmup* (short strides first, lengthening to the peak). *Sensitivity* is the share of patients with the condition who are flagged; *specificity* the share without it who are not.

> 📈 *(central figure)*

<sub>P1 · predict · `15_neural_foundations/03_training/01_optimisers_learning_rate_schedules.ipynb`</sub>

### Regularisation — Dropout, BatchNorm, Weight Decay

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `15_neural_foundations/03_training/03_regularisation_dropout_batchnorm_weight_decay.ipynb`</sub>

### Weight Initialisation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `15_neural_foundations/03_training/04_weight_initialisation.ipynb`</sub>

### Loss Functions

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `15_neural_foundations/03_training/05_loss_functions.ipynb`</sub>

## 16 — Convolutional Neural Networks

### Convolution, Pooling & a First CNN

A *patch* is a small square photograph of tissue, 16 by 16 pixels. Picture a smaller square card with nine numbers on it, three by three: a *stencil*. Lay it on the top-left corner of the patch, multiply each pixel's brightness by the number above it, and add the nine products. That total is one pixel of a new map. Slide the card one pixel along and repeat until it has visited every position. Doing this is a *convolution*. Where the patch looks like the stencil the total is large, so the map shows where the stencil's pattern is. A card whose nine numbers are equal gives the local average brightness. A card that is negative on the left and positive on the right gives the change from left to right: an *edge detector*. A *centre-surround* card, positive in the middle and negative around it, gives how much brighter a point is than its neighbours. Both cards' numbers add up to zero, so neither says anything about how bright a place is overall.

Next, any negative total is set to 0 (*ReLU*). Then each 2 × 2 block of the map is replaced by its largest value (*max-pooling*), as a section commander reports "contact somewhere in this grid square" without the exact metre. Each map is then averaged into one number. A last unit, the *output neuron*, weighs those numbers and adds them into a score, the *logit*, then turns the score into a chance between 0 and 1 that the patch holds a lesion. A patch is flagged when its chance passes a *cut-off*, the *line*: 0.5 unless chosen otherwise. Stencils, weights and all, this is a *convolutional neural network* (CNN). Its stencils can be designed by hand, but are usually *learnt*: shown labelled patches, every number is nudged to shrink the *loss*, a fine for every wrong or hesitant answer, and one pass through the patches is an *epoch*. Some labelled patches are *held back* from training; the epoch kept is the one with the lowest loss on them.

The same card is used at every position, so a pattern it has learnt to answer is answered wherever in the patch it appears. A *dense* network instead gives each unit its own weight for every pixel of the patch. *Augmentation* shows each training patch mirrored or turned at random, as if there were more patches. Add up the maps before the averaging, each weighted as the output neuron weighs it, enlarge the sum to the patch, and you have a *class activation map*: a heatmap of which parts of the patch pushed the score up or down. CheXNet, a published network that reads chest X-rays for pneumonia, made its heatmaps this way.

To judge the chances: *sensitivity* is the share of lesion patches flagged, *specificity* the share of clear patches not flagged. *AUC* is the chance that a random lesion patch scores above a random clear one: 0.5 is guessing, 1 is perfect. The experiments repeat everything at 10 clinics, each with its own 20 patches to learn from and 100 held back, all read on the same 10,000 later patches; *SE* (standard error) is how far a mean over the clinics would be expected to move if the clinics were drawn again.

> 📈 *flatness {flat(S[j][None])[0]:.2f}*

<sub>P1 · predict · `16_cnns/01_fundamentals/01_convolution_pooling_a_first_cnn.ipynb`</sub>

### Classic CNN Architectures — LeNet to EfficientNet

A *patch* is a small square photograph of tissue, 16 by 16 pixels. A *convolutional neural network* (CNN) reads it with *stencils*: small squares of numbers, here mostly 3 by 3, laid on every position of the patch in turn. At each position the pixels under the stencil are multiplied by its numbers and added up; laying a stencil this way is a *convolution*, and the totals make a new picture, a *map*, bright where the patch looks like the stencil; each value of a map is one *unit*'s answer. Negative totals become zero (*ReLU*), each map is averaged into one number, and an *output neuron* weighs those numbers into a chance between 0 and 1 that the patch holds a lesion. The first layer is the *stem*. The numbers are *learnt*: shown labelled patches, each is nudged to shrink the *log loss*, a fine that is largest for confident wrong answers; a network that always says "even chance" scores 0.693, a coin's loss. A number's *slope* is how much the loss changes when it is nudged, and training moves each number against its slope, so a number whose slope is 0 cannot learn. One pass through the patches is an *epoch*.

The classic architectures differ in how they stack these layers. A first-layer unit sees only the 3 × 3 pixels under its stencil; a second-layer unit sees 3 × 3 first-layer units, so 5 × 5 pixels. How far across the patch one unit can see is its *receptive field*, like a section commander whose picture widens with each relay of reports from the posts in front. LeNet widened it by *pooling*, shrinking each 2 × 2 block of a map to one value (LeNet averaged the four; the pooled network here keeps the largest), AlexNet by big stencils, VGG by stacking many 3 × 3 ones. Deep stacks proved hard to train: past some depth a stack ended training with a higher log loss on the very patches it learnt from than a shallower one did, which is called *degradation*. ResNet's answer was *skips*: each pair of layers adds what came in to what it passes on, so a pair that has learnt nothing hands the patch on instead of wiping it out. ResNet also rescaled each layer's output while training (*batch normalisation*); the stacks here leave that out. EfficientNet grew depth, width (stencils per layer, or *channels*) and image size together. Esteva's skin-cancer network was *transferred*: its stencils were first learnt on over a million everyday photographs, then every number was trained again on skin images.

To judge a network: *sensitivity* is the share of lesion patches it flags, *specificity* the share of clear patches it leaves alone. Moving the flagging line trades one for the other. Here the line is set so that 1 clear patch in 100 is flagged (specificity 0.99), and we count the lesions it still misses. *AUC* is the chance that a random lesion patch scores above a random clear one: 0.5 is guessing, 1 is perfect. Most comparisons are repeated at 5 *clinics*, each with its own labelled patches and 200 held back to choose which epoch to keep, and every network is scored on the same 10,000 later patches. *SE* (standard error) is how far a mean over the clinics would be expected to move if the clinics were drawn again.

> 📈 *At specificity 0.99, units seeing 1 or 3 pixels missed {T1.loc[*

<sub>P1 · predict · `16_cnns/02_classic/01_classic_cnn_architectures_lenet_to_efficientnet.ipynb`</sub>

### U-Net Segmentation

A *patch* is a small square photograph of tissue, 16 by 16 pixels. *Segmentation* labels every pixel of it, lesion or not; the pixels labelled lesion make the drawn *outline*. A *U-Net* does it in two halves, like a ward round that first walks the whole ward for a summary and then goes back bed by bed. The first half, the *encoder*, reads the patch with *stencils*: small 3 × 3 squares of numbers laid on every position in turn, the pixels under each multiplied by its numbers and added up (a *convolution*), negative totals set to zero. Then it *pools*: each 2 × 2 block of the result shrinks to its largest value, so the map's sides halve. Pooled twice, the 16 × 16 patch becomes a 4 × 4 map, the *bottleneck*, each of whose values stands for a 4 × 4 block of pixels. The second half, the *decoder*, climbs back, doubling the map at each step (an *up-convolution* spreads each value over a 2 × 2 block). A *skip* hands the encoder's map at each size straight across to the decoder at the same size, as a section commander's sketch of the ground might travel with the summary report: the report says where to look, the sketch where the edge is. Last, every pixel gets a chance of being lesion, and pixels above a *line*, here 0.5, are drawn.

To score an outline: *Dice* is twice the pixels that both the drawn and the true outline call lesion, divided by the pixels each calls lesion, added together; 1 is a perfect match, 0 nothing in common. Pixel *sensitivity* is the share of lesion pixels drawn, pixel *specificity* the share of clear pixels left undrawn. The *band* is the pixels just inside and just outside the true edge. A clear patch with any pixel drawn is a *false alarm*.

The stencils' numbers are *learnt*: shown outlined patches, each number is nudged to shrink a fine. The *log loss* fines every pixel by how confidently it was wrong. When only about 1 pixel in 24 is lesion, a network can keep the average fine low while saying "clear" almost everywhere: that is the *imbalance* problem. Two common remedies: *weighting* multiplies the fine on lesion pixels, here by the ratio of clear to lesion pixels; *soft Dice* puts the chances in place of drawn pixels and fines one minus their Dice, so drawing nothing earns nearly the worst fine. One pass through the training patches is an *epoch*. Most results are repeated at 5 *clinics*, each training on its own 300 outlined patches and holding back 200 to choose which epoch to keep; every network is scored on the same 4,000 later patches. *SE* (standard error) is how far a mean over the clinics would be expected to move if the clinics were drawn again.

> 📈 *in the band (circles, solid)\nand away from it (squares, dashed)*

<sub>P1 · predict · `16_cnns/03_tasks/01_u_net_segmentation.ipynb`</sub>

### Object Detection — YOLO, R-CNN family, FPN

_(plain paragraph not yet written — teach-back pending)_

> 📈 *AP50 against the NMS line*

<sub>P1 · predict · `16_cnns/03_tasks/02_object_detection_yolo_r_cnn_family_fpn.ipynb`</sub>

### ConvNeXt

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Lesions missed at specificity 0.99, each fit at the Adam step its held-back loss chose: {T1.loc[(400, RN[0]), *

<sub>P1 · predict · `16_cnns/03_tasks/03_convnext.ipynb`</sub>

## 22 — Time Series & Forecasting

### Moving Averages & Exponential Smoothing

Ask a ward clerk how many patients usually come in a day and she will not simply quote yesterday. She has a running idea of a normal day, and each new day nudges it. The methods here are ways of keeping that idea.

A *simple moving average* (SMA) is the plain average of the last few days. A *weighted* one (WMA) listens most to the newest day and less to each day before. A *fading* one (EMA, its usual name is *exponential*) moves a fixed share of the way towards each new day, so old days fade but never quite vanish.

All three make the same bargain. Average many days and the lucky and unlucky ones mostly cancel, but much of what you hold is old news, and you are late to notice winter. That lateness is called *lag*. Average few days and you are up to date, but you jump at every busy day, which may be no more than chance.

*Holt-Winters* keeps several running ideas at once: what a normal day looks like now, whether that is creeping up or down (the *slope*), and how each day of the week compares with a normal day (the *weekday factor*). After each day it nudges them all. Set up for a week, as here, it has no place to remember the time of year: it meets every winter as news.

No forecast can be exact. Even if you knew the true average for tomorrow, a few more or a few fewer would come, by luck. The typical size of that luck is the *floor*. Over many days no method can be expected to beat it, so each miss is shown beside it.

> 📈 *{n / T:.1f} a day: least miss SMA {tot[n][*

<sub>P4 · predict · `22_time_series/01_smoothing/01_moving_averages_exponential_smoothing.ipynb`</sub>

### ARIMA Family — ACF/PACF, SARIMAX & VAR

Each evening a bed manager asks: given the last few days, how many patients will come tomorrow? *ARIMA* is a careful way of answering. It has three habits, and its *order*, written (p, d, q), says how much of each it uses.

- *Lean on recent days* (p). If today was busier than usual, expect a little more than usual tomorrow.
- *Work with changes* (d). Forecast the change from one day to the next, not the count, so that a drifting level matters less. This is called *differencing*.
- *Learn from misses* (q). If today's forecast was too low, raise the next one by a fixed share of the miss.

A *seasonal* ARIMA has the same habits a week apart: last Monday helps with this Monday. An *exogenous* column is outside information, such as the calendar; it helps only if you have it when you make the forecast. A *VAR* (vector autoregression) forecasts several daily counts together, each from the recent past of them all.

Two pictures help to choose the order. The *autocorrelation*, or ACF, says how alike days are that sit one day, two days or a week apart: near 1 if busy goes with busy, near 0 if there is no link. The *partial* autocorrelation, or PACF, removes what was only passed along by the days in between. Then a score called *AIC* sets how well each order fits against how many numbers it had to learn. Lower is better.

There is a catch. Mondays look alike, and so do January days, but one Monday does not cause the next. The pictures cannot tell that apart from real memory, where a busy day truly carries over. If the likeness comes from the calendar, the chosen order is a stand-in for the calendar.

> 📈 *(central figure)*

<sub>P4 · predict · `22_time_series/02_arima/01_arima_family_acf_pacf_sarimax_var.ipynb`</sub>

### Prophet, TBATS & Theta

Ask a bed manager why a Monday in January will be busy and she gives three reasons: it is a Monday, it is winter, and numbers have been creeping up. The methods here do the same. They split the past into parts, then add the parts up again for the days to come. The splitting is called *decomposition*, and a part that repeats is called a *season*, whether it lasts a week or a year.

*Prophet* lays a ruler along the record for the slow drift. The ruler may bend on a few set days, called *changepoints*. One setting, the *prior* on bends, says how easily it bends: near 0 it stays one straight ruler; large, it bends for many a wobble. On top go two smooth repeating shapes, one for the week and one for the year. To forecast, it carries the last piece of the ruler straight on, for as long as you ask, and adds the shapes.

*TBATS* keeps running ideas instead: what a normal day is now, and one hand going round a clock face for the week and another for the year. Each day's miss nudges them all. Our small version leaves out several parts of the real one, so we call it *TBATS-type*.

*Theta* starts from "as lately", an average in which old days fade. From there it leans the way a straight line through the whole record points, at half that line's slope. It adds a small catch-up, since such an average runs behind a steady climb. The weekday pattern is taken out first and put back at the end.

A redesigned service does not drift. It *steps*, overnight. A ruler has no steps, only bends. What that mismatch costs is the main question here.

No forecast can foresee luck. Even if you knew the true average for a day, a few more or a few fewer would come. The typical size of that luck is the *floor*.

> 📈 *{size(k[0])}, {k[1]}: a year ahead, {FAR[k][0.001].mean():.1f} stiffest,\n{FAR[k][0.05].mean():.1f} at the default 0.05, {FAR[k][5].mean():.1f} loosest*

<sub>P4 · predict · `22_time_series/03_decomposition/01_prophet_tbats_theta.ipynb`</sub>

### Deep Forecasting — DeepAR, N-BEATS, TFT, PatchTST & Foundation Models

_(plain paragraph not yet written — teach-back pending)_

> 📈 *{m}: over all draws {COV[m].mean():.2f} of days fell inside, meant to be 0.80*

<sub>P4 · predict · `22_time_series/04_deep/01_deep_forecasting_deepar_n_beats_tft_patchtst_foundation_models.ipynb`</sub>

### DTW, Matrix Profile & Changepoints

Four tools, one chart of hourly heart rates.

- **Dynamic time warping (DTW)** compares two patients' charts the way you would compare two people walking the same route at different speeds. It lets one chart run a little ahead of or behind the other, so a climb that began an hour earlier in one patient can still be paired with the same climb in the other. The *band* is how many hours either way a pairing may slip; with no slip allowed it is *plain distance*, hour against hour.
- **The matrix profile** slides a window of a few hours along one patient's chart and asks, for each window, how far it is from its most similar window anywhere else in the same chart. Each window is first moved to average zero and stretched to a standard size, so only its *shape* counts. A shape that recurs is a *motif*; a shape with no look-alike is a *discord*, a candidate oddity, like one page of handwriting that matches nothing else in the notebook.
- **PELT** works on a *finished* chart, after the stay. It cuts the chart into pieces, each described by one flat level (or one straight line), and charges a fixed price, the *penalty*, for every cut. It cuts only where the better fit is worth the price. It answers "when did it change?" with hindsight.
- **BOCPD** (Bayesian online changepoint detection) reads the chart hour by hour, as a nurse does on a round. After each reading it updates its belief about how long ago the present stretch began. A reading that fits the old level keeps "nothing has changed" likely; one that does not moves the belief towards "it changed just now". The *hazard* is the small chance it allows, each hour, of a change. Because it uses only readings so far, it can raise an alarm while the patient is on the ward.
- The plain rival is a **running sum (CUSUM)**: add how far each reading sits above the patient's usual, less a small *allowance*, never letting the total fall below zero, and ring when it passes a line.

*Sensitivity* is the share of deteriorating patients a rule catches; *specificity* the share of never-ill patients it leaves alone. A *false alarm* is a ring for a patient who never deteriorates.

> 📈 *(central figure)*

<sub>P4 · predict · `22_time_series/05_analysis/01_dtw_matrix_profile_changepoints.ipynb`</sub>

## 11 — Density Estimation

### Kernel Density Estimation — Bandwidth, Kernels & Multivariate

A **reference range** is the span of readings that holds the middle 95% of healthy people; a reading outside it is unusual for a healthy person, a reason to look again rather than a diagnosis. To draw one, picture each healthy patient's bm_02 reading as a spadeful of sand tipped onto a ruler. Where readings crowd, the sand piles high; where they are few, it lies thin. The outline of the pile is a **kernel density estimate** (KDE): *density* because its height shows how crowded the readings are at each value, *kernel* for the shape of one spadeful (a bell, a dome that stops dead, or a flat brick). The width of each spadeful is the **bandwidth**. Too narrow, and the pile is a row of spikes that copies these patients' quirks; too wide, and it is a low mound that blurs real shape and, by spreading sand past the outermost readings, tends to push the range outwards. The range is read off the pile: walk along the ruler until 2.5% of the sand lies behind you, then on until 97.5% does.

Two ways to choose the width. **Silverman's rule** is a formula: from how spread out the readings are and how many there are, it gives a width a little narrower than the one that comes closest, on average, to a bell-shaped true curve. **Cross-validation** works by trial: hide one patient, build the pile from everyone else and see how high it stands at the hidden reading; do this for every patient and keep the width under which the hidden readings stand highest overall, where one reading left with almost no sand counts heavily against a width.

These patients are simulated, so the true curve is known. The **integrated squared error** (ISE) adds up the squared gaps between the estimated curve and the true one along the ruler. A clinic cannot know that; it can count how many new healthy patients fall outside the range, which should be one in twenty.

To let the range move with age, tip the sand onto a map instead, age across and reading up. The pile becomes a ridge, and its **contours** (lines of equal height, as on a walker's map) ring the crowded middle. A contour is not a range for an age; for that, slice the ridge at one age and walk along the slice to its 2.5% and 97.5% points. Where few patients of that age were seen, the slice rests on little sand and its range is less sure.

> 📈 *(central figure)*

<sub>P1 · predict · `11_density_estimation/01_kde/01_kernel_density_estimation_bandwidth_kernels_multivariate.ipynb`</sub>

### GMM as Density & Normalising Flows

Picture each patient as a dot on a chart, placed by two lab values. A *density* is a smooth map of the crowd of dots: high where many patients sit, low where few do. Its height at a new patient's dot says how typical that pair of values is, the job a reference range does for a single value.

A *Gaussian mixture* (GMM) draws the map as a few bell-shaped hills added together. Each hill is a *Gaussian*: a bell with a centre, a spread and a tilt, weighted by its share of the patients. Think of tipping out a few heaps of sand.

A *normalising flow* starts from one hill and reshapes the ground under it, like stretching and sliding a rubber sheet. Each *coupling step* holds one value still and uses it to decide how far to stretch and shift the other. Where the sheet is stretched the sand is spread thinner, so the height drops by the same factor; the flow counts every stretch, which is how it knows the height exactly. The sheet can bend and squeeze but never tear. It can still pile the sand into separate peaks, but the patch that held the middle of the first hill stays in one piece wherever it is moved: if that patch covers two separate crowds, a strip of it runs between them, and the flow can thin the sand on that strip only by stretching it hard. Sand left on the strip is a bridge between the crowds.

To score a map, take new patients it never saw (*held-out* patients), read its height at each, take the logarithm (the *log density*, which turns tiny heights into large negative numbers) and average: the *held-out log-likelihood*. Higher is better. A score on the patients the map was drawn from flatters it, because the map can bend to their quirks. We made these data, so the true map is known; on average no map can beat it, and each model is reported as its gap below the truth on the same patients.

> 📈 *(central figure)*

<sub>P1 · predict · `11_density_estimation/02_parametric_flows/01_gmm_as_density_normalising_flows.ipynb`</sub>

## 12 — Topic Modelling & Text

### Topic Models — LSA, LDA & NMF

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Median coherence peaked at k = {KM[*

<sub>P1 · predict · `12_text_topics/01_topic_models/01_topic_models_lsa_lda_nmf.ipynb`</sub>

### Word Embeddings — Word2Vec, GloVe & FastText

A new nurse who has never met the word "wheeze" can still guess it belongs with chest complaints: in handovers it keeps turning up beside "cough", "fever" and "sputum". A word embedding makes that guess with numbers. Each word gets a *vector*, a list of numbers (here 20) that works like a grid reference on a map, and training tends to put words that keep the same company near each other. Nearness is measured by *cosine similarity*: picture each word as an arrow from the centre of the map to its grid reference; cosine is 1 when two arrows point the same way and 0 when they are at right angles (unrelated). The *window* sets how far the company stretches: the words up to, say, 5 places either side, within one note. **Word2Vec** learns by a guessing game (for each word, is this neighbour a real one from the note, or a word picked at random?), and every guess nudges the numbers. **GloVe** first counts how often each pair of words shares a window, then sets the numbers so that each pair's two vectors, multiplied entry by entry and added up, plus an allowance for how common each word is, match those counts on a log scale, where each doubling of a count adds the same amount; pairs never seen together have no count to match, so where they end up is left to each word's other pairs. **FastText** plays Word2Vec's game but builds each word's vector from the word itself and its overlapping pieces of 3 to 6 letters, so a misspelling it never saw, such as "coughh", is placed by the pieces it shares with "cough": by its letters, not its meaning. To name a complaint, a note becomes the average of its words' vectors, and a *classifier* (a rule fitted to notes whose complaint is known) reads that average. An *analogy* question, "sore is to throat as runny is to ?", asks whether the step from one word to its partner points the same way across pairs. The map is not unique: training from a different starting point can give different distances that match the notes equally well.

> 📈 *Word2Vec, FastText: {mean(*

<sub>P1 · predict · `12_text_topics/02_embeddings/01_word_embeddings_word2vec_glove_fasttext.ipynb`</sub>

## 13 — Graph & Network (Unsupervised)

### PageRank & HITS

Think of referral letters as roads between units, the clinicians and teams that refer patients. PageRank follows one imaginary patient along those roads. At each stop, with chance *d*, the *damping factor* (0.85 unless another value is given), the patient is referred on along one of that unit's referrals, picked at random; otherwise the journey ends and a new patient starts at a unit picked at random. A unit that refers no one would trap the patient, so from there the patient starts again anywhere. Run this for a very long time: a unit's PageRank is the share of all stops made there. A unit ranks high when many units refer to it, or when a few high-ranking units do, and a referral from a unit that refers to many others passes on less than one from a unit that refers to few. HITS gives every unit two scores instead of one. Its *authority* says how much it is referred to by good referrers: the receiving side. The hubs this notebook looks for, the units referrals converge on, are what HITS calls authorities. Its *hub score*, despite the name, says how much it refers to good receivers: the sending side. Each is defined by the other, so HITS starts with equal hub scores, works out the authorities, then the hub scores from those, and goes back and forth until nothing changes. Both methods see only who refers to whom: not what a unit does, how busy it is, or how many patients each referral carried. Both repeat one step until the scores stop moving, so the number of repeats sets how long each refresh of the ranking takes.

> 📈 *Hub recovery fell from {m[0.05]:.3f} at d = 0.05 to {m[0.99]:.3f} at d = 0.99,\nbelow counting referrals received ({mi:.3f}) at every d (20 networks)*

<sub>P4 · explain · `13_graph_unsupervised/01_ranking/01_pagerank_hits.ipynb`</sub>

### DeepWalk, Node2Vec & Graph Autoencoders

Think of the referral book as a map of who sends patients to whom. Each *unit* (a clinic, ward or team) is to be described by a short list of numbers, its *vector*, so that units the network puts close together get similar lists. Software can then compare units, or guess which two units are likely to refer to each other, by comparing their lists. The numbers themselves mean nothing on their own; only how one unit's list compares with another's carries information.

- **DeepWalk** sends a walker round the map. From a unit it steps to one of that unit's partners at random, then to one of theirs, for a fixed number of steps: a *walk*. Many walks from every unit give a long record of which units turn up near which. The vectors are then learnt the way word vectors are learnt from text: each walk is a sentence and each unit a word, and the lists are nudged until they can tell pairs of units that turned up within a few steps of each other (the *window*) from pairs made up at random (*decoys*). Units that keep turning up together end up with lists that point the same way. The *cosine* of two lists is 1 when they point the same way, 0 when they are at right angles.
- **node2vec** is DeepWalk with a memory of the step just taken and two dials. Each possible next unit gets a weight, and the walker picks in proportion to the weights: 1/p for going straight back (p is the *return* dial), 1/q for a unit that the last unit has no link with (q is the *in-out* dial), 1 for the rest. A low q makes that outward weight large and sends walks outwards, like a porter exploring the whole hospital; a high q keeps them circling near where they were, like one checking the wards next door. With both dials at 1 it is DeepWalk.
- A **graph autoencoder** (GAE) learns the lists another way. Each unit starts from nothing but its own name; its numbers are mixed with its partners' twice, and the mixing is trained until the lists *rebuild* the table of links: two units' lists, multiplied entry by entry and added up, should score high for a linked pair and low for the rest.

To judge a predictor, some links are hidden before learning (*held-out links*) and the vectors must pick them out from decoys, pairs of units with no link. The *AUC* is the chance that a held-out link scores above a decoy: 1 is perfect, 0.5 a coin toss. *Sensitivity* is the share of held-out links flagged at a cut-off, *specificity* the share of decoys left unflagged. A unit's *site* is its hospital; a *hub* is an ED or radiology unit, which the generator favours four to one when it picks who receives a referral.

> 📈 *p and q moved the walk pairs within one site from {M2.same.min():.3f} to {M2.same.max():.3f}; over the 25 settings the vectors named sites at {M2.site.min():.3f}–{M2.site.max():.3f}, and at best told hubs apart\n*

<sub>P4 · predict · `13_graph_unsupervised/03_embeddings/01_deepwalk_node2vec_graph_autoencoders.ipynb`</sub>

## 14 — Semi-Supervised Learning

### Self-Training & Co-Training

_(plain paragraph not yet written — teach-back pending)_

> 📈 *AUC with 25 labelled: {g[25][*

<sub>P1 · predict · `14_semi_supervised/01_pseudo_labelling/01_self_training_co_training.ipynb`</sub>

### Label Propagation & Spreading

Stand the patients in a hall so that those with similar blood panels stand close together, and tie a string between every pair, thicker the closer they stand. A consultant has diagnosed some of them. Take a patient with no diagnosis and let them wander from string to string, taking thick strings more often, until they first meet a diagnosed patient. Their score *f* (the *harmonic function*) is the chance that the first diagnosed patient they meet has the condition. Put another way, each undiagnosed patient's f is the average of their neighbours' f, thicker strings counting more, so a diagnosis flows outward along chains of similar patients: *label propagation*. In it the diagnosed are *clamped*, held at 1 (has the condition) or 0 (does not). *Label spreading* clamps softly: a diagnosed patient is pulled back towards their own diagnosis but can be moved by their neighbours, and *α* (alpha), between 0 and 1, sets how much the neighbours count. The *kernel* decides the strings: a *Gaussian* kernel ties everyone, each string fading with distance over a reach *σ* (sigma); a *k-nearest-neighbour* (kNN) graph ties each patient only to the k most similar. The yardstick is the *labelled-only vote*: the same strings, but each patient asks only the diagnosed. f is a chance about where the wanderer ends up, not a chance of disease. Three extras from the paper and its successors: *class mass normalisation* moves the cut-off on f so that the scores' totals match how common the condition is expected to be (*q*, the share with it among the diagnosed); the *entropy rule* picks σ as the width that leaves f most decided, closest to 0 or 1 on average; and under soft clamping a diagnosed patient's own score can drift from their label, so ranking the diagnosed by that drift gives a list of diagnoses the strings disagree with (*doubt*).

The patients are made up by a *generator*, a program that follows fixed, known rules, so each patient's true chance of the condition given their panel, the *generator's posterior*, is known; real data never gives it. A *pool* is one made-up screening programme: 500 patients, 50 of them adjudicated, the other 450 scored. The notebook draws 100 pools, each of new patients. Scores are judged three ways, and the generator's posterior is judged the same way beside them. The *AUC* is the chance that a randomly chosen patient with the condition scores above a randomly chosen patient without it: 0.5 is a coin toss, 1 is perfect. *Sensitivity* is the share of patients with the condition that a cut-off flags; *specificity* is the share without it that the cut-off leaves unflagged. An *SE* (standard error) is how far a mean over the 100 pools would be expected to move if all 100 were drawn again.

> 📈 *Moons: harmonic {MM.harm[0.05]:.3f} against vote {MM.vote[0.05]:.3f} at σ = 0.05*

<sub>P1 · predict · `14_semi_supervised/02_graph_based/01_label_propagation_spreading.ipynb`</sub>

### TSVM, MixMatch & FixMatch

A *patch* is a small square cut from a scan, here 16 × 16 pixels, and a *lesion* is a bright blob in it. A patch is *labelled* when a radiologist has said *lesion* or *clear*, and *unlabelled* when nobody has. Labels cost a consultant's time; unlabelled patches are almost free. All three methods put the unlabelled patches to work, and each brings an assumption about them that it cannot check for itself.

*TSVM.* A *support vector machine* (SVM) gives each patch a score, *f*, and draws the boundary between lesion and clear that leaves the widest empty strip on either side, the *corridor* (or *margin*). Think of laying a road between two villages when you have been shown only two houses: the road may run through the middle of a village. A map with every house on it, named or not, shows where the empty fields are. The *transductive SVM* (TSVM) guesses a label for every unlabelled patch, then moves the corridor towards the empty fields. Whenever a patch guessed clear scores higher than a patch guessed lesion, and both sit inside the corridor or beyond it, it swaps their two guesses and draws the boundary again. It must be told what share of the unlabelled patches are lesions. *C\** sets how much an unlabelled patch left inside the corridor counts against a boundary; C\* = 0 is the plain SVM. The assumption: a gap where few patches lie separates lesions from clear tissue.

*FixMatch and MixMatch* train a *network*: a chain of weighted sums of the pixels whose weights are nudged, step by step, to make fewer mistakes. Its output is a score between 0 and 1, read as *lesion* above 0.5. It is often called a chance, but nothing in training here makes it behave like one: MixMatch ranked patches well yet, every time it was trained, put nearly all of them on the same side of 0.5, though about half hold a lesion (Where it breaks). The networks here are *dense*: every pixel has its own weights, so what one learns about a lesion in one corner does not carry over to the other corners. A *convolutional network* (CNN) instead slides the same small learnt stencils over every position. FixMatch and MixMatch both use *augmentation*: altered copies of a patch that a radiologist would read the same way, here turned or flipped, slid a pixel or two, or made grainier. *FixMatch*: when the network scores a lightly altered copy of an unlabelled patch very near 1 or very near 0 (0.95 or more either way), the call it implies becomes a *pseudo-label*, and the network is trained to give the same answer for a more heavily altered copy. *MixMatch*: average the network's answers over two altered copies, push the average towards the nearer of 0 and 1 (*sharpening*), blend patches and their answers in pairs (*mixup*), and train on the blends; *λ_U* sets how much the unlabelled blends count. The assumption: the answer survives the alteration. *Cutout*, blanking a square of the patch, can cover the lesion, and then it does not.

*Measures.* A *draw* is one simulated clinic: 1,020 new patches, 20 of them (10 lesion, 10 clear) labelled at random. Every model is judged on the same 2,000 later patches. The *AUC* is the chance that a randomly chosen lesion patch scores above a randomly chosen clear one: 0.5 is a coin toss, 1 is perfect. A *cut* turns a score into a call: an SVM score above 0, or a network's score above 0.5, is called *lesion*. *Sensitivity* is the share of lesion patches called lesion; *specificity* is the share of clear patches called clear. An *SE* (standard error) is how far a mean over the draws would be expected to move if the draws were made again. The patches come from a *generator*, a program with fixed rules, so which patches hold a lesion, and each lesion's outline, are known exactly.

> 📈 *Turns and shifts lifted the 20-label network from {A2[*

<sub>P1 · predict · `14_semi_supervised/03_deep/01_tsvm_mixmatch_fixmatch.ipynb`</sub>

### Contrastive Learning — SimCLR, BYOL, MoCo

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Same grain-only copies, clear patches only: twin ranked first\nin {u.top1_clear_g:.3f} untrained, {ts.top1_clear_g:.3f} turns and shifts, {gd.top1_clear_g:.3f} grain alone;\nsame-class AUC {ts.auc_class_g:.3f} turns and shifts, {gd.auc_class_g:.3f} grain alone*

<sub>P1 · predict · `14_semi_supervised/03_deep/02_contrastive_learning_simclr_byol_moco.ipynb`</sub>

## 17 — RNNs & Sequences

### Recurrent Networks — RNN, LSTM, GRU & Bidirectional

Picture a signaller taking down a long message with only a small slate. Each letter arrives, the signaller rubs out part of the slate, writes something new, and waits for the next letter. When the message ends, the decision is made from what is on the slate. A *recurrent network* works like that. Its slate, the *memory*, is a short list of numbers. The same rules for updating it, its *weights*, are used at every character, and at the end the memory is turned into a chance between 0 and 1 that the patient is urgent.

A *plain recurrent network* (RNN) rewrites the whole slate at every letter, so what was written early tends to fade. An *LSTM* (long short-term memory) and a *GRU* (gated recurrent unit) add *gates*: numbers between 0 (shut) and 1 (open). In both, a *keep gate* says how much of the old memory stays; the LSTM also has an *input gate*, which says how much of the new letter goes in. A keep gate at 0.5 halves the memory at every letter; at 0.95 it loses a twentieth. The *keep bias* is a setting that decides how open that gate is before any learning: 0 is half open, 3 is nearly fully open. The first LSTM, of 1997, had no keep gate: it never let the old memory fade.

The network *learns* from notes already labelled urgent or routine. After each handful, every weight is nudged to shrink the mistakes. The *slope* says which way to nudge and how strongly. It is worked out at the end of the note and passed back letter by letter, like blame going down a chain of command. If each step passes on only part of it, almost nothing reaches the early letters, and the network is hardly told what it should have remembered there. This is the *vanishing gradient* (gradient is another word for slope). One pass through all the notes is an *epoch*. Some labelled notes are *held back*, and the version kept is the one that did best on them.

A network can read left to right (*forward*), right to left (*backward*), or be two readers, one each way, whose memories are joined at the end (*bidirectional*).

To judge it: *AUC* is the chance that a random urgent patient scores above a random routine one; 0.5 is guessing, 1 is perfect. These notes are made by a program, so each patient's *true risk* is known, and AUC here is worked out from it. Even the true risk does not reach 1, since two patients with the same risk can turn out differently. *Sensitivity* is the share of urgent patients flagged; *specificity* is the share of routine patients not flagged. Everything is trained at 4 made-up departments, each with its own notes, and scored on the same later notes. *SE* (standard error) is how far an average would be expected to move if it were done again with new departments or, where stated, new later notes.

> 📈 *At the last symptom {SX0[*

<sub>P1 · predict · `17_sequences/01_rnn/01_recurrent_networks_rnn_lstm_gru_bidirectional.ipynb`</sub>

### Bahdanau & Luong Attention

A section commander has to report on a long radio message. One way is to listen to the end and report from memory. The other is to keep a jotting for every word, then go back over the jottings with one question in mind and lean on those that seem to answer it. *Attention* is the second way.

The network first reads the note in both directions and keeps a *memory* for every word: a short list of numbers. That memory is not about the word alone. It also holds something of the words around it, as each jotting would if it were written with the rest of the message in mind. The *question* is the memory at the two ends of the reading. Each word's memory is *marked* for how well it fits the question, and the marks are turned into *shares* that add up to 1. The memories are mixed in those shares, and the mixture, the *context*, is turned into a chance between 0 and 1 that the patient is urgent. The shares, drawn over the words, are the *attention heatmap*.

The two methods differ in how they mark. *Bahdanau's additive* score passes question and memory through a small learned layer. *Luong's dot* score multiplies them number by number and adds up, with nothing extra to learn; his *general* score puts a learned table of weights in between. Nobody tells the network which words matter. It is shown notes labelled urgent or routine, and its rules are nudged until its chances fit the labels. A share therefore says how much a word's memory went into the mixture, not that the word decided the answer.

To judge the chances: *AUC* is the chance that a random urgent patient scores above a random routine one; 0.5 is guessing, 1 is perfect. These notes come from a program, the *generator*, so each patient's *true risk* is known, and AUC is worked out from it. Even the true risk falls short of 1, since two patients with the same risk can turn out differently. *Sensitivity* is the share of urgent patients flagged; *specificity* is the share of routine patients not flagged. Readers are trained at made-up *departments*, each with its own notes, and scored on the same later notes. *SE* (standard error) is how far an average would be expected to move with new departments or, where stated, new later notes.

> 📈 *Department 1, four later notes. Over {K} departments the symptoms got {T[*

<sub>P1 · predict · `17_sequences/02_attention/01_bahdanau_luong_attention.ipynb`</sub>

### TCN & WaveNet

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Same six layers, spaced wider:\nerror {m[0]:.3f} seeing {f[0]} hours, {m[2]:.3f} seeing {f[2]}, {m[3]:.3f} seeing {f[3]} and {m[4]:.3f} seeing {f[4]}*

<sub>P4 · predict · `17_sequences/03_convolutional_sequences/01_tcn_wavenet.ipynb`</sub>

### Neural ODEs

A swallowed tablet has to cross from the gut into the blood and then leave through the kidneys, so the level in the blood climbs for an hour or two and falls for the rest of the day. A *neural ODE* does not try to name the level at each hour. It learns the **rate of change** — how many milligrams per litre an hour the level is rising or falling at this instant — as a rule that reads the level now, how much is still waiting in the gut, and the patient's weight and kidney function. An *ODE*, an ordinary differential equation, is exactly that: a rule for a rate.

A rate on its own is not a prediction. To get a level you put the patient at their starting point — nothing in the blood, the whole dose in the gut — and walk the rule forward in small steps of time, adding up the change as you go. The thing that does the walking is the *solver*, and the *step* is how far it walks before asking the rule again. *Euler* holds the current rate for the whole step, like reading a car's speedometer once a minute and assuming it held. *Runge–Kutta* asks four times inside each step and averages, which follows a bend far better. Because the walk can be stopped anywhere, the model has an answer between the hours as readily as on them — useful when blood samples arrive whenever the phlebotomist did.

The familiar alternative is a stack of layers, one per hour, each adding its own correction. That is the same walk with the crudest step — a straight line held for a whole hour — and a different rule for each hour. It exists only at the hours it was built for; between them you must draw a straight line, and past the last layer it has nothing to say. Which of those two differences actually costs accuracy is Experiment 1. Throughout, accuracy is *RMSE*, the root mean squared error: square the gap between prediction and truth at every hour, average, take the square root. It is in mg/L.

> 📈 *(central figure)*

<sub>P2 · decide · `17_sequences/03_convolutional_sequences/02_neural_odes.ipynb`</sub>

## 18 — Transformers

### Self-Attention — Query, Key, Value, Heads & Positions

_(plain paragraph not yet written — teach-back pending)_

> 📈 *One note and its twin: swap *

<sub>P1 · predict · `18_transformers/01_attention/01_self_attention_query_key_value_heads_positions.ipynb`</sub>

### Swin, DeiT & CLIP

A transformer cuts a scan into small squares, called *tokens*, and lets the squares gather information from one another in rounds, called *blocks*. The three names are three changes to that idea.

**Swin: windows.** Letting every square talk to every other is slow on a large scan. So put the squares in small rooms, and let them talk only inside their room. That is quicker, but a room on the left never learns what a room on the right saw. The cure is to move the walls by half a room every second round, so that neighbours mix and news can travel.

**DeiT: a teacher.** With few labelled scans, a transformer learns slowly. So a second network of another kind, the *teacher*, is trained on them first. The student then learns from two answers for each scan: the doctor's label and the teacher's opinion. This is *distillation*.

**CLIP: scans and reports.** Nobody labels anything. Shuffle a pile of scans and their reports; the network must match them up again. It turns each scan and each report into an arrow, and learns to make partners point the same way. How closely two arrows agree is their *similarity* (the *cosine*: 1 for the same direction, 0 for unrelated, −1 for opposite). To read a new scan, offer it a list of possible reports and take the nearest.

Its "chance" for a report is a share among the reports on that list. If the right one is not there, the shares still add up to 1.

> 📈 *(central figure)*

<sub>P1 · predict · `18_transformers/03_variants/01_swin_deit_clip.ipynb`</sub>

### Mixture of Experts

Picture a clinic with six specialists and a triage desk. The desk reads each arrival, gives every specialist a *share* (a number between 0 and 1, all six adding to 1) and calls only the one with the largest. That one's advice is then scaled by the share, so a hesitant desk passes on quieter advice. The clinic has the knowledge of six on its books, and each patient takes the time of one.

A *mixture of experts* is this clinic inside a *neural network*: a program that turns words into numbers, passes them through layers of simple arithmetic, and adjusts that arithmetic, example by example, until its answers fit past patients. The specialists are small sets of learnt numbers called *experts*. The desk is the *gate*, also learnt. Nobody tells the desk who is the heart specialist: desk and experts start at random and learn together, from nothing but whether each patient turned out to be urgent. "Expert" is a name for a part. It is not a promise about what that part knows.

Two choices matter. The desk may send a **whole note** to one expert, or send **each word** separately. And because a favoured expert gets more practice and may then be favoured more, some clinics add a small fine for crowding, called *balancing*.

> 📈 *(central figure)*

<sub>P1 · predict · `18_transformers/03_variants/02_mixture_of_experts.ipynb`</sub>

### Flash Attention & Efficient Variants

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `18_transformers/03_variants/03_flash_attention_efficient_variants.ipynb`</sub>

### State Space Models — S4, Mamba

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `18_transformers/03_variants/04_state_space_models_s4_mamba.ipynb`</sub>

## 19 — Generative Models

### Autoencoders — AE, VAE, β-VAE & VQ-VAE

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Width 8: error {m1.error[*

<sub>P1 · predict · `19_generative/01_autoencoders/01_autoencoders_ae_vae_β_vae_vq_vae.ipynb`</sub>

### Generative Adversarial Networks — GAN to CycleGAN

A forger and an inspector train together. The forger (the *maker*) turns random numbers into pictures and is never shown a real one. The inspector (the *judge*) sees real and forged pictures mixed and says how likely each is to be real. After each verdict the judge learns to spot forgeries better, and the maker learns which change would have earned a better mark. If all goes well, the judge ends up tossing a coin.

Two things can go wrong. Each player reacts to the other, so the game can go round in circles instead of settling. And the maker is marked on whether each picture is believable, not on whether its pictures cover every kind of patient, so it can win for a while by drawing one good forgery again and again. That is *mode collapse*.

A *Wasserstein* judge gives a score for how far the forgeries are from the real thing, not a yes-or-no verdict. It must be kept from changing its mind too sharply over small differences between pictures. A *CycleGAN* uses two makers as translators between two scanners when no patient was scanned on both: each translation must fool the other scanner's judge, and translating back must return the original.

> 📈 *% of lesions in each place*

<sub>P1 · predict · `19_generative/02_gans/01_generative_adversarial_networks_gan_to_cyclegan.ipynb`</sub>

### Diffusion & Flow Matching — DDPM, DDIM & Score-Based

Bury a photograph in snow, a little more at each stop, until only snow is left. That needs no skill. Now show a trainee thousands of patients' pictures, each under a known depth of snow, and have them guess what lies beneath. Once they guess well at every depth, hand them pure snow. They guess, clear a little, look again, and guess again, until a picture stands there that belongs to no one. That is a *diffusion model*.

In deep snow the best guess is a blur: the average of every patient it could be. Clear it all in one go and you get that blur. Small steps let the guess sharpen as the snow thins.

A *schedule* is the timetable: how deep the snow is at each stop. *DDPM* scatters a little fresh snow after each clearing; *DDIM* does not, and so always turns the same snow into the same picture. *Flow matching* fades picture into snow along a straight line. The *score* is an arrow at every spot on a map of patients, pointing the way the crowd thickens fastest; knowing the best guess is the same as knowing the arrow.

The danger: a trainee who has seen few patients can learn them by heart, and "invent" one of them.

> 📈 *{deg}°: {100 * np.cos(a) ** 2:.0f}% patient*

<sub>P1 · predict · `19_generative/03_diffusion/01_diffusion_flow_matching_ddpm_ddim_score_based.ipynb`</sub>

### Normalising Flows

Draw every past patient as a dot on a rubber sheet: age one way, length of stay the other. The dots make an awkward shape. A *normalising flow* learns to stretch and slide the sheet until the dots make one plain round heap, thickest in the middle: the *standard bell*.

It does this in *coupling steps*. In each step you hold some readings still and move the others, and the readings held still decide how far. For a severe patient, slide the stay a long way; for a mild one, a little. Because the held readings have not moved, you can always work out what you did and undo it exactly. The next step swaps which readings are held.

That gives two things. **A score.** To see how typical a patient is, find where they land on the heap, and correct for how much the sheet was stretched there: stretching thins the dots out. The result is a *density*, how thickly patients crowd around that spot. The average of its logarithm over patients is the *log-likelihood*. It is exact for the model, which is not to say the model is right. **New patients.** Pick a point on the heap at random and undo every step.

The rubber cannot be torn, only stretched. Real records have hard edges (no severity score is above 10) and whole numbers (nobody has 1.4 conditions). A flow can only squeeze towards those.

> 📈 *(central figure)*

<sub>P2 · decide · `19_generative/04_energy_flows/01_normalising_flows.ipynb`</sub>

### Boltzmann, RBM & DBN

Picture a landscape of hills and valleys. Every possible patch, marked *clear* or *lesion*, has its own spot. Low ground means "I would expect to see this"; high ground means "I would be surprised". The height is called the *energy*. A machine that turns heights into chances, lower being likelier, is a *Boltzmann machine*.

Here a patch is a grid of tiles, each lit or dark, plus one switch for the diagnosis. Behind them sit *hidden units*: a row of observers, each linked to every tile, who speak up when their favourite tiles are lit. In a *restricted Boltzmann machine* (RBM) tiles talk only to observers and observers only to tiles. So the tiles tell every observer what to say in one go, and the observers can redraw all the tiles in one go.

**Asking for a diagnosis** is easy: enter the patch twice, once marked clear and once marked lesion, and compare the two heights.

**Training** digs the ground lower under real patients and raises it under the pictures the machine itself expects. Finding what it expects means checking every possible picture. The shortcut, *contrastive divergence*, lets the machine redraw each real patient once or a few times and raises the ground there instead. It is like checking for faults in a map by walking only a few steps from the places you already know.

**Stacking** treats the observers' answers as a new set of tiles and trains a second machine on those. Floors built this way make a *deep belief network* (DBN).

> 📈 *(central figure)*

<sub>P1 · predict · `19_generative/04_energy_flows/02_boltzmann_rbm_dbn.ipynb`</sub>

### I-JEPA & V-JEPA

Think of teaching a trainee with a card. You cover one square of a scan and ask what is under it. One way is to make the trainee draw every pixel under the card, grain and all, so the pixels are the model answer (this notebook calls it the *pixel key*). I-JEPA asks for a description instead: a short list of numbers for each small square of the picture, in the network's own shorthand (an *embedding*). Each small square is a *token* (the patch is cut into a 4 × 4 grid of them). The part that reads the uncovered tokens is the *encoder*; a second small network, the *predictor*, turns what it read into a guess at the description of the covered ones. I-JEPA's model answer (the *description key*) is written by a slow-learning copy of the encoder that sees the whole scan, uncovered (the *target encoder*). The copy follows the trainee a little at each step, so the answer does not jump about while the trainee aims at it. Nobody says which scans hold a lesion: there are no labels.

The bet is that a trainee who can describe what is hidden has learnt what matters, so that a few labelled scans can then turn its description into a good lesion score. The risk is that it learns only what the surroundings foretell, and a lesion wholly under the card cannot be foretold from the tissue around it. One cheat must be watched for: *collapse*, where the trainee and the copy give every scan the same description, so the guess is always right and says nothing. V-JEPA does the same with video, holding the card over the same square for a run of frames.

Words used later. *Lesion score*: a weighted sum of the description's numbers, turned into a chance of a lesion and fitted on the labelled patches (a logistic regression); it flags a patch when that chance is above a half. *AUC*: pick one patch with a lesion and one without; the AUC is the chance the score ranks the lesion patch higher (a half is a coin toss, one is perfect). *Sensitivity*: the share of lesion patches flagged. *Specificity*: the share of clear patches left unflagged. *SE*, standard error: roughly how far an average would move if the whole run were repeated.

> 📈 *(central figure)*

<sub>P1 · predict · `19_generative/05_jepa/01_i_jepa_v_jepa.ipynb`</sub>

## 20 — Graph Neural Networks

### Message-Passing GNNs — GCN, GraphSAGE, GAT & GIN

Picture a shift handover repeated round a hospital network. A *unit* is a clinic, ward or team; two units are *partners* if either has referred to the other, and that connection is a *link*. Each unit holds a short list of numbers, its notes. In one round every unit reads its partners' notes, blends them with its own, and rewrites its page. After one round a unit has heard from its partners; after two, from its partners' partners. Each round is a *layer*. After the last layer the page holds one score per possible answer, here one per hospital site, and the highest score is the guess.

A *graph neural network* (GNN) learns the blending. Some units' sites are known. The network guesses, is corrected on those, and turns its dials (its *weights*) a little, a few hundred times. The four versions here differ in how a unit listens to its partners:

- **GCN** adds the partners' notes to its own, turning each voice down according to how many links both ends have, so that a busy unit does not drown out the rest.
- **GraphSAGE** takes the plain average of its partners' notes and keeps its own notes separate.
- **GAT** learns whom to listen to: each partner gets a share of the unit's *attention*, and the shares add up to 1.
- **GIN** takes the total, not the average, so four partners saying the same thing sound louder than two.

*Over-smoothing* is what too many rounds of blending do: every page drifts towards the same text, until the notes say only how many links a unit has. Our *spread* gauge measures it: close to 1, units still differ in other ways; 0, that is all that is left. A *residual* link lets a unit staple its old page to the new one, so earlier notes are not lost.

*Weisfeiler–Leman (WL) colouring* asks what listening can ever reveal. Everyone starts with the same badge; each round, a unit swaps it for one that records its own badge and all its partners' badges. Units that still share a badge cannot be told apart by any of these networks, if all units start with the same notes.

*Accuracy* is the share of units whose site is named rightly; with five sites, guessing gets about 0.2.

> 📈 *(central figure)*

<sub>P4 · predict · `20_gnns/01_message_passing/01_message_passing_gnns_gcn_graphsage_gat_gin.ipynb`</sub>

### TGN & Heterogeneous GNNs

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `20_gnns/02_advanced/01_tgn_heterogeneous_gnns.ipynb`</sub>

## 23 — Bayesian Methods

### Bayesian Inference — Conjugacy, MCMC, HMC & Variational Inference

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `23_bayesian/01_inference/01_bayesian_inference_conjugacy_mcmc_hmc_variational_inference.ipynb`</sub>

### Bayesian Neural Networks

Train one reader on 100 patches and you get one opinion. Now picture a panel of 200 readers who all learnt from the same 100 patches, and all read those well, but came away with different rules. Show the panel a new patch. If they all say "lesion", the past patches settled the question. If half say yes and half say no, the past patches did not settle it, and a person should look.

That panel is a Bayesian neural network. Each reader is one complete network. A network's *weights* are the multipliers that training sets; ordinary training keeps one set of them. The Bayesian version starts from a *prior*, which says which weights were plausible before any patch was seen. It then keeps many sets, favouring those the prior finds plausible and that explain the past patches well. That collection is called the *posterior*. Its answer is the panel's average chance of a lesion. Its doubt is how close that average is to a half, and how far the readers differ.

*Dropout* is a cheap imitation: train one network, then ask it many times with a random set of its units switched off each time.

The catch is in the word "same". All the readers learnt from the same 100 patches. If those patches taught them all one bad habit, the panel will be unanimous, sure, and wrong.

> 📈 *(central figure)*

<sub>P1 · predict · `23_bayesian/02_models/01_bayesian_neural_networks.ipynb`</sub>

### Gaussian Processes (Deep Dive)

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Two priors, band meant to hold 0.95, at 1 h and 24 h ahead: held {say(*

<sub>P4 · predict · `23_bayesian/02_models/02_gaussian_processes_deep_dive.ipynb`</sub>

### Bayesian Optimisation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P2 · decide · `23_bayesian/02_models/03_bayesian_optimisation.ipynb`</sub>

### PyMC, Stan & NumPyro

A section commander writes a route card: the length of each leg, the pace he expects, and how far out that guess might be. Read forwards, the card says when the section should arrive. When the section comes in late, he reads it backwards: which paces would have brought them in at that time?

*Probabilistic programming* does this for a trial. We write a short program for how a patient's symptom score comes out, with one line for each thing it may go with: the treatment, how ill they were at the start, their age, their sex, their hospital. Each line starts with a belief, written before any score is seen, about how big a difference to expect between patients who differ in that one thing: the *prior*. The computer then reads the program backwards from the real scores and returns, for every line, which sizes of difference are still believable and how much: the *posterior*. Only the treatment was handed out at random, so only its line can be read as what something *does*. The other lines say how patients differ, not what would happen if we changed them.

Two things follow. The answer belongs to the line as written: "what being prescribed the tablets does" and "what taking every tablet does" are different questions, and one extra line can swap the first for the second. And the computer checks its sums, not our card. If the card leaves out a river, the sums still come out neatly. Someone has to hold the answer up against the ground.

> 📈 *One line added, another question answered: with the share taken in the model, 95% ranges held the effect of every dose in 0.946 of trials, not 0.660*

<sub>P3 · explain · `23_bayesian/03_programming/01_pymc_stan_numpyro.ipynb`</sub>

### Bayesian Nonparametrics

_(plain paragraph not yet written — teach-back pending)_

> 📈 *1,000 patients, all settings of the three choices: likeliest count of groups of 1% or more was {say(6)} with six readings and {say(4)} with four*

<sub>P1 · predict · `23_bayesian/03_programming/02_bayesian_nonparametrics.ipynb`</sub>

### Bayesian Disease Mapping — BYM / CAR

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · explain · `23_bayesian/03_programming/03_bayesian_disease_mapping_bym_car.ipynb`</sub>

## 24 — Probabilistic Graphical Models

### Bayesian Networks, MRFs & Belief Propagation

Picture a case discussion held entirely by passing notes. Each person knows one thing: one has the first blood test, one has the patient's age, and one holds the question "is this patient ill?". Each may write only to the people they are linked to. A note says: "from what I have heard from everyone but you, this is how likely each possibility looks." Everyone multiplies together the notes they receive and writes again. When the notes stop changing, the person holding the question multiplies theirs and has the answer: the chance of disease.

The drawing of who is linked to whom is the *network*. When the links are arrows ("this result depends on that"), it is called a *Bayesian network*. When they are plain lines ("these two tend to agree"), it is a *Markov random field*, which suits a scan, where neighbouring dots (*pixels*) tend to be the same tissue.

Three things can be read from the drawing:

- **When a result is no news** (its long name is *d-separation*). If the second test only repeats the first, then once you know the first, the second tells you nothing more. A shared result does the opposite. Suppose age and disease are unrelated, but either can push a test up. Once that test is high, age matters: in an older patient, age may be the explanation, so disease is a little less likely.
- **Who must sit together** (a *clique*). Some facts cannot be weighed one by one, so they share one table of chances. The biggest such group decides how much work an exact answer takes.
- **When the notes can be trusted.** If no chain of notes can come back to the person who started it (a *tree*), the answer is exact. If there is a *loop*, your own note can return sounding like a second opinion. The answer is then only approximate, and can be too sure.

> 📈 *(central figure)*

<sub>P1 · predict · `24_pgm/01_networks/01_bayesian_networks_mrfs_belief_propagation.ipynb`</sub>

### HMMs — Forward/Backward, Viterbi, Baum-Welch

Picture a night shift on a ward with no windows. You cannot see the weather, only the coats of people coming in. Wet coats suggest rain, though one wet coat may be a spilt drink. Weather also tends to last, so what you believed an hour ago still counts. The weather is the *hidden state*; the coats are the *readings*. Here the hidden state is how ill a patient is, and the readings are five vital signs.

There are four jobs, and it matters which one you are doing:

- **What is it doing out there now?** Use the coats seen so far and nothing else. This is *filtering*, or the *forward* pass. It is the only one of the four that can tell you, at the bedside, how a patient is now.
- **What was it doing at two o'clock?** Next morning, with the whole night's log, go back and correct each hour using what came later. This is *smoothing*, or *forward-backward*.
- **What is the likeliest story of the whole night?** Also next morning: the one sequence, from start to end, that best explains every coat. This is the *Viterbi* path.
- **How does the weather behave?** Nobody ever wrote it down. So guess, use the guess to work out the likely weather for each hour, count what you find, and let the counts be your next guess. Stop when it no longer changes. This is *Baum-Welch*. A different first guess can end in a different answer, so we try many and keep the one that fits best.

Nothing in the log says which state is "storm". The names are ours, and so is the number of states.

> 📈 *(central figure)*

<sub>P2 · decide · `24_pgm/02_sequential/01_hmms_forward_backward_viterbi_baum_welch.ipynb`</sub>

### CRFs

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `24_pgm/02_sequential/02_crfs.ipynb`</sub>

### Bayesian Filtering — Kalman, EKF, UKF & Particle Filters

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P5 · decide · `24_pgm/03_filtering/01_bayesian_filtering_kalman_ekf_ukf_particle_filters.ipynb`</sub>

## 21 — Reinforcement Learning

### Exploration vs Exploitation

Picture a ward stocked with five new brands of dressing for the same wound, none known to heal better. Each time a patient needs one, the nurse can *exploit*, reaching for the brand with the best record so far (the largest share of its patients healed), or *explore*, trying a brand that has had fewer goes, since one that failed once may still be the best. A *bandit rule* makes that choice patient by patient; the name comes from slot machines, "one-armed bandits", each paying out at its own unknown rate. Here the brands are five treatments in a trial: each treatment is an *arm*, a *response* is a patient getting better, and an arm's *response rate* is the share of its patients who respond. The usual trial design, *equal allocation*, only explores: every arm gets the same number of patients, in shuffled order. Four *adaptive* rules learn as they go. *Explore then commit* gives each arm the same few patients, then everyone after them the arm with the best record. *ε-greedy* (epsilon-greedy) gives the arm with the best record, except that with a small chance, ε, a patient gets an arm picked at random. *UCB* (upper confidence bound) scores each arm as its record plus a bonus for having had few patients, and gives the highest score; the bonus shrinks as an arm is tried. *Thompson sampling* draws, for each arm, one response rate that its record makes plausible, and gives the arm with the highest draw; an arm with few patients draws widely, so it still wins at times. It starts from a *prior*, a first guess worth a set number of imaginary patients. How much a rule explores is set by its *dial*: the few patients, ε, the size of the bonus, or the prior. *Responders lost*, also called *regret*, adds up how many more patients would on average have responded had everyone got the truly best arm; only a *simulation*, a trial played out by computer from response rates set in advance, can count it. A rule that loses fewer responders gives the worse arms fewer patients, and which patients they get depends on how earlier patients did; the trial's answer about those arms rests on them. This notebook measures both sides on the same simulated trials.

> 📈 *Default arms, {N:,} patients: the fewer responders a tuned rule lost, the further below the truth its arms*

<sub>P3 · decide · `21_reinforcement_learning/01_bandits/01_exploration_vs_exploitation.ipynb`</sub>

### MDPs & Dynamic Programming

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Not yet stabilised. From P the best value is {V0:.3f}: {len(TR)} routes tie,\neach {len(TR[0]) - 1} moves, 1 threat square, through Role 1 (R1)*

<sub>P5 · decide · `21_reinforcement_learning/02_tabular/01_mdps_dynamic_programming.ipynb`</sub>

### Deep Q-Networks — DQN, Double, Dueling, PER & Rainbow

Picture a new bed manager who learns only by doing. Every hour earns points: a few for a patient well placed, a loss for an urgent patient sent away. Beside each choice the manager keeps a **score**: the points it should bring from now on, with later hours counting a little less. After each hour the score is corrected towards *what I just got, plus the best score I give the next hour*. A **network** is an adjustable formula that works out these scores from the state of the unit (beds in use, time of day, who is asking), so that hours never met before still get a score. That is a **deep Q-network (DQN)**.

Two habits steady the learning. **Replay**: write every hour in a logbook and revise from old pages picked at random, not just from the last shift. **Target copy**: mark your work against an older copy of yourself, refreshed now and then, so the answer sheet does not move with every correction. And sometimes try a choice at random, or you never learn what else would have worked.

The rest are refinements. The highest of several shaky scores tends to be one that is too high; **double DQN** has the current network pick the choice and the older copy score it. **Dueling** learns "how good is this hour?" apart from "how much better is this choice?". **Prioritised replay** (PER) rereads surprising pages more often. **Rainbow** joins these three to three more: counting several hours of points before leaning on a score, predicting the whole spread of future points rather than the average, and exploring by shaking the network's own settings instead of tossing a coin.

> 📈 *(central figure)*

<sub>P4 · predict · `21_reinforcement_learning/03_value_based/01_deep_q_networks_dqn_double_dueling_per_rainbow.ipynb`</sub>

### Policy-Gradient Methods — REINFORCE to SAC

Picture a new nurse adjusting tablets. In each situation (which visit, what pressure, what dose) the nurse has a leaning: so much chance of stepping down, holding, or stepping up. That set of leanings is a **policy**. The nurse treats some patients, looks back, and makes the changes that were followed by good results a little likelier. That is the **policy gradient**: nudge the chances towards what worked. The simplest version is called **REINFORCE**.

Three habits improve it. **A baseline**: do not praise a dose change just because the patient did well; praise it if the patient did *better than expected*. The part that learns what to expect is the **critic**. **A clip**: patients are costly, so study each batch several times, but once a choice's chance has moved by about a fifth in the direction the batch suggested, that visit stops pushing. This is **PPO** (proximal policy optimisation). **Entropy**: this is a measure of indecision, zero when the next choice is certain. Paying a little for it keeps the nurse trying alternatives. **SAC** (soft actor-critic) builds that payment into everything it learns, and rereads old notes too.

A policy learns only from the situations its own choices lead to. If it becomes sure too early, it stops seeing what else might have worked.

> 📈 *(central figure)*

<sub>P2 · decide · `21_reinforcement_learning/04_policy_based/01_policy_gradient_methods_reinforce_to_sac.ipynb`</sub>

### Model-Based RL — Dyna-Q, World Models, MuZero & Dreamer

A crew that has run a route ten times can do more than remember which way felt best: it can keep notes. "From this square, going right: nine times we got through, once we were hit." The notes are the *model*, a home-made account of what each move does. *Model-based* learning means practising in the notes as well as on the ground. There are three ways to use them. **Dyna-Q** goes back over the notes between real moves: it picks an old move, looks up what happened, and corrects its score for that move again (the *score* is the points it expects from there to the end). **Tree search** (Monte Carlo tree search, MCTS) stops before each move and talks through many "what if we went right, then down" runs, spending most of them on the ways that keep going well. MuZero is built round this. **Imagination** makes no real moves at all: a plan is trained wholly on runs made up from the notes. World models and Dreamer work this way. All three share one weakness. The notes know only what has been tried, and a dangerous square that has not yet hit anyone looks safe in them.

> 📈 *After 30 real runs, notes with 20 replays gave a plan worth {D[:, 2].mean():.2f} against {Q[:, 2].mean():.2f} without notes;\nafter 300, {D[:, -1].mean():.2f} against {Q[:, -1].mean():.2f}*

<sub>P5 · decide · `21_reinforcement_learning/05_model_based/01_model_based_rl_dyna_q_world_models_muzero_dreamer.ipynb`</sub>

### Hierarchical, Inverse & Multi-Agent RL

_(plain paragraph not yet written — teach-back pending)_

> 📈 *By order, one corner each: worth {SP[*

<sub>P5 · decide · `21_reinforcement_learning/06_advanced_rl/01_hierarchical_inverse_multi_agent_rl.ipynb`</sub>

### Offline RL

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P2 · decide · `21_reinforcement_learning/06_advanced_rl/02_offline_rl.ipynb`</sub>

### RLHF & DPO

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `21_reinforcement_learning/06_advanced_rl/03_rlhf_dpo.ipynb`</sub>

## 25 — Meta-Learning

### Siamese, Prototypical, Matching & Relation Networks

A dermatology nurse who has seen thousands of common lesions has not memorised each one; she has learnt what to look at: how big, what shape, where it lies in the picture. Shown one photograph each of five rare kinds she has never met, she can place a new lesion beside the photograph it most resembles. These four methods teach a computer model (a *network*) the same habit. Its first part, the *encoder*, turns every image patch (a small square cut from a scan) into a short list of numbers, its *embedding*, like a description card. Here a lesion's *type* is not a diagnosis but a label built from what the patch shows: its size (small, medium or large), its shape (tall, round or wide) and which quarter of the patch its centre falls in (upper or lower, left or right), so there are 3 × 3 × 2 × 2 = 36 types; *position* means place in the patch, not on the body. The network practises on thousands of small quizzes (*episodes*) built from *common* types, the ones it may train on: one example of each of five types (the *support*), then fifteen more patches of each (the *queries*), and it is marked on how many queries it names correctly. A test is *5-way 1-shot* when it offers five types with one example each; guessing gets 1 in 5 right. *Accuracy* is the share of queries named correctly. Each experiment is repeated on five *draws*, each with its own random choice of which 10 of the 36 types count as *rare* (never trained on, only tested; the other 26 are common); results give the mean over draws and its *standard error* (SE), a guide to how far that mean would move on fresh draws.

The four differ in how a card is compared. A *Siamese* network sees two patches at a time and is told only "same type" or "different": same-type cards are pulled together, different ones pushed apart until they reach a set gap (the *margin*). Then a new patch goes to the example whose card is nearest, *nearest* meaning the smallest *distance*: the straight-line gap between two cards (*Euclidean*; *squared Euclidean* is that gap times itself, which keeps the same order), the sum of the gaps in each number (*Manhattan*), or how far the two lists point in different directions, whatever their size (*cosine*). A *prototypical* network averages each type's examples into one typical card (the *prototype*) and sends a new patch to the nearest prototype; with one example, the prototype is that example. A *matching* network compares a new patch with every example and gives each a share of its vote that grows with their likeness (*attention*); a setting called the *temperature* τ fixes how sharply the vote favours the closest example (smaller τ, sharper vote). A *relation* network replaces the fixed ruler with a second small network that learns to judge likeness itself (a *learned distance*). In every case the rare types are never trained on: the network's only knowledge of them is the one example (or five). As a yardstick, the *reader's measures* are the area, elongation and position of the bright spot that a simple rule marks on the image, compared by the same distances.

> 📈 *(central figure)*

<sub>P1 · predict · `25_meta_learning/01_metric/01_siamese_prototypical_matching_relation_networks.ipynb`</sub>

### MAML & Reptile

A locum radiographer moves from hospital to hospital. Each hospital's scanner draws the same tissue a little differently: lighter or darker overall (*brightness*), with light and dark pulled further apart or squeezed together (*contrast*), speckled with random dots (*grain*) or softened (*blur*). Someone who has only learnt what a lesion looks like on average across past hospitals is thrown by each new scanner; a better habit is to look at five confirmed images on arrival and make a few quick corrections. MAML (*model-agnostic meta-learning*: *meta-learning* is learning how to learn from a few examples, and *model-agnostic* means the recipe suits any model that learns by repeated small corrections, not only the one used here) trains a computer model for that habit. The model here reads five numbers from each *patch* (a 16 × 16 square of pixels cut from a scan): its mean brightness; its *SD*, how far its pixels typically sit from that mean; its *skewness*, whether its unusual pixels lean bright or dark; its *kurtosis*, how much of its spread comes from a few extreme pixels; and how far its brightest pixel sits above its middle value (*peak above median*). It multiplies each number by a *weight*, adds them up and turns the total into a *chance* between 0 and 1 that the patch holds a lesion (a *logistic model*); a patch is *called* lesion when its chance is 0.5 or more. The usual approach, the *pooled model*, fits one set of weights to every patch from every training site at once. MAML instead learns a *starting point*: weights meant to be corrected, not used as they stand. The correction, the *inner loop*, takes a few small *steps*, each nudging the weights towards what the new site's five *labelled* patches (patches whose answer is known) say. In training, the *outer loop*, MAML repeatedly takes a training site, corrects the start on five of its patches, checks the corrected model on ten others, and moves the start so that the check would go better. *First-order MAML* does the same but leaves out one costly part of the calculation: how moving the start changes the corrections themselves. *Reptile* has no check: it lets the model correct itself on a site's patches and moves the start part of the way towards where the corrections ended.

Four measures are taken on 200 other patches of each new site. *Log loss* is how badly the chances fit the truth: a confident wrong answer costs most, saying 0.5 to every patch scores 0.693, and lower is better. *AUC* is the chance that a randomly chosen patch with a lesion gets a higher chance than a randomly chosen clear one: 0.5 is a coin toss, 1 a perfect ranking. *Sensitivity* is the share of patches with a lesion that are called lesion; *specificity*, the share of clear patches called clear. Each experiment is repeated on five *draws*, each with its own 30 training sites and 100 new ones; results give the mean over draws and its *standard error* (SE), a guide to how far that mean would move on fresh draws.

> 📈 *MAML 10\*

<sub>P1 · predict · `25_meta_learning/02_optimisation/01_maml_reptile.ipynb`</sub>

## 26 — AutoML & NAS

### Hyperparameter Optimisation — Grid, Random, Bayesian & Hyperband

The model here predicts readmission by adding up many small decision trees — flowcharts of yes-or-no questions about the admission — one per *round*, each correcting the ones before it. Before it learns anything, someone must set its dials: how big a correction each tree makes (the *learning rate*), how many end branches a tree may have (*leaves*), how many admissions each end branch must hold (*leaf size*), how strongly large corrections are held back (*L2*), and how many rounds to run. These dials are the *hyperparameters*; one choice of all five is a *setting*. Searching for a good setting is like finding a dose on a ward: try one, watch, try another. A *grid* tries a fixed ladder of values on every dial. *Random search* draws each try at random, so the same number of tries covers more different values of each dial. A *Bayesian* search (here TPE and GP-EI, two ways of doing it) keeps a running guess, built from every result so far, of how well each untried setting would score, and tries next the one expected to improve most on the best yet. *Successive halving* starts many settings on short trials, keeps the best third, and lets only those run longer; *Hyperband* holds several such contests, from many short trials to a few full ones, and keeps the best finisher. Each try is scored on *validation admissions* — patients kept out of training — by the *AUC*: the chance that a patient who was readmitted is ranked above one who was not, where a coin toss scores one half and a perfect ranking scores one. The search keeps whichever try scored best on those same patients, and, like the highest of several blood-pressure readings, that best score tends to flatter it; the honest score comes from patients the search never saw.

> 📈 *(central figure)*

<sub>P2 · decide · `26_automl/01_hpo/01_hyperparameter_optimisation_grid_random_bayesian_hyperband.ipynb`</sub>

### NAS, DARTS & AutoML Frameworks

The lesion classifier here is a small *neural network*: layers that each pass a scan patch through a simple operation and hand the result on, the last giving the chance that the patch holds a lesion. Someone must choose the layers before any learning: the network's *architecture*, or *design*. *Neural architecture search* (NAS) lets a computer choose. Think of a ward kitchen planning a three-course meal with four dishes on offer for each course. Each course is an *edge* of the network; the four dishes are its candidate *operations*: a small square of weights slid over the patch (a 3 × 3 *convolution*, conv3), a wider one (5 × 5, conv5), keeping the brightest value in each small neighbourhood (pool3), or passing the patch on untouched (skip). *Training* nudges the weights, a little at a time, to shrink the network's mistakes on *training patches*. A weight's *slope* is how much the mistakes change when that weight is turned up a touch; its sign says which way to nudge. The *learning rate* sets the size of each nudge (*Adam*, the rule used here, also scales each weight's nudge by how steady its slope has been), and the *start* is the random weights it begins from. One trained network is a *copy*; the copy kept is the one that did best on *validation patches* it never learnt from.

Three ways to search, each allowed the same number of tries. *Evolution* keeps a record of every meal tried and its score, takes a good recent one, changes one dish and tries that. *No evolution* changes one dish of the starting meal every time, so nothing learnt is built on. *Random search* draws meals at random. *DARTS* (differentiable architecture search) cooks all four dishes on every course at once and serves a blend, with a *share* for each dish; the shares come from a score per dish, α, turned into shares that add to one. The shares are learnt alongside the weights, judged on the validation patches, and at the end each course keeps its dish with the largest share. One network holding every design, the *supernet*, costs several training runs rather than one per design (Experiment 2 times both), but every design then uses the same *shared weights*; a design scored with them, never trained on its own, gets a *one-shot* score. An *AutoML framework* does the same for ordinary prediction models: it tries model families (logistic regression, forests of decision trees, boosting, nearest neighbours) and their settings, then seats the best on a panel, an *ensemble*, whose averaged answer it gives.

Every model is scored by the *AUC*: the chance that a patient with the condition is ranked above one without it, where a coin toss scores one half and a perfect ranking scores one. A *cut-off* on the chance turns it into a yes or no: *sensitivity* is the share of patients with the condition who are flagged, *specificity* the share without it who are cleared. The *standard deviation* (SD) is a typical distance of values from their average; the *standard error* (SE) of an estimate is how far it would typically move if the study were rerun. A search picks its winner on validation patients, so the winner's validation score can flatter it, like the best of several readings; the honest score, the *fresh* AUC, comes from new patients the search never saw.

> 📈 *Design ranks agreed little: ρ = {rho:.2f} between the rates; 2 starts against 3,\nmedian ρ {np.median(HALF[0]):.2f} within {RATES[0]}, {np.median(HALF[1]):.2f} within {RATES[1]}, {np.median(HALF[2]):.2f} across. SD over a\ndesign*

<sub>P1 · predict · `26_automl/02_nas/01_nas_darts_automl_frameworks.ipynb`</sub>

## 27 — Explainability

### Feature Importance — MDI, Permutation, Drop-Column

_(plain paragraph not yet written — teach-back pending)_

> 📈 *One forest, {len(te):,} held-out admissions: MDI ranks stay {RK[*

<sub>P2 · explain · `27_explainability/01_global/01_feature_importance_mdi_permutation_drop_column.ipynb`</sub>

### PDP & ICE

_(plain paragraph not yet written — teach-back pending)_

> 📈 *The forest fans patients out in log-odds even when none differ; a planted difference fans them wider, and the average curve hardly shows it*

<sub>P2 · explain · `27_explainability/01_global/02_pdp_ice.ipynb`</sub>

### SHAP — Theory & Practice

Picture a nurse reading a patient's record aloud, one item at a time, to a colleague who stands in for the computer model and revises a guess at the chance of readmission within 30 days after each item. Before anything is read, the colleague guesses the average for a comparison group of other admissions, called the *background*. An item's credit is how far the guess moved when that item was read. When two items work together, such as high severity with several other illnesses, the move depends on which was read first, so SHAP (SHapley Additive exPlanations) gives each item its average move over every possible reading order. The credits always add up to this patient's guess less the background's average: that is arithmetic, and it holds whether or not the reasons are true. Two choices change the credits. The first is how unread items are filled in: from the background at random (*marginal* values), or from admissions that resemble this one (*conditional* values). With conditional values, an item the model never uses, such as length of stay, can still earn credit, because a long stay hints at high severity. The second choice is the scale: *risk*, a chance between 0 and 1, or *log-odds*, a stretched version of risk on which this notebook's *generator* (the known formula that makes its synthetic admissions) simply adds up its five causes: age, severity, comorbidities, prior admissions and deprivation. A credit describes the model, not what would happen to the patient if the item changed. Because this generator's formula is known, the true marginal credits are known too: on the log-odds scale, each cause gets its weight in the formula times how far the patient sits from the background's average, and every other item gets nothing.

> 📈 *Flagged admission {i}: boosting*

<sub>P2 · explain · `27_explainability/02_local/01_shap_theory_practice.ipynb`</sub>

### LIME, Anchors & Counterfactuals

Think of the model as a colleague who reads an admission's record and says how likely a readmission within 30 days is. Above an agreed line, here a risk of 0.28 (ASSUMED), the admission is *flagged*. There are three ways to ask the colleague why. **LIME** (local interpretable model-agnostic explanations: it works with any model) makes up many records, each item, such as age or length of stay, copied from its own randomly chosen real admission, and asks the colleague about every one. It then draws the straight line that best fits the answers, letting records close to the patient count more. The line's slope for an item, its *weight*, is the explanation: how far the answer moves, near this patient, for one *standard deviation* (SD, the usual spread of that item across admissions). Answers are on the *log-odds* scale, a stretched version of risk on which the true causes here simply add up. How close counts as near is set by the *kernel width*. With a narrow width the line listens to a handful of records, and the *effective sample size* says how many. It can then fit them closely, with a high R² (the share of the answers' spread the line accounts for), and still change from one set of made-up records to the next. **Anchors** look for a short rule, such as "severity 7.5 or more and three or more other long-term illnesses (comorbidities)", that keeps the flag. Its *precision* is the share of records matching the rule that the colleague still flags, and must reach 0.95. Its *coverage* is the share of all admissions the rule applies to. **A counterfactual** is the smallest change to one item that takes the flag away, such as "a stay one day shorter". All three describe the colleague's answers. None says what would happen to the patient if the item changed: that depends on the process that produced the readmissions. Here that process is known. The *generator*, the formula that makes this notebook's synthetic admissions, raises the chance of readmission with age, severity, comorbidities, prior admissions and deprivation, and gives length of stay no part. So each explanation can be marked against the truth.

> 📈 *(central figure)*

<sub>P2 · explain · `27_explainability/02_local/02_lime_anchors_counterfactuals.ipynb`</sub>

### Grad-CAM, Integrated Gradients & Attention Viz

A radiographer who calls a film abnormal can be asked to point at what they saw. These three methods ask a trained network the same thing, and each answer is drawn as a *heatmap*: a copy of the scan with the parts the method credits painted hot. **Grad-CAM** looks inside the network. Each of its pattern detectors makes a map of where its pattern is; Grad-CAM asks how much the lesion score would rise if each map were a little stronger, adds the maps up with those answers as weights, and keeps only the parts that pushed the score up. **Integrated gradients (IG)** works on the pixels. It fades the scan in from a blank *reference* scan, a little at a time, and at each step notes how much each pixel is pushing the score (its *gradient*, or slope: how far the score moves when that pixel brightens a hair). A pixel's credit is its average push times how far it moved from the reference, and with enough steps the credits add up to the score's whole change. **Attention** belongs to a transformer, a network that reads the scan as a row of small square pieces (*tokens*) the way it would read the words of a sentence. In each layer every token shares out its attention, shares that add up to one, over the tokens it reads from; the heatmap shows the shares paid by the one token the answer is read from. All three say where the score came from, not why: a finger on the lesion does not show the network understood it, and a heatmap nearly always has a hottest spot, lesion or not (Grad-CAM alone can come out blank). Here the generator tells us where every lesion truly is, so each map can be marked against the truth.

> 📈 *Seed 42, {L.sum()} lesions: the hottest pixel lay in the lesion for {P[*

<sub>P1 · explain · `27_explainability/03_deep/01_grad_cam_integrated_gradients_attention_viz.ipynb`</sub>

### Mechanistic Interpretability

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Start {BEST}: its four neurons face within {FD[BEST].max():.1f} deg of a diagonal (two sums, two differences), none nearer than {45 - FD[BEST].max():.1f} deg to an axis*

<sub>P1 · explain · `27_explainability/03_deep/02_mechanistic_interpretability.ipynb`</sub>

## 28 — Specialised & Emerging

### Survival Analysis — Kaplan-Meier, Cox, RSF & DeepSurv

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Control, day 180: KM {one[0][0, 0]:.3f}; truth {one[0][3, 0]:.3f} if the lost fared like the rest,\n{other[0]:.3f} if each was readmitted the day they left*

<sub>P3 · explain · `28_specialised/01_survival/01_survival_analysis_kaplan_meier_cox_rsf_deepsurv.ipynb`</sub>

### Propensity Scores & Instrumental Variables

Patients brought in by ambulance do worse than patients who walk in. Nobody blames the ambulance: it is sent to the sickest. Any treatment that staff choose for their patients has the same problem, called *confounding*: what made them choose it also affects how the patient does.

**The first fix is the propensity score**: each patient's chance of getting the treatment, judged from the facts in the notes. Suppose one in four patients of a certain kind came by ambulance. The one who did counts for all four, and the other three count for the same four between them. With everybody counted that way, the two groups hold the same mix of patients, on the facts in the notes, and can be compared. This needs *overlap*: patients of every kind who went each way. If nearly all the sickest came by ambulance, the few who walked in must stand for a crowd, and the answer hangs on them. And it cannot correct for anything nobody wrote down.

**The second fix is an instrument** (an *instrumental variable*), for when something that mattered was never written down. Suppose on some nights the station is short of crews, for reasons that have nothing to do with who falls ill. Compare the nights, not the patients. If the night changes nothing else, any difference in how patients did, beyond chance, comes from the missing ambulances. Divide it by the difference in the share carried, and you have the effect on the patients whose ride depended on the night. If the hospital is short-staffed on those nights too, the missing ambulances get the blame. The record sometimes gives that away, but a record that looks clean does not prove it did not happen.

> 📈 *This record, severity missing: weights {one[*

<sub>P3 · explain · `28_specialised/02_causal/01_propensity_scores_instrumental_variables.ipynb`</sub>

### Diff-in-Diff, DoWhy & Double ML

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Three worlds, one answer of about -0.6 days;\nthe pathway worked in only one*

<sub>P3 · explain · `28_specialised/02_causal/02_diff_in_diff_dowhy_double_ml.ipynb`</sub>

### Spatial Accessibility to Care — 2SFCA

Think of aid posts and villages. Each post has a fixed number of medics, shared by everyone who can get there in time. Step one: stand at each post and divide its medics among all the people who live within, say, half an hour. Step two: stand in each village and add up the shares from every post within half an hour. That total is the village's score: how many medics there are for each person, counting only the posts in reach. A village with no post in reach scores nothing.

The longest journey that still counts is called the reach, and the planner chooses it. It is a hard line: a home just inside counts in full, and a home just outside counts for nothing. The area a post serves is its catchment. Two steps, with a catchment that moves from post to post, give the method its name: two-step floating catchment area, or 2SFCA.

To choose a place for a new post, try it in every area in turn and look at all the scores again. The score says who could get to care, and it treats everyone in reach as equally likely to come. It does not say who went, how ill they were, or how long they waited.

> 📈 *(central figure)*

<sub>P5 · decide · `28_specialised/03_spatial/01_spatial_accessibility_to_care_2sfca.ipynb`</sub>

### Recommender Systems — Collaborative Filtering to Two-Tower

Think of a pharmacist who has read thousands of medicine lists. Shown a new one, she says: "People with a list like this usually take something for the stomach too. Has anyone asked?" A *recommender system* does the same by counting.

There are three ways to do it here. *Neighbours* (the proper name is collaborative filtering): find the past patients whose lists look most like this one, and let them vote with what they take. *Factors*: boil each medicine down to a few numbers, so that medicines often found on the same lists get similar numbers, then suggest the ones that match the patient's. *Two towers*: a small network, a program that learns by guessing and being corrected, writes one card of numbers for the patient, from their list, conditions and age. It writes another for each medicine, from its *class*, the family it belongs to, such as pain relief. The best-matching cards are suggested.

As usually built, the first two need a list to start from, and medicines somebody has already taken. Without those they are stuck, which is called a *cold start*. Two towers can still use what else is known.

All three repeat what was prescribed before. None knows whether it did any good.

> 📈 *(central figure)*

<sub>P2 · decide · `28_specialised/04_recommenders/01_recommender_systems_collaborative_filtering_to_two_tower.ipynb`</sub>

### LoRA, QLoRA & Quantisation

A language model is a network of stored numbers, its *weights*, laid out in tables. It is first *pre-trained*: it reads many notes and learns to name the next word. Then it is *adapted* to a job, here saying how likely a patient is to be urgent.

Think of a thick printed manual that must be changed for one site. Reprinting every page is *full training*: every weight may move. **LoRA** (low-rank adaptation) leaves the pages alone and pins a small *correction slip* to each. A slip may only say a few simple things of the form "wherever you see this pattern, lean that way". How many such things it may say is its *rank*. A slip is far smaller than its page.

**Quantisation** shrinks the manual itself. A weight normally takes 32 *bits* (a bit is one yes or no). For each short run of weights, note the largest, lay a ruler of that length beside them, and write down only the nearest mark. Four bits can name 16 marks. What is lost in rounding does not come back, and with 2 bits there are only 4 marks.

**QLoRA** does both in order: round the manual first, then write the slips while reading the rounded pages, so the slips can make up for some of the rounding.

How we score. Each patient gets a chance of being urgent, and is *flagged* at 0.2 or more. *Sensitivity* is the share of urgent patients flagged; *specificity* the share of routine patients left unflagged. A missed urgent patient is counted as costly as 4 false alarms, an assumption, and the *cost* is that total per 100 patients. *AUC* is how often a random urgent patient gets a higher chance than a random routine one: 0.5 is guessing, 1 is perfect. *Log loss* is the average surprise at what happened: 0 for certainty in the right answer, larger the less it was expected. We made the notes, so we know each patient's true chance and can say how far each model falls short of it.

> 📈 *{b32[0]:,} bytes: {f(b32):.4f} above the true chances; rounded to 4 bits, {b4[0]:,} bytes: {f(b4):.4f};\na word-list model, {w[0]:,} bytes: {f(w):.4f}*

<sub>P5 · decide · `28_specialised/05_llm/01_lora_qlora_quantisation.ipynb`</sub>

### RAG & Agents

**Retrieval-augmented generation (RAG)** is an open-book exam. A clerk who answers from memory is stuck with what was learnt last year. A clerk with the guideline on the desk looks up the page, reads the answer and can say where it stood.

To make looking up quick, the guideline is cut into cards, called *passages* or *chunks*. The question is compared with every card, the best few are pulled (*K* is how many), and the answer is read from those. So two things can go wrong: the right card is not pulled, or it is pulled and misread. Scissors matter too: if the symptoms land on one card and the figure on another, neither card is enough.

There are two ways to pull cards. *Word match* counts the words a card shares with the question, and rare words count for more. *Learned search* starts there and practises on past questions with known answers, called *pairs*, until it links words that never share a card. No one tells it which card was right, only whether the final answer was.

An **agent** here is a clerk who works in turns: think, act, listen, think again. This pattern is called **ReAct** (reason and act). Our clerk faces a *gatekeeper*, who holds the patient's note and answers only questions of the form "does the patient have a cough?". After each answer the clerk updates a *belief*, a chance for each body system, picks the question expected to narrow the list most, and stops when one system is likely enough. Every question is a cost.

There is no large language model in this notebook. The reader can only point at a number in the text, and the agent follows a rule. That lets us see each part fail by itself.

*Flagged* means the figure read is 30 or more patients in a hundred. *Sensitivity* is the share of urgent patients flagged; *specificity* the share of routine patients left unflagged. We repeat everything on five separate sets of patients, called draws. Results are averages over them, and *SE*, the standard error, says how far such an average might wander by chance.

> 📈 *(central figure)*

<sub>P1 · predict · `28_specialised/05_llm/02_rag_agents.ipynb`</sub>

### Vision-Language, Audio & Knowledge Graph Embeddings

Picture a large pinboard. A trainee is handed a box of scans, each stapled to its report, and told one rule: pin every scan close to its own report and away from the other reports in the handful. Nobody tells them which marks on the scan matter. After thousands of handfuls, a scan the trainee has never seen can be pinned up too, and you read off the sentence nearest to it. An item's place on the board is its **embedding**: a short list of numbers, like a map reference.

A recording needs one step first. Cut it into short slices and ask how loud each pitch is in each slice. Laid side by side, the slices make a picture, much like sheet music, with time running across and pitch running up. That picture is a **spectrogram**, and it can be pinned near the word that was spoken.

A list of medical facts ("this drug treats that disease") can be pinned up as well. One method, TransE, makes each kind of link an arrow, the same length and direction wherever it is used. Start at a drug, follow the "treats" arrow, and look at which diseases are pinned nearby. Another, DistMult, has no arrow: it multiplies the drug's, the link's and the disease's numbers place by place and adds up the results, and the disease with the largest total is its best guess. Guessing a missing fact this way is **link prediction**.

The trainee learns only what the staples and the lists say. If the reports leave something out, the board leaves it out too.

> 📈 *(central figure)*

<sub>P1 · predict · `28_specialised/06_multimodal/01_vision_language_audio_knowledge_graph_embeddings.ipynb`</sub>

### Genetic Algorithms, CMA-ES & NEAT

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `28_specialised/07_evolutionary/01_genetic_algorithms_cma_es_neat.ipynb`</sub>

## 30 — Simulation for Health Operations

### Queue Simulation — Can the Simulator Be Trusted?

A queue simulator is a pretend shift: it takes a list of arrival times and treatment times, sends each patient to the clinician who comes free first, and writes down when each patient waited, was seen and left. Before planning a rota from it, test it three ways, as you would a new electronic tracking board. First, try a day simple enough to work out on paper: one clinician, patients turning up at random at a steady average rate, treatment times varying at random around an average. For that day textbook queueing theory gives the long-run average wait (the time from arrival to the start of treatment) exactly, so the simulator must agree, give or take chance. Chance is measured by repeating the day many times with fresh dice and reporting a 95% interval: a range built so that, over many repeats, 95% of such ranges contain the true average. Second, a head count: at any moment, everyone the triage desk booked in must be waiting, in a cubicle or gone home. A simulator that mislays a patient fails the count, however sensible its averages look. Third, when someone tidies the code, replay a saved day and check each patient comes out the same. Here "the same" means "within a millionth of a minute", not "identical to the last digit", because a computer keeps a fixed number of digits and rounds after every step, so working in hours and converting back to minutes can change the last digit. Utilisation is the share of time the clinicians are busy: 0.75 means three-quarters of the time. Close to 1 there is no slack, waits swing for hours, and one run of the simulator says little.

> 📈 *At cap 20 the theory check passed while a median {med2[CAPS.index(20)]:.0f} patients per run went missing; the head count flagged {lost[-1]} on the log*

<sub>P4 · predict · `30_simulation/01_simulator_trust/01_queue_simulation_can_the_simulator_be_trusted.ipynb`</sub>

### Monte Carlo Scenario Comparison — Is the Difference Real?

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Independent streams: one pair of runs put the cut anywhere from {one.min():.1f} to {one.max():.1f} min; {R} runs each, {ivs[-1][*

<sub>P4 · decide · `30_simulation/02_scenario_comparison/01_monte_carlo_scenario_comparison_is_the_difference_real.ipynb`</sub>

### Sensitivity Analysis — Which Input Deserves Better Data?

A ward manager planning winter cover has three guesses: how many patients will come (the arrival rate), how long each takes (the treatment time), and how often a shift will run one clinician short. Sensitivity analysis asks which guess, if wrong, would move the answer most. The quick way turns one guess up and down while the others stay put, like testing one dial at a time on a monitor. The thorough way lets all three guesses wobble together across their plausible ranges, thousands of times in a simulator (a computer model that sends made-up patients through the department), and then asks: if this one guess were known exactly, how much of the spread in the week's average wait would disappear? Each simulated week gives one number, the average wait of that week's patients; the spread is the variance of those numbers across all the simulated weeks, the average squared distance of each week's average from their overall mean. The share that would disappear is the guess's first-order share; add the spread it causes only in combination with the others (a slow treatment hurts most on a busy day) and you have its total share. The week's own luck (which patients arrive together, how long each needs, which shifts fall short) is treated as a fourth guess, so its share shows too, and no better data removes it. Average many weeks at each set of guesses and luck drops out: the same split, applied to that average (the expected wait), says how much of its spread each guess would remove. Last, when a decision hangs on a bar, such as rostering a fourth clinician if the expected wait is over an hour, the useful question is where each guess would have to land to flip the decision, and how much of its plausible range lies beyond that point.

> 📈 *(central figure)*

<sub>P4 · decide · `30_simulation/03_sensitivity/01_sensitivity_analysis_which_input_deserves_better_data.ipynb`</sub>

### Posterior Uncertainty into a Simulator

A quartermaster has counted the casualties who reached the department on its first day and must order stretcher spaces for next week. The count is a clue to the casualty rate (the average number arriving an hour), not the rate itself: a quiet day can come from a busy week, as a few coin tosses can show more heads than the coin's lean would give. A simulator is a computer model that sends made-up casualties, one after another, through the department's three clinicians and reports, for each made-up week, its bed requirement: the most casualties present at once, waiting or being treated. Run it many times at one rate and the weeks still differ, because which hours the casualties bunch in and how long each one needs are left to chance; call that run-to-run chance. The fixed-rate way runs every simulated week at the rate the count suggests, as if that rate were known exactly. The posterior way starts from a prior, the belief about the rate held before any counting, kept here so vague that it weighs no more than half a casualty. The count turns the prior into the posterior distribution: a list of rates, each weighted by how well it explains what was counted. Each simulated week then gets its own rate drawn from that list. Either way, the plan is the number of spaces that would have held the busiest moment in 95 of every 100 simulated weeks (the 95th percentile). A plan holds a real week if no casualty that week finds every space taken. Set against the spaces left empty at the week's busiest moment (idle spaces), a shortfall can be counted two ways: casualties over the plan at that busiest moment, or every casualty in the week who arrives to find every space taken. If the simulated weeks matched the real ones, aiming for 95 weeks in 100 would be the cheapest plan when one casualty over the plan at the busiest moment costs as much as 19 idle spaces; that price says nothing about the second count. The spread of the simulated weeks (their variance: the average squared distance from their mean) splits in two: what would remain if the rate were known exactly (chance), and what knowing it would remove (rate uncertainty). Each way is tried on 300 simulated deployments; a standard error (SE) is how far an average over 300 would typically move if another 300 were run. Re-running a calculation on the simulated weeks picked again at random, repeats allowed, shows how much of a result is simulation noise rather than the deployment.

> 📈 *This log after 1 day: plan {b_fix} from the fixed rate,\n{b_post} from posterior draws; the true 95% plan is {B_TRUE}*

<sub>P5 · decide · `30_simulation/04_posterior_simulation/01_posterior_uncertainty_into_a_simulator.ipynb`</sub>

## 31 — Evidence, Deployment and Trust

### Conformal Prediction

A screening model gives each patient a chance of disease between 0 and 1, but a clinic acts on an answer: clear, refer, or "refer, unsure". Conformal prediction turns the chance into one of those answers and attaches a promised error rate, called α (alpha): how often, on average, the answer may leave out the patient's true status. Think of a new triage nurse whose calls are audited before she works alone. Her supervisor takes a calibration set (past patients she never learned from, whose true status is known) and scores how far off each call was. For a model the score is one minus the chance it gave the status the patient really had: a healthy patient given a chance of disease of 0.233 scores 0.233; a diseased patient given 0.358 scores 0.642. Line the scores up and pick the cut that all but a share α of them sit at or below. For a new patient, each status, "no disease" and "disease", stays in the answer unless believing it would surprise the model more than the cut. Only "no disease" left: clear. Only "disease": refer. Both: unsure. Neither, which can happen when the promise is loose: an empty answer. Coverage is the share of patients whose answer contains their true status, and the promise is that coverage is at least 1 − α. It holds whether or not the model's chances are honest, as an audit judges the nurse by her results, not by how sure she felt. Three limits travel with it. It is an average over all patients, so it can hold overall and fail the diseased, a small minority; making the cut separately among the diseased and among the healthy (by-class cuts) gives each group its own promise. It is an average over the calibration sets a clinic might have drawn, and one clinic's set fixes one cut, which may be strict or loose. And new patients must arrive like the calibration patients, so that shuffling the two groups together would change nothing (exchangeable). Sensitivity is the share of diseased patients not cleared; specificity is the share of healthy patients cleared.

> 📈 *Promise 0.05: conformal {ERR[*

<sub>P1 · predict · `31_deployment_trust/01_conformal/01_conformal_prediction.ipynb`</sub>

### Dataset Shift & Monitoring

A deterioration alert reads each patient's vital signs every hour (heart rate, breathing rate, oxygen saturation or SpO2, systolic blood pressure and temperature) and rings when its chance that the patient is deteriorating passes a cut-off. It learned what deterioration looks like from one ward's records. Dataset shift is any change after go-live that makes today's records unlike those: here, new oximeter probes that read SpO2 two points high (a monitor change), or a ward that starts taking sicker patients (a case-mix change). Monitoring means checking every day whether something has shifted, and it works like a fluid balance chart. Each day gives a figure, say the ward's average SpO2. It is scored against a reference period of ordinary days as a z-score: how many usual day-to-day wobbles (standard deviations, SD) it sits above or below the usual level. Each day the score, less a small allowance, is added to a running total that may never fall below zero: ordinary days score under the allowance and drain it, a run of high days fills it. When the total reaches a line, the monitor rings and someone investigates; the running total is called a CUSUM (cumulative sum). A low line rings soon after a real change but also rings more often when nothing has changed (a false alarm); a high line does the reverse. Days to detection counts the days from a change to the first ring. Input monitoring keeps these totals for the vital signs themselves, for rises and falls, and has each day's figure that evening. Outcome monitoring keeps them, for rises only, for the alert's record: misses, the share of deteriorating hours it did not ring for (one minus sensitivity, sensitivity being the share it did ring for), and false alerts, the share of other hours it rang for (one minus specificity, specificity being the share of other hours left quiet). Those need to know who deteriorated, which is clear only days later. The vital signs can move while the alert works as well as before, and the alert can miss more while they barely move; only the outcome figures count its misses.

> 📈 *Probe: median ring on day {np.median(D3[*

<sub>P4 · decide · `31_deployment_trust/02_shift_monitoring/01_dataset_shift_monitoring.ipynb`</sub>

### External Validation & Transportability

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Case mix moved expected AUC with observed ({mc.AUC[1.0]:.3f}, {mc.expected[1.0]:.3f} at s = 1);\nthe mechanism left expected at {mm.expected[1.0]:.3f} as observed fell to {mm.AUC[1.0]:.3f}*

<sub>P3 · predict · `31_deployment_trust/03_external_validation/01_external_validation_transportability.ipynb`</sub>

### Imputation Compared

On a ward round some patients have no CRP because nobody ordered one, yet each still needs a *risk*: the chance, out of 1, of dying in hospital. The model reads the CRP on a log scale (*ln CRP*), so a doubling counts the same at any level, and it works on the *log-odds* scale, a stretched version of risk: it gives each input a *weight*, how far one unit of that input moves the log-odds, and adds them up. *Imputation* means writing a stand-in value into the blank. The *mean fill* writes the tested patients' average ln CRP. The *regression fill* writes the ln CRP typical of tested patients like this one in age, comorbidities, type of admission and triage score. *Multiple imputation* (here MICE, multiple imputation by chained equations) writes several plausible values, each with the scatter real results have, works out the risk with each and averages them; *Rubin's rules* pool the copies' answers and widen the interval by how much the copies disagree. "+ outcome" means whether the patient died was among the facts used to fill the development records' blanks (never a new patient's, whose outcome is unknown). *Complete cases* fills nothing: the model is built from only the patients who had a CRP. Whether any stand-in is fair depends on *why* the test is missing. *At random* is a tube lost on the way to the lab. *By triage score* is a habit the notes record: fewer tests for low scores. *By the value itself* is a doctor's eye for a well patient that the notes never record: the untested then had lower CRPs than tested patients with the same notes, so a stand-in copied from those tested patients runs high. Statisticians call these missing completely at random (MCAR), missing at random (MAR, which means "explained by something recorded") and missing not at random (MNAR). A *flag*, a box ticked when the test was not ordered, lets the model learn how untested patients' risk differs, but only while tests are ordered the way they were when the model was built. Here the truth is known, because the computer made the patients and hid the CRPs itself; the true weights are the model's, worked out with every CRP from the true risks of 400,000 made-up patients. Three yardsticks: *predicted ÷ true risk* sets the average risk the model gives a group beside the group's true average (1 means they agree, above 1 too high); the *AUC* is the chance that, of one patient who dies and one who survives, the model gives the one who dies the higher risk (a half is guessing; here it is worked out from the true risks, so even the true risk itself scores only 0.7851, the most any model can reach); a *95% interval* is a range that should hold the true value in 95 of 100 repeats, and *coverage* is how often it did. The whole study is repeated on many fresh sets of records (*draws*). A *standard deviation* (SD) is how far a result typically sits from its average over draws; a result's *SE* (standard error) says how far that average could move by chance. An *odds ratio* says how many times higher the odds of dying (risk ÷ (1 − risk)) the model gives one patient than an otherwise alike one.

> 📈 *(central figure)*

<sub>P1 · predict · `31_deployment_trust/04_imputation/01_imputation_compared.ipynb`</sub>

### Federated Learning & Differential Privacy

Three general practices each keep their own records and want one model to decide whom to invite for a proactive-care review. The model (*logistic regression*) gives each patient a *risk*, a chance out of 1 of being in high need: it multiplies each item of the record by a *weight*, adds the results to a starting value (the *intercept*, which sets the overall level of risk) and squashes the total into the range 0 to 1. Training finds the weights that fit patients whose need is known. Each patient *pushes* on the weights (the push is called a *gradient*): the risk minus the outcome (1 for high need, 0 otherwise), times the patient's items, so a badly predicted patient pushes hardest. The weights take a small *step* against the practice's average push, again and again, and a *ridge* pulls every weight but the intercept slightly towards 0 so that a small practice's weights cannot run wild. *Pooled* training does this with every record in one place.

*Federated learning*, here *federated averaging*, works like a protocol revised by post. The centre posts the current weights to each practice; each practice takes a few steps on its own patients (*local steps*) and posts back only its new weights; the centre averages them, a practice with three times the patients counting three times as much, and posts the average back. That is one *round*. With one local step a round this is exactly pooled training, step for step. With more, practices whose patients differ pull their copies towards their own best fit, and the average can settle somewhere pooling would not. The *weight gap* between two models is the largest difference between their matching weights.

Weights are worked out from patients' records, so they may give something away about them. *Differential privacy* puts a bound on that. Each practice caps every patient's push at a length *C* (*clipping*), then adds random noise, scaled to C, to its summed push at every step, before dividing by its number of patients: a small practice's steps are therefore noisier. The *privacy budget* ε (epsilon) bounds how much swapping any one patient's record for any other can change what leaves a practice; smaller is more private. Practice sizes are public (the centre weights by them), so the bound covers a swap, not adding a patient, which the size alone would show; a swap can move a summed push by up to 2C, and the noise is sized for that. At ε = 1, the chance of any particular message changes by a factor of at most e¹ = 2.718, except with a tiny chance δ (delta), here 0.00001. Every noisy step spends part of the budget, so the same ε spread over more steps needs more noise per step. The noise's size is σ (sigma) × C, with σ worked out from ε, δ and the number of noisy steps through a running total of privacy spent, ρ (rho). The ε here is an upper bound from one standard rule for adding up what each step spends. *Clip only* means clipping with no noise: no privacy, but the same capping.

The generator puts each patient in one of five *segments*: healthy, rising risk, chronic stable, complex or frail. *High need* means complex or frail. *Alike* practices share the generator's mix of segments; *unlike* ones do not (here A is young, B older). The *true risk* is the chance the generator gives a patient of being in high need, given their items and their practice's mix of segments; no model can do better on average. A patient is invited when their risk is 0.2 or more, the line at which a missed high-need patient (assumed to cost as much as four needless reviews) and a needless review balance. *Sensitivity* is the share of high-need patients invited; *specificity* is the share of the others not invited. *Cost* counts 4 for each missed high-need patient and 1 for each needless review, per 1,000 patients. The *age-65 rule* invites everyone aged 65 or over and needs no training. *Mean risk* is the average risk a model gives a practice's patients, to set beside the practice's actual share in high need. *AUC* is the chance that, of one high-need patient and one other, the model gives the high-need one the higher risk (a half is guessing, 1 is perfect); it ignores the 0.2 line. Each study is repeated on 50 fresh sets of practices (*draws*). The *SE* (standard error) says how far an average over draws could move by chance; the *10th to 90th centile* is the range holding the middle four-fifths of draws.

> 📈 *Over 100 noisy steps, at epsilon 1: {E3[(1.0, 1)][:, 3].mean():.1f} (C = 1), {E3[(3.0, 1)][:, 3].mean():.1f} (C = 3); at 8: {E3[(1.0, 8)][:, 3].mean():.1f}, {E3[(3.0, 8)][:, 3].mean():.1f};\nclipping alone: {E3[(1.0, np.inf)][:, 3].mean():.1f} (C = 1), {E3[(3.0, np.inf)][:, 3].mean():.1f} (C = 3)*

<sub>P4 · decide · `31_deployment_trust/05_federated_privacy/01_federated_learning_differential_privacy.ipynb`</sub>

### Active Learning

Think of a ward sister teaching a new triage nurse from a pile of old notes. She cannot go through 3,000 in an hour, so after every few she asks which notes would teach most next. *Active learning* is that choice made by a computer. A *label* is a clinician's verdict on a note, urgent (1) or routine (0), read here from what happened to the patient. The *model*, a *logistic regression*, gives each word a note contains and the patient's age a *weight*; their total, the *log-odds*, is squashed into a *chance* of urgent between 0 and 1. A *prior* pulls every weight towards 0, hard when labels are few and less as they accumulate, so that four labels cannot produce wild weights. A note is *flagged* when its chance is 0.2 or more: a missed urgent patient is assumed to cost as much as four needless urgent reviews, and at a chance of 0.2 the two risks balance.

*Random picks* label notes in no particular order. *Uncertainty sampling* asks first about the notes whose chance is nearest 0.5, a coin toss: the model's *uncertainty* is the chance of the answer it thinks less likely, from 0 (sure) to 0.5 (no idea). A *batch* is the group of notes labelled before the model is fitted again. Notes worded alike get alike chances, so the ten most uncertain may be near-copies: one question asked ten times. A *diverse batch* shortlists the most uncertain notes, three times as many as the batch needs, starts with the most uncertain and keeps adding whichever shortlisted note is farthest from those already chosen; the *distance* between two notes grows with the words one has and the other lacks, and with their age gap. Every run starts from 10 notes labelled at random.

The *generator*, the program that wrote the notes, gives each patient a *true chance* of urgent set only by the complaint and whether they are over 70: twelve *risk groups*, one chance each. Words beyond the complaint's symptoms (how long, "looks unwell") carry nothing. *Cost* counts 4 for each urgent patient not flagged and 1 for each routine patient flagged, per 1,000 notes, averaged over the true chances. *Sensitivity* is the share of urgent patients flagged; *specificity*, the share of routine patients not flagged. *AUC* is the chance that, of one urgent and one routine patient, the model gives the urgent one the higher chance (0.5 is guessing, 1 is perfect); it ignores the flag line. In Experiment 3 the clinician marks each note wrongly with a set chance, the *error rate* (0.1 or 0.2), whatever the note. Wrong marks pull what the model learns towards a half; the *correction* is meant to undo that for a known rate by subtracting the rate from each chance and dividing by 1 minus twice the rate. Against the 0.2 flag line that is the same as raising the line, to 0.26 when one mark in ten is wrong and to 0.32 when one in five is, so fewer notes are flagged. Each study is repeated on 50 *draws*, each a fresh pool with fresh starting labels; the *SE* (standard error) says how far an average over draws could move by chance. An *exploratory* arm was not planned before the study: it suggests what to test next and proves nothing.

> 📈 *(central figure)*

<sub>P4 · decide · `31_deployment_trust/06_active_learning/01_active_learning.ipynb`</sub>

### Adversarial Robustness

A small network looks at a 16 × 16 patch of a scan, 256 *pixels*, each a brightness from 0 (black) to 1 (white), and adds up what it sees into a *score*: above 0, the *cut-off*, it calls the patch *lesion*, below it *clear*. For every pixel it can also say how far its score would move if that pixel were made a hair brighter: the pixel's *slope*.

Think of the call as a tug of war with 256 people on the rope. Jostle each of them a little at random and, if their pulls simply add up, the jostles mostly cancel. Push each one a little in whichever direction helps the losing side and 256 small pushes add up. An *adversarial change* is the second kind: a pattern of tiny brightenings and darkenings, chosen from the slopes, that flips the call. Its *size* here is the largest change made to any one pixel. For scale, the scan's own pixel noise has a *standard deviation* (SD, the typical size of a random wobble) of 0.04, and a pattern that moves every pixel by 0.04 carries about as much change in total as that noise.

The *one-step attack* reads the slopes once and moves every pixel by the same size: brighter where brighter pushes the score away from the call, darker where darker does. *Random noise of the same size* moves every pixel by the same amount, up or down by a coin toss. The *iterated attack* takes 20 small steps, reading the slopes again after each, and never lets a pixel stray further than the size allowed. The *smallest flipping change* is the smallest size at which an attack flipped the call. An attack that fails does not prove that no smaller change exists, so every such size is an upper limit, not the true smallest.

A flip from clear to lesion is a *false alarm*; from lesion to clear, a *miss*. *Sensitivity* is the share of patches with a lesion that the network calls lesion; *specificity*, the share of clear patches it calls clear; *accuracy*, the share of all patches called right. *AUC* is the chance that, of one lesion patch and one clear patch, the network scores the lesion higher (0.5 is guessing, 1 is perfect). *Adversarial training* attacks half of each handful of training patches while the network learns and corrects it on the altered ones, so that it learns to hold its call against changes up to a chosen *training size*. The cut-off can be moved: a *validation cut-off* is set on a separate batch of patches, as low as it can go while calling none of their clear patches lesion. A lesion's *contrast* is how much brighter it is, on average, than the tissue just around it. A *draw* is one fresh set of training patches; the *SE* (standard error) says how far an average could move by chance.

> 📈 *Clear calls flipped to lesion: medians iterated {np.median(e_it[cT == 0]):.4f},\none-step {np.median(e_one[cT == 0]):.4f}, random {np.median(e_rnd[:, cT == 0]):.4f}*

<sub>P1 · predict · `31_deployment_trust/07_adversarial/01_adversarial_robustness.ipynb`</sub>

### Serving & Training-Serving Skew

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · explain · `31_deployment_trust/08_serving_skew/01_serving_training_serving_skew.ipynb`</sub>

### Synthetic Data & Its Privacy Risk

A *synthetic cohort* is a set of made-up patient records built from real ones and shared in their place. Picture a teaching file of case notes. If every case is a real patient with the name taken off and each reading nudged a little, anyone who knows a patient's readings may still recognise them. If every case is invented from the ward's averages, no case is anyone's, but unusual patients may be lost. The two synthesisers here sit near those two ends.

The *real cohort* is 1,000 patients drawn from the *generator*, the program that made every patient here; they are its *members*. Each record has five items: age, BMI (body-mass index), systolic blood pressure (BP), LDL cholesterol and hours of sleep. The *smoothed bootstrap* makes each synthetic record by picking a member at random (the same one may be picked twice, and some never) and adding random noise to every reading. The *smoothing* h sets the size of that noise as a share of the members' *spread* (the standard deviation, SD: the typical distance of a reading from the average). With h = 0 the synthetic records are *copies* of members; the larger h, the more they are blurred. *Scott's rule*, a textbook default, gives h = 0.46 for 1,000 patients and five items. The *Gaussian per class* synthesiser keeps, for high-need patients and for the rest, only the averages, the spreads and how each pair of readings moves together (the *covariance*), and draws new records from a bell-shaped curve with those values. Every synthetic cohort has 1,000 records.

*Can it stand in?* *High need* means complex or frail in the generator. A *logistic regression* gives each patient a *risk*, a chance between 0 and 1 of being in high need, by weighing the items and squashing the total into that range. The *linear analysis* uses the five items as they are; the *squares analysis* adds each item squared and each pair multiplied, 20 terms that let the risk bend. Each analysis is trained on one cohort, real or synthetic, and scored on *held-out originals*: 20,000 real patients who were never in any cohort. A patient is invited at a risk of 0.2 or more. *Sensitivity* is the share of high-need patients invited; *specificity* the share of the rest not invited. *Cost* counts 4 for each missed high-need patient and 1 for each needless review, per 1,000 patients (both assumed). The *true risk* is the generator's own chance given the five items, which no model beats on average; *mean |risk − true risk|* is the average gap between a model's risk and it. *AUC* is the chance that, of one patient from each of two groups, the score ranks the patient from the first group higher: 0.5 is guessing, 1 is perfect.

*Can a patient be found?* In a *membership inference attack*, someone holding one patient's readings and the synthetic cohort asks whether that patient was a member. Readings are first put on a common scale (for age, (age − 55)/18), so that a *distance* between two records counts each item alike. The *closest record* attack scores a patient by how near the closest synthetic record is. Patients with common readings tend to have synthetic records near them, so the attack *against a reference* also uses 1,000 real patients known not to be members, and scores a patient by how many times nearer the closest synthetic record is than the closest reference patient. The targets are 1,000 members and 1,000 *non-members*, real patients not in the cohort. The attack's AUC is the chance that a member outscores a non-member. *Members flagged at 1 in 100 non-members flagged* draws the line so that only that share of non-members is wrongly flagged, and counts the share of members above it; guessing flags 0.01. *Density* says how often the generator makes readings like a patient's: the *rarest tenth* are the patients whose readings it makes least often. Each study is repeated on fresh cohorts, called *draws*; the *SE* (standard error) says how far an average over draws could move by chance.

> 📈 *(central figure)*

<sub>P3 · decide · `31_deployment_trust/09_synthetic_privacy/01_synthetic_data_its_privacy_risk.ipynb`</sub>

### Uplift & Heterogeneous Treatment Effects

A trial answers "does the treatment help on average?". A clinic offering it needs more: *for this patient*, how much would it help? That amount is the patient's **benefit**, also called **uplift**: how much lower their symptom score at twelve weeks would be with the treatment than without it. A patient is either treated or not, never both, so nobody's benefit is ever seen; it has to be borrowed from patients like them.

Think of a ward sister judging whether a new dressing suits a particular kind of wound. She cannot dress the same wound twice, so she compares wounds like it that got the new dressing with wounds like it that got the old one. The **T-learner** does this with two prediction models: one learns from the treated patients what score to expect, the other from the untreated, and a patient's estimated benefit is the gap between their two guesses. A **causal forest** asks the question directly. Its **trees** sort patients into groups by yes-or-no questions about facts recorded before treatment ("baseline score above zero?"), choosing each question so that the two groups it makes differ as much as possible in the treated patients' lead over the untreated, bigger groups counting for more. The benefit in a final group is the untreated patients' average score minus the treated patients'. The **forest** grows 200 trees, each on a different half of the trial, and averages their answers. It is **honest**: in each tree one set of patients chooses the questions and another measures the benefit in each group, so a group that looks good by luck is not also scored on that luck.

**Predicted risk** is something else: how high a patient's score is expected to be *without* treatment. The patient most at risk need not be the one who gains most; Experiment 3 asks whether that matters here.

Words used later: **SD** (standard deviation, the usual spread; scores here are in SD units, so a benefit of 0.25 is a quarter of the usual spread); **RMSE** (root mean squared error, the typical size of a miss); **rank correlation** (1 when two lists put patients in the same order, 0 when the orders are unrelated); **sensitivity** (of the patients worth treating, the share who were treated); **specificity** (of those not worth treating, the share left alone); **net benefit** (the benefit a rule gives, less the treatment's cost, averaged over every patient); **SE** (standard error: how far an average over trials could be off by chance alone).

> 📈 *(central figure)*

<sub>P2 · decide · `31_deployment_trust/10_uplift/01_uplift_heterogeneous_treatment_effects.ipynb`</sub>

### Target Trial Emulation

Every patient here is made up by a program, the **generator**, whose rules for who comes to harm are known; that is what lets the true effect be worked out and set beside what the record says. The anticoagulants are warfarin, a DOAC (a newer tablet such as apixaban) and LMWH (an injection). A **target trial** is the trial nobody will run, written down anyway as a protocol: who may join (**eligibility**), what each group is offered (**strategies**), the moment each patient's clock starts (**time zero**), how long they are followed, and what counts as the **outcome**, here an adverse event, as the generator defines it, within 12 months. **Emulation** is reading the prescribing record as if it were that trial.

Think of a ward sister checking, from last year's notes, whether a new dressing heals pressure sores. A fair trial starts each patient's count on the day the dressing was chosen. Suppose instead she counts from admission and calls a patient "new dressing" because it went on in week three. That patient had to reach week three with the sore no worse to be counted at all, and anyone whose sore worsened before then is counted as "old dressing". Those weeks are **immortal time**: the new dressing looks better without doing anything. Starting eligibility, the choice and follow-up at one moment, as a trial does, removes them.

What a trial does with a coin, a record cannot. In this notebook's assumed world, prescribers gave NSAIDs less often to patients already on many medicines, and those patients more often held harmful pairs anyway (pairs the generator makes cause the event, such as an opioid with a benzodiazepine). That mixing of who got the drug with who was at risk is **confounding**. A patient's **propensity score** is the chance, given the facts on record at time zero, that a patient like them was given the NSAID. An **inverse probability weight**, 1 divided by the chance of what did happen to them, lets each patient count for the similar patients who were treated the other way, so the two groups match on those facts. It cannot match them on facts the record lacks.

Words used later: a **risk** is the share of patients with the outcome; the **risk difference** is the risk with the NSAID minus the risk without; **SD** is the usual spread of a measure; a **standardised difference** is the gap between two groups' averages on one fact, in SDs, near 0 when they are alike; **SE** (standard error) is how far an average could be off by chance; a **95% interval** is the estimate give or take about two SEs; **effective patients** is how many equally counted patients a weighted group is worth; a **draw** is one fresh set of 10,000 patients from the generator.

> 📈 *Visit up to {GAP} months in: time zero at month 0 read {mean.misaligned[GAP]:.3f} against the trial*

<sub>P3 · explain · `31_deployment_trust/11_target_trial/01_target_trial_emulation.ipynb`</sub>

## 32 — Clinical Language Models

### Subword Tokenisation — BPE

Picture a ward clerk who types up handwritten notes with a box of rubber stamps. At first there is one stamp for each letter and digit in the notes, and another for each one that ends a word there. Every evening the clerk goes back over the whole pile, finds the two stamps that sit side by side most often, say "e" then "s", and has a new stamp made that prints both at once. Each new stamp is a *merge*; the box of stamps is the *vocabulary*; each print in a typed note is a *token*, or *piece*. A word typed thousands of times soon has a stamp of its own, such as "presents"; a rare word waits its turn; once every word the clerk has typed has its own stamp, no pair is left and no new stamp can be made. A word the clerk has never met is still typed with whatever stamps fit, except an ending no stamp was made for: no word typed so far ended in "p", so the "p" that ends "cp" (chest pain) is left out. The stamps are chosen by how often letters sit together, not by what words mean. A model that reads the typed notes learns what each stamp goes with, urgent or routine, only from the notes it was shown: a stamp those notes never used teaches it nothing, and a stamp borrowed from other words brings what it learnt from those words. When stamps always turn up together in the notes, the model cannot tell which of them carries the meaning, and how it shares the credit among them is a setting the builder chose, not something the notes taught.

> 📈 *Drug names no training note used, at 300 merges: {pp[*

<sub>P4 · explain · `32_clinical_language/01_tokenisation/01_subword_tokenisation_bpe.ipynb`</sub>

### In-Context Learning

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Three examples acted like moving the networks\*

<sub>P1 · predict · `32_clinical_language/02_in_context/01_in_context_learning.ipynb`</sub>

### Retrieval-Augmented Generation — Retrieval & Faithfulness

**Retrieval-augmented generation (RAG)** is an open-book answer. A triage note comes in; a *search* finds the guideline paragraph that should cover it; a *reader*, here a small *language model* (a program that reads text and writes the word that comes next; this one writes a single word, the answer), answers from that paragraph: how many patients in a hundred like this one need urgent care. That gives two places to go wrong, each checked on its own. The search can hand over the wrong paragraph: **recall at 1** is the share of notes whose right paragraph came first (recall at 3, among the first three). The reader can answer from somewhere other than the page: an answer is **faithful** when it gives the figure printed on the page in front of it, whether or not that page is the right one.

*Keyword search* (BM25) scores each paragraph by the words it shares with the note; a word found in few paragraphs counts for more, and long paragraphs are marked down. *Embedding search* (latent semantic analysis, LSA) first draws a map from thousands of untagged notes, on which words that turn up in the same notes point the same way ("swelling" with "fell" and "ankle"). It places the note and each paragraph on the map and hands over the paragraph pointing most nearly the note's way (the highest *cosine*: 1 for the same direction, 0 for unrelated), whether or not they share a word. *k* is how many directions the map keeps.

A reader that has learnt the guideline by heart gives the same answers as one that reads it, so checking answers against the guideline as written cannot tell the two apart. So the readers are also handed pages whose answers we control: the right paragraph with another group's figures moved into it (an *edited page*), and wrong paragraphs, as written or edited. The three readers are the same small model taught on different practice pages: the guideline *as written*; copies with the figures *shuffled* between paragraphs; and shuffled copies in which a third of the pages were wrong and the answer was "not covered" (the reader that *refuses*). Each answer comes with the reader's own probability for it, its *sureness* (printed as "chance"). The **AUC** asks whether sureness tells right pages from wrong: it is the chance that an answer from a right page was surer than one from a wrong page (0.5 is a coin toss).

*Sensitivity* is the share of urgent patients flagged; *specificity*, the share of routine patients not flagged. Everything is repeated on five separate sets of patients (*draws*); the *standard error* (SE) says how far an average over them could move by chance.

> 📈 *(central figure)*

<sub>P1 · predict · `32_clinical_language/03_retrieval_generation/01_retrieval_augmented_generation_retrieval_faithfulness.ipynb`</sub>

### Vector Search — HNSW

A **guideline index** here is a large pile of short guideline passages, each filed under one complaint, its **section** (cardiac, respiratory, neurological, abdominal, musculoskeletal, minor illness). To find the passages that read most like a triage note, the note and every passage are turned into a list of 32 numbers, a point on a map (a *vector*), drawn so that texts using words that tend to turn up together land close to each other. The **distance** between two points says how unalike two texts are; the nearest passages count as the best matches. **Exact search** measures the distance from the note to every passage and keeps the ten nearest. It never misses one of the ten nearest, but its work grows with the index: one **distance computation** (one note compared with one passage) for every passage.

**HNSW** (*hierarchical navigable small world*) searches a **graph**: here, the passages and the signposts between them, called **links**, each passage pointing to a few passages near it, like towns joined by roads. It searches by asking the way instead of knocking on every door. A search starts at one fixed passage, the *entry point*, measures the passages its links point to, moves to whichever is nearest the note, and repeats until no link leads nearer. Every passage sits on the bottom **layer**; a few also sit on higher layers, with long-distance links, like motorways above A-roads above lanes, so the search crosses the map in a few big steps before walking the lanes. A passage keeps up to **M** links on each higher layer it sits on, and up to twice that on the bottom layer. On the bottom layer the search keeps two lists. The **shortlist** holds the nearest passages found so far, at most **ef** of them (the *search breadth*); the *to-open list* holds the passages that have joined the shortlist but whose links have not yet been read. While the shortlist has room, every passage measured joins both lists; once it is full, a passage joins only if it is nearer than the farthest one on the shortlist, which it then pushes off the shortlist (if that one is still on the to-open list, it stays there). Each step takes the nearest passage off the to-open list, reads its links, and measures the passages they point to that it has not yet measured on this layer. The search stops when the nearest passage left on the to-open list is farther than every passage on the shortlist, which can happen only once that passage has been pushed off. A longer shortlist costs more distance computations, and here missed fewer passages (Experiment 1). When the index is built, each new passage finds its neighbours with a shortlist of its own, the *build shortlist*.

**Recall at 10** is the share of exact search's ten nearest passages that the fast search also returned: 1 means all ten, 0 means **none of the ten**. The fast search can fail in a way exact search cannot: it stops wherever no link points nearer the note, even if the nearest passages lie in another part of the map, like a walker who reaches the bottom of the wrong valley. Each result is repeated on five **draws** (a fresh index and 1,000 fresh notes each); the **standard error** (SE) says how far an average over the draws could move by chance.

> 📈 *(central figure)*

<sub>P4 · decide · `32_clinical_language/04_vector_search/01_vector_search_hnsw.ipynb`</sub>

### Structured Extraction & LLM Evaluation

**Structured extraction** is a ward clerk copying a triage note onto a form, box by box: the patient's age, the symptoms, when they started (the *onset*) and the closing finding ("obs stable", "looks unwell" and so on). Here the clerk is a small **language model**, a program that learns from examples to write the next word; it fills the form one word at a time. We wrote the notes ourselves from a fixed pattern, so we know exactly what each one says (the **known contents**), and every box is plainly right or wrong. **Agreement** is the share of notes in which a box matches.

A box the note does not fill should say "not stated". To test that, we take a note and leave one thing out: its age, its onset or its finding. Writing "not stated" there is right (the model *abstains*); writing a value is **inventing** it, what is often called hallucinating. Each word the model writes comes with its own chance for that word, its **sureness**. A **sureness bar** sends any box below the bar to a person, marked "unsure", instead of filling it. The **AUC** here is the chance that an invented value was written less surely than a right one: 1 means always, 0.5 a coin toss.

Kalai and colleagues argue that models invent because they are marked like an exam in which a blank scores the same as a wrong answer, so a guess never loses. A **confidence target** changes the marking: a right box scores 1, "unsure" scores 0, and a wrong box loses marks (nine of them at a target of 0.9), so a box is worth filling only when the chance of being right is above 0.9.

Three models were each taught on 1,000 notes paired with their correct forms. A model's settings start as random numbers (its **starting point**); teaching then adjusts them, 64 examples at a time, taken in a shuffled order, so two models taught the same way can end up different. **A** saw only complete notes. **B** saw the same notes, from the same starting point, with some ages and some onsets left out and "not stated" in those boxes. **J** was taught as B was, on other notes and from another starting point. J is the **automatic judge**: it reads the note itself and passes a box of another model's form when its own form says the same. We mark the judge against the known answer as one marks a screening test: **sensitivity** is the share of wrong boxes it flags, **specificity** the share of right boxes it passes. Everything is repeated five times, each time with new notes, a new starting point and a new shuffle (a *draw*); the **standard error** (SE) says how far an average over the draws could move by chance.

> 📈 *Invented: A {v[0]:.3f}, {v[2]:.3f}, {v[4]:.3f}; B {v[1]:.3f}, {v[3]:.3f}, {v[5]:.3f}*

<sub>P1 · predict · `32_clinical_language/05_extraction/01_structured_extraction_llm_evaluation.ipynb`</sub>

### Knowledge Distillation

An experienced triage nurse at a base hospital (the *teacher*) is training a medic who will work forward (the *student*). The medic could learn from the outcome book, which says for each past casualty whether they turned out *urgent* or *routine*. Or the medic could sit beside the nurse and hear, note by note, "about seven in ten like this turn out urgent". One outcome says how one coin landed; the nurse's figure says how the coin is weighted, so each note teaches more. *Knowledge distillation* teaches a small computer model the second way.

A *model* here reads a triage note and gives a *chance* of urgent between 0 and 1. The teacher is a large model, a *transformer*, which reads the words in order and lets each word look at the others; it has 109,506 *weights*, the numbers a model learns, and it learnt from 20,000 past notes and their outcomes, the *records*. A student is a small model that sees only which words a note holds and the patient's age. Its *width* is its number of *hidden neurons*, small units that each add up the inputs and pass a number on; with none it is *logistic regression*, a single weighted sum turned into a chance. A weight takes 4 bytes of memory, so 1,000 weights take about 4 *kilobytes* (KB). Students learn from other notes, either from those notes' records, 1 for urgent and 0 for routine (*hard labels*), or from the teacher's chance for each note (*soft labels*). Two more kinds of label help read the result: *coin tosses*, a 1 or 0 drawn at random with the teacher's chance (what the teacher knew, without its softness), and the *true chances*, a perfect teacher that only made-up data can offer. *Training* nudges a student's weights, starting from small random numbers, a handful of notes at a time, so that its chances move towards its labels. A fifth of its notes is *held back* from training; their records choose how big each nudge is and which version of the student to keep, in the same way for every student.

A casualty is *flagged* for urgent evacuation when the chance is 0.25 or more: missing an urgent casualty is assumed to cost as much as three needless evacuations, and at 0.25 the two risks balance. A *wrong call* is a flag, or a missing flag, that the true chance would not have made. The *expected cost* counts 3 for each urgent casualty not flagged and 1 for each routine casualty flagged, per 1,000 casualties; flagging everyone costs 567.6, and a model's *saving* is how far below that it comes. *Sensitivity* is the share of urgent casualties flagged; *specificity*, the share of routine casualties not flagged. *AUC* is the chance that, of one urgent and one routine casualty, the model gives the urgent one the higher chance, a tie counting as half: 0.5 is guessing, or giving every casualty the same chance, 1 is perfect. In a *mass casualty* only a tenth, or a fifth, of casualties can go: those with the highest chances.

The notes are synthetic: a program (the *generator*) writes them by rules we know, so each casualty's *true chance* of being urgent is known. It is set only by the complaint (cardiac, neurological "neuro", respiratory, abdominal, musculoskeletal "msk", or minor) and by whether the patient is over 70, which makes 12 *risk groups*, and every model is marked against the true chances rather than against one roll of the dice. A model's *group error* is how far its average chance for a risk group sits from the true chance; its *single-note error* is the rest, note by note. A *slope* of 1 means a student's error moves one for one with the teacher's, 0 not at all, above 1 further; *r*, the correlation, is 1 when the two sets of errors line up exactly and 0 when they are unrelated. A student taught on records never sees the teacher's chances, so its slope shows the errors both kinds of model make anyway; a student taught on the teacher's chances whose slope is larger has copied the difference. Everything is repeated on five *draws*, each with fresh notes to learn from and fresh starting weights, all marked on the same 10,000 test notes; the *SE*, standard error, says how far an average over draws could move by chance.

> 📈 *A {NW(8)}-weight student taught on the teacher*

<sub>P5 · decide · `32_clinical_language/06_distillation/01_knowledge_distillation.ipynb`</sub>

### Vision-Language Retrieval — CLIP-Style

_(plain paragraph not yet written — teach-back pending)_

> 📈 *All marked: {e3(1.0, *

<sub>P1 · predict · `32_clinical_language/07_image_text/01_vision_language_retrieval_clip_style.ipynb`</sub>

## 33 — Agents, Simulators and Foundation Models

### Agent Evaluation & Harness Design

A ward sister wants to stop checking every observation chart a new healthcare assistant fills in. She can check two ways: is every box filled in, a quick check of form, and are the readings right, a slow check of content. Here the assistant is the **agent**, an AI program that does a whole task on its own: it writes each notebook, a teaching document of text, code and results, and hands it back. The **harness** is the set of checks around it. The quick check is the **gates**, small programs that test a notebook's structure each time it is handed back; the slow one is the **reviewer**, a second AI that reads it for named faults. Each fault it names is a **finding**; the agent gets one **revision** to fix them, and a finding still there afterwards **stands**. Until 22 Dec 18:28 the reviewer named at most three faults per reading and read the whole notebook both times (**cap 3**); after, up to six at the first reading, and the second read only what the revision changed (**cap 6**).

A run with no fault found is **clean**; the **failure rate** is the share that are not. Ten clean charts in a row do not show that the assistant never errs. They show only that error rates above a ceiling, the **95% bound**, would rarely produce them: less than 1 time in 20. Likewise, an **exact 95% interval** around a share is the range of true shares the record does not rule out. After 10 clean in a row the bound is 0.259; after 3, 0.632. Faults count too: with 5 faulty charts in 10 the ceiling is 0.778, and a clean stretch of 3 among them does not lower it. Getting it below 0.05, 1 in 20, takes 59 in a row, counted from a start fixed in advance. Waiting for a **streak**, an unbroken run of clean results, is a trap: an assistant who errs 1 time in 20 shows 59 in a row somewhere in 205 charts with chance 0.370. Stopping the checks saves time but lets faults through, so it pays only if the faults checking would have put right cost less than the checks saved. Last, **pass@k** is the chance that at least one of k tries is clean, which helps only if someone picks the good one; **pass^k**, the chance that all k are clean, is what an agent left alone needs. A task done right with chance 0.5 has pass@2 = 0.75 but pass^5 = 0.0312.

> 📈 *Every failure counted, the record bounds failure below {BD[names[0]][3]:.3f}\n(gates), {BD[names[1]][3]:.3f} and {BD[names[2]][3]:.3f} (reviewer, after revision and at round 1);\nthe longest clean streaks alone would give {fb(STK[names[0]])}, {fb(STK[names[1]])} and {fb(STK[names[2]])}*

<sub>P4 · decide · `33_agents_foundation/01_agent_evaluation/01_agent_evaluation_harness_design.ipynb`</sub>

### Learned Simulators Against a Hand-Built One

Before sending a vehicle on a plan nobody has tried, a planner would like to try it on a **simulator**: a stand-in for the ground that says, for a vehicle on a given square heading a given way, where it ends up and how likely it is to be hit. Three are built here from one **event log**, the record of past casualty journeys from the point of injury (P) to Role 2. The **counts** simulator reads the log literally, like a logbook: for each square and direction it repeats what happened on the trips that went that way, and is silent about any square and direction no trip took. The **hand-built** simulator is the map, which says where every move leads, plus one number from the log: the share of entries into squares under fire that ended in a hit. The **network** is a small neural network, a program that tunes many internal settings until it reproduces the log as closely as it can; like an apprentice who has read the logbook, it answers for every square and direction, including those never driven, by likeness to those that were. Its settings begin at random, so training it again on the same log from another random **start** can give another answer. The log here is synthetic: a program, the **generator**, made it by playing out rules fixed in advance, and those rules are the **answer key** each simulator is scored against; of the three only the hand-built sees any part of them, the map. **Total variation** is how far apart two forecasts are: the share of chance that would have to move to turn one into the other, from 0 (the same) to 1 (nothing in common). **One move ahead** is that distance for a single move, averaged over the moves of a journey; the **whole journey** is the distance between where the two put the casualty after 24 moves: still on the ground, at Role 2, hit, or, for the counts, beyond what the log can say (**no answer**). A **what-if** is a question about a plan the log never recorded. Here **casualty 1** makes the usual journey, P to Role 2; **casualty 2**, reported at P too, needs one more vehicle sent forward from Role 2 to fetch them. Role 1, the aid post on the map, plays no part. The **call** is whether to send that vehicle: sending pays when its chance of bringing casualty 2 in on time, divided by the chance its crew is hit, is larger than the **worth** of a crew hit, how many casualties brought in a planner judges one crew hit to cost; the worth equal to that ratio is the **break-even**. A **wrong call** is one the answer key would not make: holding when sending pays, or sending when it does not.

> 📈 *Whole journey, 10 to 10,000 journeys: network {E3[*

<sub>P5 · decide · `33_agents_foundation/02_learned_simulators/01_learned_simulators_against_a_hand_built_one.ipynb`</sub>

### Tabular Foundation Models Against Gradient Boosting

There are two ways to get a risk score from a small table of past patients. *Tuned boosting* is like a new registrar who works out the rules from this clinic's records alone: it grows small decision trees (flowcharts of yes/no questions on the measurements) one after another, each correcting the errors of those before, and it sets its own dials (how deep each tree, how big each step) by practising on part of the records and marking itself on the rest (*cross-validation*). A *pretrained model* is like a locum who studied 144,000 made-up tables of patients before arriving and never changes what was learnt: handed this clinic's table, the locum reads it beside each new patient and gives that patient a chance of the disease straight away. Nothing is fitted to the table, so the locum is only as good as the likeness between the made-up tables and real ones. The made-up tables come from a recipe, the *prior*: from 1 to 16 measurements, an outcome whose log-odds (defined below) follow them along a straight line, a smooth curve or a few cut-offs, a weak or a strong link, a rare or a common outcome. The locum reads by *attention*: for each new patient it gives every past patient a share of its attention (the shares add up to 1) and blends what they hold, their outcomes included, in two rounds (*blocks*). A big share does not make that past patient's outcome count most: in the by-hand example, the outcome that moved a new patient's risk most belonged to the patient with the fourth-largest share of eight. *Logistic regression*, the third model, adds up each measurement times a weight fitted to the table; that total, the *log-odds*, is then turned into a chance between 0 and 1. A charge on large weights (the *penalty*) stops a few patients pushing a weight too far; its size is set as boosting's dials are, by cross-validation on the same parts of the records, and a copy with the charge fixed at 1 is marked beside it.

All three are marked on 20,000 new patients against the *true risks* known to the generator (the program that made these synthetic patients), the answer key, so luck in who fell ill does not count. The *AUC* is the chance that a patient with the disease is ranked above one without it: 0.5 is a coin toss, 1 is perfect. *Log loss* is the average surprise at the outcome; it is low only when patients are ranked well *and* their chances are right. *Sensitivity* is the share of patients with the disease who are referred, *specificity* the share without it who are not. A risk is *calibrated* when it can be taken at its word: of patients told 0.2, about 2 in 10 have the disease. The *calibration slope* is 1 when risks are calibrated, above 1 when they are squeezed toward the average (too timid), and below 1 when they are spread too far (too bold). Each gap between two models is given with its *SE* (standard error): roughly how far the gap would shift on another set of tables of the same size, so a gap not much larger than its SE could be chance.

> 📈 *AUC, networks minus boosting: {gs(25, *

<sub>P1 · predict · `33_agents_foundation/03_tabular_foundation/01_tabular_foundation_models_against_gradient_boosting.ipynb`</sub>

### Time-Series Foundation Models

Each forecaster reads a patient's last 48 hourly heart-rate readings (the *window*) and writes five lines for each of the next 24 hours: a *middle line*, which half the readings should fall above and half below, and lines that 10%, 25%, 75% and 90% of readings should fall below. Between the 10% and 90% lines lies the *80% band*, which should hold four readings in five.

The *pretrained forecaster* is like a locum who, before ever setting foot on a ward, studied 200,000 made-up charts: wavy lines drawn by a program, some with a repeating cycle, some with a slope that can bend, a few with a sudden step or a wild single reading, all with jitter. None is a heart rate. Shown a patient's window, the locum writes the lines at once and never changes what was learnt: it is used *zero-shot*. First the window is re-expressed as distances from its own average, in units of its own spread (its SD, standard deviation), so that any measurement in any units looks alike; the lines are turned back into beats per minute (bpm) at the end. The window is read in eight *patches* of six hours, and each patch is weighed against every other (*attention*) before the lines are written. Three such forecasters were trained from different random starting points (*starts* 0, 1 and 2), to show how much the start matters.

The *seasonal rule* is the yardstick in the question: this hour tomorrow will read what this hour read today, with a band set by how far that rule missed inside the window itself. The plainest rivals are two *linear maps*: each line for each hour ahead is a weighted sum of the 48 readings, on the window's own scale. One learnt its weights from the same made-up charts as the locum, so the two differ only in how they combine the readings; the other learnt them from 160 past patients, as a ward might from its own records.

All are marked on 400 new patients, 99 of whom deteriorate: their heart rate climbs 28 bpm over 12 hours, goes on to 42 bpm above its usual level at 18 hours, and stays there. The patients come from a *generator*, a program whose rules are known, so each patient's *answer key* can be drawn: the generator's own average path, which knows the patient's usual level and when the rise starts. Its misses are the hourly noise alone, the least any forecaster can expect on average. *Middle-line error* is the average size of a middle line's miss, in bpm. *Pinball loss* scores all five lines at once. Every line pays for every reading, by the distance between them, at one price for readings above it and another for readings below: the 90% line pays nine times as much for a reading above it as for one below, so it costs least where nine readings in ten fall below it. A band drawn far too wide still pays for every reading inside it, so it scores worse than one drawn about right. A band's *coverage* is the share of readings that fell inside it. An *SE* (standard error) is roughly how far a figure would move with another 400 patients; one patient's hours move together, so it is worked out patient by patient.

> 📈 *Over 24 hours: seasonal rule {cm(S[SEAS][*

<sub>P4 · predict · `33_agents_foundation/04_series_foundation/01_time_series_foundation_models.ipynb`</sub>

### Science About This Repo, Extended — Builder Errors & Reviewer Agreement

_(plain paragraph not yet written — teach-back pending)_

> 📈 *Two blind reviews of the same {n} notebooks: the same check in the same cell, kappa {KC[*

<sub>P4 · explain · `33_agents_foundation/05_repo_science/01_science_about_this_repo_extended_builder_errors_reviewer_agreement.ipynb`</sub>
