# Day 5 — Your learning system + Week 1 review

> **Month 1 · Week 1 · Session 5 of 120** · ~2 hours
> **Prerequisites:** Days 1–4 (your `ml-lab` repo, the Day 4 exploratory data analysis (EDA) script and plots)
> **You will leave with:** a study system you'll use for the next 115 sessions (spaced repetition, retrieval practice, the Feynman check, a paper-reading method), a NotebookLM notebook for Week 1, rules for using GitHub Copilot without short-circuiting your learning, and a written EDA report on the continuous integration (CI) runs dataset.

## Learning objectives

- **Explain** why retrieval practice and spaced repetition beat re-reading, and apply both to this course.
- **Use** the Feynman technique and the three-pass method to study a concept or a paper.
- **Configure** a NotebookLM notebook for the week with the right sources and prompts, and state its limits.
- **Decide** when to use GitHub Copilot while learning, and when to turn it off.
- **Write** an EDA report in which every claim is backed by a number from rerunnable code.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Retrieval quiz across Days 1–4 |
| 0:10–0:40 | Learn | How to learn a technical field fast; NotebookLM; journal; Copilot as a study tool |
| 0:40–1:45 | Build | Set up NotebookLM + week challenge: the EDA report |
| 1:45–2:00 | Reflect | Week 1 self-assessment + journal |

## Warm-up (10 min)

Answer from memory, *without looking anything up*. Struggling to recall is the point; it's
today's first technique in action.

1. Give the two parts of a model and the eight lifecycle stages.
2. What does `uv sync --locked` do in CI, and why `--locked`?
3. What shape does `(4,) - (4, 1)` produce, and why is that dangerous?
4. Name three findings from yesterday's EDA, each with its number.

<details>
<summary>Answers</summary>

1. Architecture + weights. Problem framing → data → training → evaluation → packaging → serving →
   monitoring → retraining.
2. Installs exactly what `uv.lock` specifies; `--locked` fails if the lockfile is out of date with
   `pyproject.toml`, so CI tests exactly what's committed.
3. `(4, 4)`, with no error: every pairwise difference. A loss computed on it looks plausible and is
   wrong.
4. Any three of: 22.2% failure rate (77.8% "always pass" baseline); `lines_added` skew 11.5 → 0.17
   after `log1p`; `cache_hit` 7.2% missing; Windows 32.8% vs Ubuntu 19.7% failure rate; Dependabot
   31.5% vs `main` 17.4%; late-night runs 25.5% vs 20.5%; `build_duration_sec` gives 95.9% accuracy
   from one threshold (suspicious).

</details>

## Learn (30 min)

### Learning a new field as an experienced engineer

You already know how to learn: you've picked up new languages, clouds and orchestration systems.
Machine learning (ML) is different in two ways that matter for study habits. It has a larger **conceptual** core
(statistics, linear algebra, optimization) that you can't look up mid-task the way you look up an
application programming interface (API) flag, and its failures are silent (Day 1), so shallow understanding doesn't show up as an
error message. It shows up as a model that's quietly wrong. The techniques below are the
best-supported findings from learning science, adapted to this course.

### Retrieval practice: test yourself, don't re-read

**Retrieval practice** means pulling information *out* of memory (answering a question, writing
an explanation, solving a problem) instead of putting it back *in* by re-reading. The effort of
recall strengthens memory far more than review does, even when you get the answer wrong and then
check it. Re-reading feels productive because the text becomes familiar, but familiarity isn't
recall: you recognize "broadcasting" on the page without being able to state the rules.

In this course retrieval is built in: every session opens with a **warm-up** quiz on the previous
one and closes with **check your understanding** questions. Use them properly: answer in writing
*before* opening the `<details>` block.

### Spaced repetition: review just before you forget

Memory decays along a **forgetting curve**. Each successful recall resets it with a slower decay,
so reviews can be spaced further apart: 1 day, 3 days, a week, three weeks. **Spaced
repetition** schedules reviews at those growing intervals. Flashcard apps such as
[Anki](https://apps.ankiweb.net/) do the scheduling for you.

How to use it here without it becoming a chore:

- Make cards only for things you need to *recall instantly*: definitions ("what is lift?"),
  rules ("broadcasting: align from the right; equal or 1"), commands (`uv sync --locked`), and
  numbers that anchor intuition ("float32 ≈ 7 significant digits").
- Phrase cards as questions, one fact per card. Your journal's "retrieval questions for future
  me" section is your card source.
- Five to ten minutes a day, ideally at the start of each session. The review checkboxes in the
  journal template (+1, +3, +7, +21 days) are a lightweight alternative if you don't want an app.

### The Feynman technique: find the gaps

The **Feynman technique**: explain the concept in plain language to someone who doesn't know it;
wherever you get vague, reach for jargon or wave your hands, you've found a gap; go back to the
source, fix it, and explain again. The "In my own words" section of your journal template is a
Feynman check. Explaining to a platform-engineer colleague is a good target audience: they're
smart and technical but will ask "what does that actually mean?"

A quick self-test: if you can't explain an idea *without* the word that names it ("broadcasting
is when it broadcasts"), you don't have it yet.

### Interleaving and building: what you already do right

Two more effects work in your favour. **Interleaving** (mixing topics rather than doing one in a
block) feels harder but improves your ability to pick the right tool. The weekly reviews and the
monthly capstones interleave on purpose. And **generation** (producing an answer or code
yourself before seeing one) beats reading a worked example. That's why every lab says "write it
yourself, peek at the reference when stuck".

### Reading ML papers: the three-pass method

From Month 2 onwards you'll read papers (backpropagation, attention, LoRA, quantization). S.
Keshav's [*How to Read a Paper*](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf) gives a
three-pass method that works well for engineers:

```mermaid
flowchart LR
  P1["Pass 1 (5–10 min)<br/>Title, abstract, intro,<br/>headings, conclusion,<br/>glance at references"] --> D1{"Worth more time?"}
  D1 -- no --> Stop["Stop: you know what it is<br/>and whether it matters"]
  D1 -- yes --> P2["Pass 2 (up to 1 hour)<br/>Read the body, study figures<br/>and tables, skip proofs,<br/>note unread references"]
  P2 --> D2{"Need to use or<br/>implement it?"}
  D2 -- no --> Sum["Summarize the main<br/>thrust with evidence"]
  D2 -- yes --> P3["Pass 3 (hours)<br/>Virtually re-implement it:<br/>challenge every assumption"]
```

After the first pass you should be able to answer the "five Cs": **Category** (what kind of
paper: a new method, a measurement, a system description?), **Context** (which other work it
builds on), **Correctness** (do the assumptions look valid?), **Contributions** (what's new?),
and **Clarity** (is it well written?). For ML papers, add two questions of your own: *what data
and compute did they use*, and *what's the baseline they beat?* A large improvement over a weak
baseline is a common pattern.

You'll practise on *Hidden Technical Debt in Machine Learning Systems* (linked on Day 1) in the
Build section today: a first pass only.

### NotebookLM: a study partner grounded in your sources

**NotebookLM** is Google's artificial intelligence (AI) research and study tool. You create a *notebook*, add *sources*
(documents, web pages, videos), and then chat with an assistant that answers **only from those
sources**, with inline citations you can click to see the exact passage. It can also generate
study material from them. In July 2026 Google renamed the product **Gemini Notebook**; it now
lives at [notebook.google.com](https://notebook.google.com), and the old notebooklm.google.com
address still works. This course keeps calling it NotebookLM.

What it can do (as of this writing; check the
[help centre](https://support.google.com/gemininotebook/answer/16215270?hl=en) for changes):

| Capability | What you get | How to use it in this course |
| --- | --- | --- |
| Chat with citations | Answers grounded in your sources, each claim linked to a passage | Ask "why" questions about a session; click citations to verify |
| **Audio Overviews** | A podcast-style discussion of your sources in one of several formats (Deep Dive, Brief, Critique, Debate), with an interactive mode where you join by voice and ask the hosts questions | Listen on a commute to preview the week, or review it afterwards |
| **Video Overviews** | Narrated slide-style videos generated from your sources, with options for format and focus | A visual summary of a tricky session |
| **Mind maps** | An interactive map of the main topics and how they connect | Check whether your mental model of the week matches |
| Reports | Study guides, briefing documents, frequently asked questions (FAQs) | A one-page study guide per week |
| **Flashcards and quizzes** | Generated flashcards and multiple-choice quizzes from your sources | Retrieval practice and spaced repetition material |
| Other outputs | Data tables, slide decks, infographics | Optional |

Sources it accepts include PDF (Portable Document Format) files, Markdown (`.md`), plain text, Word documents, Google
Docs/Slides/Sheets, CSV (comma-separated values) files, web URLs, public YouTube videos, audio files, images and pasted
text. Each source can be up to 500,000 words or 200 MB. You can also steer most generated outputs
with a short prompt (for example, "focus on broadcasting and dtypes").

Limits to plan around:

- **Per-notebook source cap.** On the free tier, 50 sources per notebook and 100 notebooks (paid
  plans raise both). Usage of chat and generation features is also limited and refreshes over
  time.
- **Notebooks are isolated.** A notebook can't see another notebook's sources, so cross-week
  questions need the sources in one notebook.
- **Sources are snapshots.** An uploaded file is a copy. If a session file changes, re-upload it.
- **Grounded doesn't mean correct.** NotebookLM can still misread a source, merge two ideas,
  or overstate a claim, and Audio Overviews simplify. Treat every answer as a pointer to a
  passage and **click the citation**. If a claim has no citation, it isn't from your sources.
- **Only as good as the sources.** It doesn't know the parts of ML that aren't in your notebook,
  and it can't run code. The labs are where you check that you actually understand something.
- **Privacy.** Don't upload your employer's confidential data or code to a personal account.

### Recommended notebook structure

Use **one notebook per week** (the Month 1 README recommends the same), named consistently:
`ML Eng · Month 1 · Week 1`, `ML Eng · Month 1 · Week 2`, and so on. One per week keeps each
notebook focused, so answers and Audio Overviews stay on topic, and it stays far below the source
cap. At the end of each month, create an extra **month review** notebook with the four weekly
bundles (see below) plus your journal entries: that's the one place where cross-week questions
work.

What to add to each weekly notebook:

1. **The five session files** for the week, uploaded as `.md` files. Either clone the repository
   and use **Add source → Upload files** on
   `course/month-01-foundations/week-01-orientation-and-tooling/day-00*.md`, or upload one
   **bundle** file that today's lab generates (all five sessions in one source, each under a
   `Source:` banner, so citations still tell you which day a passage came from). Mermaid
   diagrams arrive as code text; NotebookLM won't draw them, but it can still read them.
2. **The best two or three Further reading links** from the week, added as web URLs.
3. **Your own journal entries** for the week (from `ml-lab/journal/`). Asking "what did I find
   confusing this week and is it explained in the sources?" is one of the most useful prompts there
   is.
4. Optionally, the reference lab scripts (`.py` files can be uploaded as text by renaming them to
   `.txt`, or by pasting them).

Prompts that work well, alongside the ones at the end of each session:

- "Quiz me with 10 questions on this week, mixing all five days. Don't show answers until I reply."
- "Here is my explanation of broadcasting: <paste>. Using only the sources, what's wrong or missing?"
- "Make a study guide for Week 1 with key terms, one-sentence definitions and the source for each."
- "Which concepts from this week will matter most for building and deploying models later? Cite
  where each is introduced."
- "Generate flashcards for every term in the New terms sections." (Then move the good ones to
  your spaced-repetition deck.)

### The learning journal habit

Your `ml-lab/journal/` folder (created on Day 2) is your long-term memory for this course. Every
section of `journal/TEMPLATE.md` maps to a technique above:

| Journal section | Technique |
| --- | --- |
| In my own words (Feynman check) | Feynman technique |
| Three things I learned | Retrieval (write them from memory, *then* check) |
| Infra analogy, and where it breaks | Elaboration: connecting new ideas to what you know, then testing the connection |
| What confused me / open questions | Gap tracking; feed these to NotebookLM and to the next warm-up |
| What I built + key numbers | Evidence; your portfolio grows a commit at a time |
| Retrieval questions for future me | Source for flashcards |
| Review schedule | Spaced repetition |

Keep entries short: ten minutes at the end of each session. Committing them to Git gives you a
searchable record, and at the end of the course, a visible history of how you learned.

### GitHub Copilot as a study tool, and its pitfalls

You'll use **GitHub Copilot** throughout this course; it's a core tool of modern engineering.
But a tool that writes code for you can also prevent you from learning to write it. The
**generation effect** above works in reverse: if Copilot generates every answer, you don't.

Rules of thumb:

- **Learn the concept yourself first.** In Learn and in the Build steps that say "write it
  yourself", attempt the code before asking Copilot. For Months 1–2 consider turning off inline
  suggestions for Python in your `ml-lab` workspace (VS Code: add
  `"github.copilot.enable": {"python": false}` to `.vscode/settings.json`) and using Copilot Chat
  deliberately instead.
- **Use chat as a tutor, not an answer key.** Good prompts: "Explain this error and what concept
  I'm missing, without fixing the code"; "Give me three test cases that would catch a broadcasting
  bug in this function"; "Quiz me on pandas groupby".
- **Verify everything.** Copilot can suggest outdated APIs (pandas 2 idioms that warn or fail in
  pandas 3, legacy `np.random.seed`), invent function arguments, or produce code that runs and is
  statistically wrong, such as computing a feature using information from the future. You
  can only catch that if you understand the concept.
- **Use it fully where you're already fluent.** Scaffolding a GitHub Actions workflow, writing a
  Dockerfile, plotting boilerplate: fine. That's where it saves you time without costing you
  learning.

The [GitHub Copilot documentation](https://docs.github.com/en/copilot) covers features and
[best practices](https://docs.github.com/en/copilot/get-started/best-practices).

## Build (65 min)

### Step 1 — Set up the Week 1 notebook (15 min)

Generate the bundle and the reference report (you'll use the report later, *after* writing
your own):

```bash
uv run python labs/week_01/day_005_week_review.py
```

Expected:

```text
bundled 5 session files, 20,214 words -> labs/week_01/output/notebooklm/week-01-sessions.md
wrote labs/week_01/output/day_005_eda_report_reference.md (540 words, follows template sections: True)
  failure_rate           0.222
  cache_missing_pct      7.200
  lines_added_skew       11.502
  duration_accuracy      0.959
  best_honest_accuracy   0.779
```

The reference solution is
[`labs/week_01/day_005_week_review.py`](../../../labs/week_01/day_005_week_review.py) with tests in
[`labs/week_01/test_day_005.py`](../../../labs/week_01/test_day_005.py).

**What just happened?** `bundle_markdown` concatenated the five session files into one Markdown
source of about 20,000 words, well under the 500,000-word limit. Notice that importing the Day 4
script ran it (it's a percent-format script that executes top to bottom), so the Day 5 script
silences its output: the "scripts vs modules" trade-off from Day 2 in practice. In Week 3 you'll
start putting reusable functions in a proper module instead.

Now:

1. Open [notebook.google.com](https://notebook.google.com) and create (or reuse from Day 1) the
   notebook **ML Eng · Month 1 · Week 1**.
2. Add sources: the bundle file (or the five `.md` files), your journal entries for Days 1–4, and
   the *Hidden Technical Debt in Machine Learning Systems* paper.
3. Open the notebook's guide or summary view and read what NotebookLM thinks the week is about.
   Does it match your understanding?
4. Generate one study aid: a **mind map**, **flashcards** or an **Audio Overview** (Audio and Video
   Overviews take several minutes to generate, so start one now and use it later).
5. Run the first prompt from the list above (the 10-question mixed quiz) and answer in the chat.

### Step 2 — First-pass read of a paper (10 min)

Do a Keshav **first pass** (no more than 10 minutes) of *Hidden Technical Debt in Machine
Learning Systems*. Write the five Cs in `journal/day-005.md`. Then ask NotebookLM: "Which of the
debts described in the paper did I see evidence of in the Day 4 EDA?" Check its citations.

### Step 3 — Week challenge: write the EDA report (35 min)

Write `ml-lab/reports/week-01-eda.md` from the template
[`labs/week_01/eda_report_template.md`](../../../labs/week_01/eda_report_template.md). It has
eight sections: question and context, data overview, target and class balance, data quality,
distributions and transformations, relationships with the target, suspicious findings and risks,
and hypotheses and next steps, plus an appendix of figures.

Rules:

- **Every claim has a number, and every number comes from your own Day 4 script.** If you
  need a number you haven't computed, add a cell to the script, rerun it, then write the
  sentence. Don't type numbers you calculated by hand or remember.
- **Write for a colleague who will build the model next week.** What should they do differently
  because of what you found?
- **Section 1 is the most important one.** "At what moment do we predict?" determines which
  columns are allowed. Section 7 follows from it.
- Keep it to 1–2 pages. Link or embed your plots (`![caption](../output/plot.png)` works if you
  commit them; otherwise list file names in the appendix).

When you've finished, and only then, compare with the reference:
`labs/week_01/output/day_005_eda_report_reference.md`. It is generated from the data by
`render_eda_report`, so its numbers can't drift from the code. Note anything you missed and
anything you found that it didn't. Then commit:

```bash
git add reports/ journal/ notebooks/
git commit -m "Week 1: EDA report and journal"
git push
```

### Step 4 — Test your workflow end to end (5 min)

Check that your `ml-lab` CI run for the push is green (`gh run list --limit 1`). If it's red,
read the log (`gh run view --log-failed`) and fix it: a red CI that you ignore in week 1 will be
ignored in week 10.

## Reflect (15 min)

### Week 1 self-assessment

Tick each item you can do **without notes**. Anything unticked goes into next week's warm-ups and
your flashcards; there's no shame in unticked boxes, only in pretending.

**Concepts**

- [ ] Explain the difference between a program and a model, and between training and inference.
- [ ] Name the four learning paradigms with one CI-flavoured example each.
- [ ] Draw the model lifecycle and map each stage to an infrastructure concept, plus three places the analogy breaks.
- [ ] Explain why 78.8% accuracy was unimpressive on Day 1.
- [ ] Explain why ML environments involve native libraries and platform-specific wheels.
- [ ] Explain what an array's dtype, shape and strides are, and predict views vs copies.
- [ ] State the broadcasting rules and predict the result shape of three shape pairs.
- [ ] Explain why vectorized code is fast and why that matters for graphics processing units (GPUs).
- [ ] Explain skew, class imbalance, lift and the difference between correlation and causation.
- [ ] Say why a feature that separates the classes almost perfectly is suspicious.

**Skills**

- [ ] Create a uv project, add runtime and dev dependencies, and explain what's in `uv.lock`.
- [ ] Run a percent-format script both as a script and cell by cell, and recover from hidden state.
- [ ] Register a Jupyter kernel and diagnose a notebook running the wrong Python.
- [ ] Write a GitHub Actions workflow that runs ruff and pytest with uv.
- [ ] Write vectorized NumPy code with no Python loops and assert shapes.
- [ ] Load, retype, group and aggregate a DataFrame and save plots to files.
- [ ] Write an EDA report where every number is reproducible.

**Habits**

- [ ] My `ml-lab` repo has five journal entries and a green CI run.
- [ ] I have a Week 1 NotebookLM notebook and used it for retrieval practice, checking citations.
- [ ] I have a flashcard deck (or review checkboxes) with at least ten cards from this week.
- [ ] I wrote today's lab code myself before using Copilot or the reference.

### Check your understanding

1. Why does re-reading a session feel productive but help less than answering its questions?
2. You can recite the definition of "lift" but can't explain why it's useful. Which technique
   exposes that gap, and what should you do next?
3. Give two reasons to use one NotebookLM notebook per week rather than one for the whole course.
4. NotebookLM tells you "`build_duration_sec` is a strong feature you should include". What do you
   do?
5. Name one situation where you'd deliberately not use Copilot this month, and one where you'd
   happily use it.

<details>
<summary>Answers</summary>

1. Re-reading builds familiarity (recognition), not recall. Retrieval practice forces you to
   reconstruct the idea, which strengthens memory and reveals what you don't know.
2. The Feynman technique: try to explain why lift is useful, in plain words, to a colleague. Where
   you stall, go back to the source (Day 4's groupby section), then explain again.
3. Answers stay focused on that week's material; generated overviews are on-topic; you stay well
   under the per-notebook source cap. A month-review notebook handles cross-week questions.
4. Click the citation. If there isn't one, it's not from your sources. If there is, read the
   passage in context: Day 4 says the opposite (it's suspicious because it may not be known at
   prediction time). Grounded tools can still misread sources.
5. Not using: writing `standardize`, `failure_rate_by` or broadcasting code for the first time,
   since those are the skills being learned. Using: writing the CI workflow or devcontainer
   boilerplate, or explaining an unfamiliar error *after* you've tried to understand it.

</details>

### Journal prompt

In `ml-lab/journal/day-005.md`: write a one-paragraph retrospective on Week 1. What took longer
than expected? Which unticked self-assessment items will you target next week, and how? Then add
three retrieval questions that cover the whole week, not just today.

### Study with NotebookLM

You set up the Week 1 notebook in the Build section. Before Day 6, run these:

1. "Generate a 15-question quiz covering all of Week 1, weighted towards broadcasting, dtypes and
   EDA findings." Take it, then review your mistakes against the cited passages.
2. "Create an Audio Overview focused on how the Week 1 topics prepare me for training models in
   Week 3." Listen to it before Monday.
3. "Based on my journal entries, which topics was I unsure about, and what do the sources say about
   each?"

## Stretch goals (optional)

- Do a Keshav **second pass** of *Hidden Technical Debt in Machine Learning Systems* and map each
  type of debt to a lab or session in [SYLLABUS.md](../../../SYLLABUS.md) that addresses it.
- Read Michael Nielsen's [*Augmenting Long-term Memory*](http://augmentingcognition.com/ltm.html)
  on using spaced repetition to learn technical subjects, and adopt one idea from it.
- Turn the Day 4 script into a function `run_eda(df) -> dict` whose output fills your report, as
  the reference does with `eda_facts` + `render_eda_report`. Your report can then never disagree
  with the data.

## Further reading

- S. Keshav, [*How to Read a Paper*](http://ccr.sigcomm.org/online/files/p83-keshavA.pdf) (ACM SIGCOMM Computer Communication Review, 2007). Three pages; the three-pass method.
- M. Nielsen, [*Augmenting Long-term Memory*](http://augmentingcognition.com/ltm.html) (2018). Spaced repetition for technical learning, by a physicist and ML author.
- B. Oakley and T. Sejnowski, [*Learning How to Learn*](https://www.coursera.org/learn/learning-how-to-learn) (Coursera, free to audit).
- Google, [Gemini Notebook (NotebookLM) help centre](https://support.google.com/gemininotebook/answer/16215270?hl=en). Sources, limits and Studio features.
- GitHub Docs, [Best practices for using GitHub Copilot](https://docs.github.com/en/copilot/get-started/best-practices).

## New terms

retrieval practice, forgetting curve, spaced repetition, Feynman technique, interleaving, generation effect, three-pass method, NotebookLM (Gemini Notebook), Audio Overview, Video Overview, mind map, learning journal, GitHub Copilot
