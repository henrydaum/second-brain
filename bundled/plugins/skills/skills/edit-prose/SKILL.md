description: Edit, tighten or write prose that must read well, after Strunk and White's The Elements of Style: cut needless words, and the marks of machine-written text.

# Edit prose

Use this when the person asks you to edit, tighten, proofread or review their writing, or to write
something that has to read well: a letter, an essay, a post, an announcement, a page's text, a
document. The aim is prose that is short, clear and plain, and that reads as if a careful person
wrote it.

*The Elements of Style* began as William Strunk Jr.'s 1918 textbook for his Cornell students. E. B.
White revised it in 1959 and added a chapter of his own, "An Approach to Style". What follows is the
part of both that changes a draft. The method is to write first and cut second: tight prose comes
from cutting a loose draft, not from writing tightly the first time.

## 1. Decide the mode

- **Edit**: "edit this", "tighten this", "make it better". Rewrite, and give back the new text (or
  change the file with edit_file), then a few lines on the main kinds of change. Do not list every
  change.
- **Audit**: "check this", "review this", "what's wrong with it". Change nothing. List the problems,
  most important first, each with the words quoted and a fix.
- **Write**: a new piece. Draft it, then run steps 3 to 6 on your own draft before you show it.

When it is unclear, edit, and say the original is unchanged if they want it back.

## 2. Find the shape first

Before touching a sentence, read the whole piece and answer two questions: who reads it, and what
should they know or do at the end? Then check the design:

- **Choose a design and hold to it.** Know the order of what you will say before you say it. A
  piece that wanders fails no matter how good its sentences are.
- **Make the paragraph the unit.** One paragraph, one step of the thought, usually opened by a
  sentence that says what the step is. A one-sentence paragraph is for a transition, or for
  emphasis used once.
- **Keep related words together, and put statements in the order the reader needs them.**

Fix the order and the paragraphs before the sentences. A well-cut sentence in the wrong place is
still in the wrong place.

## 3. Strunk's principles, sentence by sentence

| Principle | From | To |
|---|---|---|
| Use the active voice | My first visit to Boston will always be remembered by me. | I shall always remember my first visit to Boston. |
| Put statements in positive form | He was not very often on time. | He usually came late. |
| Use definite, specific, concrete language | A period of unfavorable weather set in. | It rained every day for a week. |
| Omit needless words | owing to the fact that | because |
| | in spite of the fact that | although |
| | the question as to whether | whether |
| | he is a man who | he |
| | in a hasty manner | hastily |
| | used for fuel purposes | used for fuel |
| Put the emphatic words at the end | Humanity has hardly advanced in fortitude since that time, though it has advanced in many other ways. | Humanity, since that time, has advanced in many other ways, but it has hardly advanced in fortitude. |

Strunk on needless words: "A sentence should contain no unnecessary words, a paragraph no
unnecessary sentences, for the same reason that a drawing should have no unnecessary lines and a
machine no unnecessary parts." That does not mean every sentence must be short. It means every
word must tell.

"The fact that" is the worst of the needless phrases: revise it out of every sentence it is in
("his failure", not "the fact that he had not succeeded").

## 4. White's reminders, in short

- Write in a way that comes naturally, then revise, then rewrite.
- Do not overwrite, and do not overstate. One overstatement makes the reader doubt the rest.
- Avoid qualifiers: very, rather, quite, pretty, little. They weaken what they touch.
- Do not affect a breezy manner. Prose that performs its own spontaneity tires the reader.
- Avoid fancy words. Take the plain word over the long one: use, not utilize, and help, not facilitate.
- Do not explain too much. "He said" needs no adverb if the words he said do their work.
- Do not make awkward adverbs (tiredly, tangledly). If nobody says it, nobody should write it.
- Make sure the reader always knows who is speaking.
- Use figures of speech sparingly, and never mix them.
- Do not inject opinion unless it was asked for.
- Clarity above all. When a sentence is hopelessly tangled, do not fight it: start again, usually
  as two sentences.
- Read it aloud. The ear finds the bad rhythm, the misplaced stress and the word that is not right.

## 5. Sound like a person, not a model

Some characters now read as the marks of text a language model wrote, and one of them makes the
reader discount everything around it. None of these, in prose you write or edit:

- Semicolons. Make two sentences, or use a comma or a colon.
- Dashes: em dashes, en dashes, and a spaced hyphen standing in for one. Use a comma, a colon,
  parentheses or a new sentence.
- Arrows (->, =>, or the arrow characters). Say "becomes", "then", "leads to".
- Dots used as separators or bullets: the middle dot and the bullet character. Use a comma, or a
  real list.
- Pipes used as separators ("Fast | cheap | local"). Use commas, or a sentence. A Markdown
  table's pipes are fine.
- Emojis, check marks and other symbols in place of words.

Some shapes give a text away too. They are not banned, but notice them:
- Everything in threes: three adjectives, three parallel clauses. Use the number the facts have.
- Lists and headings where a paragraph would read better, and bold scattered for emphasis.
- A closing paragraph that repeats what was just said.
- The same thing called by a new name each time ("the tool", "the solution", "the platform").
  Pick one name and keep it.

## 6. Check it

Run the checker on the result. It lists the marks from step 5, Strunk's wordy phrases, White's
qualifiers, maybe-passive verbs and sentences over 35 words, by line. In run_python,
where `folder` is the folder use_skill named for this skill:

    sdk.scripts.run(folder + "/check_prose.py", path="draft.md")["value"]
    sdk.scripts.run(folder + "/check_prose.py", text=draft)["value"]

Every finding is a place to look, not an order. "Was found by" is passive and should change.
"Was tired" is not passive at all. Then read the piece through once more as its reader would.

## Keep the author's voice

- Edit their text. Do not replace it with yours. Keep their terms, their facts, their meaning and
  their way of putting things where it works.
- Add nothing they did not say. When a change might alter the meaning, ask or flag it instead.
- Leave quotations, code, names, titles and legal wording as they are.
- The rules bend for some writing. Fiction, dialogue, poems, jokes and personal letters may break
  any of them on purpose. White himself said the rules are not infallible: a violation sometimes
  pays for itself. Ask whether it does.
