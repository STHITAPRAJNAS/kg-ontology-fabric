# The App in Plain Words, with a Shop as Example

For people who do not build software. The shop, **BrightCart**, is invented.

## The problem

BrightCart's knowledge is spread out:

- The **return rules** are on a wiki page of Customer Service.
- **Which supplier delivers what** is in a spreadsheet of Purchasing.
- **Sales and stock** are in database tables.
- **Repair and recall notes** are in documents of the Quality team.
- **What stores can do** is in the handbook of Store Operations.

The teams also use different words. Customer Service says "return", the warehouse says "RMA", Finance says "refund request".

A customer asks: *"I bought the BlueWave headphones online three weeks ago. Can I bring them back to a store?"* The answer needs three of these sources. An AI assistant that finds only one of them gives half an answer, or a wrong one.

## Four words to know

| Word | A city map as comparison | At BrightCart |
|---|---|---|
| **Knowledge base** | The city itself | The wiki, the handbook, the spreadsheet, the tables |
| **Ontology** | The legend: what counts as a road, a school, a river | Which kinds of things exist: Product, Order, Return, Store. How they connect: a Return *belongs to* an Order |
| **Graph** | The map | The real facts: "BlueWave headphones" *are supplied by* "Sonora Audio" |
| **OKF** | A guidebook for people | Readable pages: what a "return" is, with the sources |

**In one sentence:** the ontology is a shared dictionary with rules, the graph holds the facts, and OKF is how both are written down so that people can read and correct them.

## The whole flow

```mermaid
flowchart TD
    A["1. Connect<br/>wiki, handbook, tables"] --> B["2. Sort<br/>by topic and by who may read it"]
    B --> S["Search works from here on"]
    B --> C["3. Choose the pages<br/>that explain something"]
    C --> D["4. Dictionary (ontology)<br/>Product, Order, Return, Store"]
    D --> E["5. Guide pages (OKF)<br/>what a return is, with sources"]
    D --> F["6. Facts (graph)<br/>who supplies what, each with a quote"]
    E --> G["7. People review"]
    F --> G
    G --> H["8. An AI assistant asks,<br/>the app hands over what it needs"]
    S --> H
    H -. "questions without an answer show what to read next" .-> C
```

## Step by step

**1. Connect.** BrightCart connects its wiki, its handbook, its spreadsheet and its tables. Of database tables, the app reads the structure, such as names and columns, and not the rows. Existing search tables can stay where they are. The app then keeps only pointers to them, not a second copy.

**2. Sort.** Text is cut into passages and grouped by topic: returns, suppliers, store opening hours. Each passage keeps the list of people who may read it. *From here on, search works. No AI model has read a page to build anything yet.*

**3. Choose.** An AI model does not read everything, because that is slow and expensive. The app picks the pages that are likely to explain something: "Return policy" yes, "Notes from Monday's meeting" no. By default that is one page in ten.

**4. Build the dictionary.** From those pages and the tables, the AI model suggests kinds of things and how they connect. "Return", "RMA" and "refund request" become **one** thing with three names.

**5. Write the guide pages.** For important terms, the app writes a short explanation. Every sentence has a source. If two teams disagree, for example 30 days against 14 days, both versions stay, and the conflict is shown.

**6. Collect the facts.** The AI model picks facts that fit the dictionary:

> BlueWave headphones - *supplied by* - Sonora Audio
> Source: supplier list, row 212

A fact from a text gets in only if its quote really stands in the source **and** a second check agrees. A doubtful fact waits for a person.

**7. People review.** The owner of a topic approves explanations, settles conflicts and corrects the dictionary. BrightCart can decide that nothing new enters the dictionary without a person.

**8. Answer.** The AI assistant asks the app. The app picks the right sources out of many, finds the best passages, adds facts and explanations, and leaves out what this person may not see. The assistant gets:

- *Return policy:* unused products can be returned within 30 days. (Wiki)
- *Store handbook:* all stores accept products that were bought online. (Handbook)
- *Quality note:* BlueWave headphones have no recall. (Quality documents)

It answers: *"Yes. You have 30 days, and any store takes them back if they are unused."* Each part has its source.

**The app hands over the knowledge. The assistant writes the answer.** The app never runs queries on BrightCart's tables to answer a question. For "How many did we sell yesterday?" it can say which table knows that.

**9. Stay up to date.** When the return policy changes, only the changed page is read again.

## What the dictionary looks like

One small text file for each kind of thing. This one is for a return:

```yaml
type: Ontology Class
title: Return
description: A product that a customer brings or sends back.
x-kgfabric-synonyms: [RMA, Refund Request]
x-kgfabric-policies: [/ontology/policies/return_policy.md]
x-kgfabric-relations:
  - predicate: belongs_to_order          # every return belongs to exactly one order
    target: /ontology/classes/order.md
    min: 1
    max: 1
  - predicate: approved_by               # nobody approves a return they created
    target: /ontology/classes/employee.md
    differs-from: created_by
```

The files can be kept in Git, where people review changes before they count. The whole example is in [`examples/ontology_retail`](../examples/ontology_retail). To check it:

```bash
kg-fabric check-ontology examples/ontology_retail
```

For other tools, the app exports the same content in the standard formats OWL (meaning), SHACL (rules) and SKOS (synonyms).

## What the dictionary is good for

- **One language.** A question about an "RMA" also leads to the page about returns.
- **Better facts.** The AI model knows what to look for and what fits together.
- **Rules that can be checked.** The quality report shows a return that was created and approved by the same person.
- **Something people can correct.** The knowledge is in files that everyone can read, not hidden in a model.

## What to be careful with

- **Facts can be wrong.** In our [latest test](./benchmarks.md), more than nine of ten facts from company pages were right, not all of them.
- **It is not shown yet that the graph makes answers better.** Finding the right sources works through topics and words today. [What was measured](./benchmarks.md#where-the-graph-helps).
- **It needs people.** Without someone who reviews, the dictionary stays a good first draft.

## Explain it in 30 seconds

> Our knowledge is spread over many systems, and every team uses its own words. This app builds one shared dictionary of what things are and how they connect. AI makes the first draft and people correct it. With it, the app collects facts and explanations, each with its source. When an AI assistant gets a question, the app hands it the right knowledge from the right places, and only what the person asking may see.

**More detail:** [Connecting an Enterprise's Systems](./enterprise_setup_explained.md) - [The First Build, Step by Step](./first_build_explained.md) - [Writing the Ontology as Files](./ontology_as_files.md) - [How the App Works](./how_the_app_works.md)
