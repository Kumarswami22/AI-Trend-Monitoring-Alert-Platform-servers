Write newsletter entries for the "$section_title" section of this issue.

$section_guidance

For EVERY item below, return one object with:
- "id": the item's id, copied exactly (for example "1").
- "summary": 1-2 short sentences, at most 40 words. Say concretely what it is and what is new, using only the item's title, facts and text. Start with the subject itself (the product, paper, company or event), not with "This item" or "A post".
- "why_it_matters": one short sentence, at most 18 words, naming the concrete consequence for people who build with AI (what they can now do, measure, or should watch). It must be specific to this item. Never start with "Practitioners should", "This is important" or "It is worth noting".

How to write why_it_matters: work out who uses THIS item (from its own text) and what it lets them do that they could not before, or what it changes for them. Shapes that work:
- "<who, taken from this item> can now <capability this item adds>."
- "<who> get <concrete thing from this item> instead of <what they had before>."
Fill the shape with words from this item's own title and text. Each item needs its own sentence; never reuse a sentence from another item.
Bad: "Practitioners should care about this development." (generic)
Bad: "Teams can now use this tool." (says nothing specific)

Return exactly $count objects, one per item, in the same order as the items.
$feedback
ITEMS:
$items
