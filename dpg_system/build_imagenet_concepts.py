"""Build imagenet_concepts.json: generic words and synonyms for the 1000 ImageNet classes.

ImageNet's classes are WordNet noun synsets. This walks each class up the
WordNet hypernym tree, so a generic word ('dog', 'bird', 'vehicle', 'fruit')
names every class below it, and collects each class's own synonyms
('white shark' for great white shark).

    python build_imagenet_concepts.py <wordnet dict dir> [out.json]

The WordNet dict dir holds data.noun, index.sense and noun.exc (WordNet 3.0
or 3.1). ImageNet's synset ids, synonyms and definitions come from timm's
bundled tables; since the ids are WordNet 3.0 offsets, each class is matched
to the local WordNet by its definition and synonyms, not by offset.

Filtering (see FILTER_* below):
- a word counts only if the sense used here is at least NOUN_SHARE of the
  word's tagged noun uses in WordNet's corpus counts ('good' as merchandise,
  'matter', 'form' are dropped);
- generic terms covering more than MAX_MEMBERS classes are dropped ('entity',
  'object');
- DROP lists words mostly used another way in running text (verbs etc.);
  KEEP overrides both filters.
Plural forms come from WordNet's noun.exc plus -ies / -ves / -es rules.

Similarity (skipped with --no-similar; needs torch, transformers with the
cached openai/clip-vit-base-patch32, and spaCy's en_core_web_lg):
- candidates are common concrete nouns not already in the table: single
  words among spaCy's SIMILAR_VOCAB most frequent, whose commonest WordNet
  noun sense is a physical thing (not an abstraction, not a named instance
  such as a city or a person), and mostly used as nouns;
- 'similar': CLIP text similarity ('a photo of a cow.' against 'a photo of
  a ox.' for every class), corrected for hubness (CSLS: classes like 'web
  site' that sit near everything are discounted by their mean similarity to
  their HUB_K nearest common nouns); the best SIMILAR_TOP classes within
  SIMILAR_MARGIN of the best are stored with their scores, if the best is at
  least SIMILAR_FLOOR. 'cow' -> ox, 'grass' -> hay;
- 'mentions': classes whose WordNet definition names the word ('tree' ->
  acorn, 'fruit of the oak tree'), for words named by at most MENTION_MAX;
  any common noun (concrete or not: 'forest' -> tiger, gorilla), body parts
  excepted ('head' is in every animal's description);
- 'defined': the genus of the word's own definition, when that is a class,
  synonym or generic term: the head of the definition's first noun phrase,
  after 'any of various' and the like ('puppy': 'a young dog' -> dog;
  'sedan': 'a car that is closed...' -> car). GENUS_SKIP lists genera too
  vague to use.
"""
import collections
import difflib
import json
import os
import sys

SIMILAR_VOCAB = 120000
HUB_REFERENCE = 8000
HUB_K = 10
SIMILAR_TOP = 3
SIMILAR_MARGIN = 0.05
SIMILAR_FLOOR = 0.0
MENTION_MAX = 30
GENUS_SKIP = {'person', 'someone', 'somebody', 'individual', 'organism', 'part', 'relation', 'system',
              'structure', 'object', 'whole', 'unit', 'thing', 'being', 'animal', 'plant', 'matter',
              'substance', 'material', 'instrument', 'device', 'artifact', 'body', 'group', 'area',
              'place', 'game', 'piece', 'portion', 'organ', 'signal', 'liquid', 'fan', 'drug',
              'medicine', 'framework', 'shell', 'wood', 'covering', 'container', 'equipment'}
CLIP_MODEL = 'openai/clip-vit-base-patch32'
CLIP_TEMPLATE = 'a photo of a %s.'
NOUN_SHARE = 0.25
MAX_MEMBERS = 450
DROP = {'being', 'brute', 'beast', 'watch', 'produce', 'cover', 'wear', 'press', 'equal', 'drill',
        'sweet', 'automatic', 'wrap', 'monitor', 'vertical', 'upright', 'arch', 'dip', 'punch',
        'puzzle', 'work', 'sign', 'tie', 'lock', 'peer', 'associate', 'attribute', 'stuff',
        'swing', 'fly', 'pick', 'remote', 'wreck', 'whistle', 'grand', 'hamper', 'hook', 'reel',
        'slot', 'rig', 'bob', 'ram', 'creation', 'component', 'article', 'communication',
        'medium', 'filter', 'implement', 'transport', 'clip', 'brace', 'drape', 'shed', 'trap',
        'solid', 'feed', 'product', 'stick', 'depression', 'safe', 'switch', 'carrier', 'mount',
        'saw', 'fell', 'found', 'left', 'lay', 'bit', 'rose', 'spoke', 'ground'}
KEEP = {'bear', 'seal', 'duck', 'drink', 'wood', 'game', 'jacket', 'shell', 'bird', 'fish'}


def timm_info_dir():
    import timm
    return os.path.join(os.path.dirname(timm.__file__), 'data', '_info')


def read_wordnet(dict_dir):
    syn = {}        # offset -> (lemmas, hypernym offsets, gloss)
    instances = set()   # named things: cities, people ('@i' instance-of pointers)
    by_gloss = collections.defaultdict(list)
    by_lemma = collections.defaultdict(list)
    with open(os.path.join(dict_dir, 'data.noun'), encoding='latin-1') as f:
        for line in f:
            if line.startswith('  '):
                continue
            head, _, gloss = line.partition(' | ')
            t = head.split()
            off, wc = t[0], int(t[3], 16)
            lemmas = [t[4 + 2 * i].replace('_', ' ').split('(')[0] for i in range(wc)]
            k = 4 + 2 * wc
            pc = int(t[k])
            k += 1
            hyp = []
            for _ in range(pc):
                sym, o, pos = t[k], t[k + 1], t[k + 2]
                k += 4
                if sym in ('@', '@i') and pos == 'n':
                    hyp.append(o)
                if sym == '@i':
                    instances.add(off)
            gloss = gloss.strip()
            syn[off] = (lemmas, hyp, gloss)
            by_gloss[gloss.split(';')[0].strip().lower()].append(off)
            for l in lemmas:
                by_lemma[l.lower()].append(off)
    sense_count = {}                              # (lemma, noun offset) -> tagged count
    noun_total = collections.defaultdict(int)
    with open(os.path.join(dict_dir, 'index.sense'), encoding='latin-1') as f:
        for line in f:
            key, off, _, tc = line.split()
            lemma, rest = key.split('%', 1)
            if rest[0] == '1':
                lemma = lemma.replace('_', ' ').lower()
                sense_count[(lemma, off)] = int(tc)
                noun_total[lemma] += int(tc)
    irregular = collections.defaultdict(list)    # base -> irregular plurals
    exc = os.path.join(dict_dir, 'noun.exc')
    if os.path.exists(exc):
        with open(exc, encoding='latin-1') as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    irregular[parts[1].replace('_', ' ').lower()].append(parts[0].replace('_', ' ').lower())
    all_total = collections.defaultdict(int)     # tagged uses in every part of speech
    with open(os.path.join(dict_dir, 'index.sense'), encoding='latin-1') as f:
        for line in f:
            key, _, _, tc = line.split()
            all_total[key.split('%')[0].replace('_', ' ').lower()] += int(tc)
    return syn, by_gloss, by_lemma, sense_count, noun_total, irregular, instances, all_total


def map_classes(syn, by_gloss, by_lemma, info_dir):
    wnids = open(os.path.join(info_dir, 'imagenet_synsets.txt')).read().split()
    lem = dict(l.rstrip('\n').split('\t') for l in open(os.path.join(info_dir, 'imagenet_synset_to_lemma.txt')))
    dfn = dict(l.rstrip('\n').split('\t') for l in open(os.path.join(info_dir, 'imagenet_synset_to_definition.txt')))
    mapped = {}
    for i, w in enumerate(wnids):
        lemmas = [x.strip().lower() for x in lem[w].split(',')]
        cand = by_gloss.get(dfn[w].split(';')[0].strip().lower(), [])
        cand = [c for c in cand if set(x.lower() for x in syn[c][0]) & set(lemmas)] or cand
        if len(cand) == 1:
            mapped[i] = cand[0]
            continue
        cands = set(c for x in lemmas for c in by_lemma.get(x, [])) or set(cand)
        if not cands:
            print('unmatched class', i, lem[w])
            continue
        # most shared synonyms, then the closest definition
        mapped[i] = max(cands, key=lambda c: (len(set(x.lower() for x in syn[c][0]) & set(lemmas)),
                                              difflib.SequenceMatcher(None, syn[c][2], dfn[w]).ratio()))
    return mapped


def plural_forms(word, irregular):
    forms = set(irregular.get(word, []))
    last = word.split(' ')[-1]
    stem = word[:len(word) - len(last)]
    if len(last) > 2 and last.endswith('y') and last[-2] not in 'aeiou':
        forms.add(stem + last[:-1] + 'ies')
    if last.endswith('fe'):
        forms.add(stem + last[:-2] + 'ves')
    elif last.endswith('f') and not last.endswith('ff'):
        forms.add(stem + last[:-1] + 'ves')
    return sorted(forms)            # plain -s / -es plurals are matched by imagenet_match itself


def build(dict_dir, info_dir):
    wordnet = read_wordnet(dict_dir)
    syn, by_gloss, by_lemma, sense_count, noun_total, irregular = wordnet[:6]
    mapped = map_classes(syn, by_gloss, by_lemma, info_dir)

    def noun_share(lemma, offs):
        total = noun_total.get(lemma, 0)
        if total < 5:
            return 1.0              # rarely tagged: little risk of misreading
        return sum(sense_count.get((lemma, o), 0) for o in offs) / total

    def allowed(word, offs, members):
        if word in KEEP:
            return True
        if word in DROP or members > MAX_MEMBERS:
            return False
        return noun_share(word, offs) >= NOUN_SHARE

    alias_classes = collections.defaultdict(set)
    alias_offs = collections.defaultdict(set)
    term_classes = collections.defaultdict(set)
    term_offs = collections.defaultdict(set)
    for i, off in mapped.items():
        for l in syn[off][0]:
            alias_classes[l.lower()].add(i)
            alias_offs[l.lower()].add(off)
        seen, stack = set(), list(syn[off][1])
        while stack:
            o = stack.pop()
            if o in seen:
                continue
            seen.add(o)
            stack += syn[o][1]
            for l in syn[o][0]:
                term_classes[l.lower()].add(i)
                term_offs[l.lower()].add(o)

    aliases = {w: sorted(c) for w, c in alias_classes.items() if allowed(w, alias_offs[w], len(c))}
    terms = {w: sorted(c) for w, c in term_classes.items()
             if w not in aliases and allowed(w, term_offs[w], len(c))}
    forms = {}
    for w in list(aliases) + list(terms):
        for p in plural_forms(w, irregular):
            if p not in aliases and p not in terms:
                forms[p] = w
    return {
        'about': 'Generated by build_imagenet_concepts.py from WordNet and timm ImageNet tables. '
                 'aliases: synonyms of one class (or a few); terms: generic words naming every class '
                 'below them in WordNet; forms: irregular plurals -> word; similar: word -> '
                 '[[class, CLIP score], ...]; mentions: word -> classes whose definition names it; '
                 'defined: word -> the alias / term / label its own definition is a kind of. '
                 'Class numbers are standard ImageNet indices (0-999). Edit freely: delete a word '
                 'to stop it matching.',
        'aliases': dict(sorted(aliases.items())),
        'terms': dict(sorted(terms.items())),
        'forms': dict(sorted(forms.items())),
    }


def concrete_nouns(wordnet, taken):
    """Common single-word nouns (spaCy frequency order) not in taken: the
    concrete ones, all of them (named instances and mostly-not-noun words left
    out of both), and the HUB_REFERENCE commonest nouns of any kind (for the
    hub correction); plus each word's commonest sense."""
    import spacy
    syn, by_gloss, by_lemma, sense_count, noun_total, irregular, instances, all_total = wordnet
    physical = set(by_lemma.get('physical entity', []))
    dominant = {}
    for (lemma, off), c in sense_count.items():
        if lemma not in dominant or c > dominant[lemma][1]:
            dominant[lemma] = (off, c)
    ancestors = {}

    def above(off):
        if off not in ancestors:
            seen, stack = set(), [off]
            while stack:
                o = stack.pop()
                if o not in seen:
                    seen.add(o)
                    stack += syn[o][1]
            ancestors[off] = seen
        return ancestors[off]

    def sense(word):
        offs = by_lemma[word]
        return dominant[word][0] if word in dominant and dominant[word][1] > 0 else offs[0]

    def common_noun(word):
        total = all_total.get(word, 0)
        return sense(word) not in instances and (total < 5 or noun_total.get(word, 0) >= 0.3 * total)

    lg = spacy.load('en_core_web_lg', exclude=['tagger', 'parser', 'ner', 'lemmatizer', 'attribute_ruler',
                                               'senter', 'tok2vec'])
    body_part = set(by_lemma.get('body part', []))
    concrete, nouns, reference, senses, body_parts = [], [], [], {}, set()
    for rank, key in enumerate(lg.vocab.vectors.keys()):
        if rank >= SIMILAR_VOCAB:
            break
        w = lg.vocab.strings[key]
        if not (w.isalpha() and w.islower() and len(w) >= 3) or w not in by_lemma:
            continue
        if len(reference) < HUB_REFERENCE:
            reference.append(w)
        if w in taken or w in DROP or not common_noun(w):
            continue
        nouns.append(w)
        senses[w] = sense(w)
        if above(senses[w]) & body_part:
            body_parts.add(w)
        if above(senses[w]) & physical:
            concrete.append(w)
    return concrete, nouns, reference, senses, body_parts


def clip_similar(words, reference, labels):
    """word -> [[class, score], ...] by hub-corrected CLIP text similarity."""
    import numpy as np
    import torch
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(CLIP_MODEL).eval()
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL)

    def encode(texts, batch=500):
        out = []
        for i in range(0, len(texts), batch):
            with torch.no_grad():
                f = model.get_text_features(**tokenizer([CLIP_TEMPLATE % t for t in texts[i:i + batch]],
                                                        padding=True, return_tensors='pt'))
            f = f if torch.is_tensor(f) else f.pooler_output
            out.append(torch.nn.functional.normalize(f, dim=-1).numpy())
        return np.concatenate(out)

    classes = encode(labels)
    hub = np.sort(classes @ encode(reference).T, axis=1)[:, -HUB_K:].mean(1)
    sims = encode(words) @ classes.T
    scores = 2 * sims - hub[None, :] - np.sort(sims, axis=1)[:, -HUB_K:].mean(1)[:, None]
    similar = {}
    for w, row in zip(words, scores):
        order = np.argsort(-row)[:SIMILAR_TOP]
        best = float(row[order[0]])
        if best < SIMILAR_FLOOR:
            continue
        similar[w] = [[int(i), round(float(row[i]), 4)] for i in order if row[i] >= best - SIMILAR_MARGIN]
    return similar


def definition_mentions(words, info_dir):
    """word -> classes whose definition names it (or its plural)."""
    import re
    wnids = open(os.path.join(info_dir, 'imagenet_synsets.txt')).read().split()
    dfn = dict(l.rstrip('\n').split('\t') for l in open(os.path.join(info_dir, 'imagenet_synset_to_definition.txt')))
    named = collections.defaultdict(set)
    for i, w in enumerate(wnids):
        for token in set(re.findall(r'[a-z]+', dfn[w].lower())):
            named[token].add(i)
            if token.endswith('ies'):
                named[token[:-3] + 'y'].add(i)
            elif token.endswith('es'):
                named[token[:-2]].add(i)
            if token.endswith('s'):
                named[token[:-1]].add(i)
    mentions = {}
    for w in words:
        classes = named.get(w)
        if classes and len(classes) <= MENTION_MAX:
            mentions[w] = sorted(classes)
    return mentions


def defined_genus(words, senses, syn, keys):
    """word -> the class / synonym / term its own definition is a kind of."""
    import re
    lead = re.compile(r"^(?:(?:any|one|some|either|each|all|several|many|a few) of (?:the |various |several |"
                      r"numerous |many |a number of |two |three |about \d+ )*|(?:a|an|the) (?:kind|type|sort|"
                      r"variety|form|member|group|piece|breed|species) of (?:the |a |an )?)")
    stop = {'of', 'that', 'which', 'who', 'whose', 'having', 'with', 'for', 'in', 'on', 'at', 'used', 'from',
            'by', 'to', 'as', 'or', 'and', 'usually', 'especially', 'typically', 'resembling', 'like', 'made',
            'found', 'native', 'consisting', 'containing', 'but', 'when', 'where', 'is', 'are', 'was'}
    longest = max(len(k.split(' ')) for k in keys)
    defined = {}
    for w in words:
        gloss = syn[senses[w]][2].split(';')[0].lower()
        gloss = lead.sub('', re.sub(r'\([^)]*\)', '', gloss).strip())
        phrase = []
        for t in re.findall(r"[a-z]+(?:[-'][a-z]+)*", gloss):
            if t in stop:
                break
            phrase.append(t)
        found = None
        for end in range(len(phrase), 0, -1):          # rightmost known word in the phrase
            for n in range(min(longest, end), 0, -1):
                p = ' '.join(phrase[end - n:end])
                for c in (p, p[:-3] + 'y' if p.endswith('ies') else None, p[:-1] if p.endswith('s') else None):
                    if c and c in keys and c != w and c not in GENUS_SKIP:
                        found = c
                        break
                if found:
                    break
            if found:
                break
        if found:
            defined[w] = found
    return defined


def add_similar(table, dict_dir, info_dir):
    from torchvision.models._meta import _IMAGENET_CATEGORIES
    labels = list(_IMAGENET_CATEGORIES)
    wordnet = read_wordnet(dict_dir)
    taken = set(table['aliases']) | set(table['terms']) | set(table['forms']) | set(l.lower() for l in labels)
    concrete, nouns, reference, senses, body_parts = concrete_nouns(wordnet, taken)
    print('%d common nouns to place, %d of them concrete' % (len(nouns), len(concrete)))
    similar = clip_similar(concrete, reference, labels)
    mentions = definition_mentions([w for w in nouns if w not in body_parts], info_dir)
    keys = set(table['aliases']) | set(table['terms']) | set(l.lower() for l in labels)
    defined = defined_genus(nouns, senses, wordnet[0], keys)
    table['similar'] = dict(sorted(similar.items()))
    table['mentions'] = dict(sorted(mentions.items()))
    table['defined'] = dict(sorted(defined.items()))
    irregular = wordnet[5]
    for w in set(similar) | set(mentions) | set(defined):
        for p in plural_forms(w, irregular):
            if p not in taken and p not in table['forms']:
                table['forms'][p] = w
    table['forms'] = dict(sorted(table['forms'].items()))
    return table


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if len(args) < 1:
        print(__doc__)
        sys.exit(1)
    out = args[1] if len(args) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     'imagenet_concepts.json')
    table = build(args[0], timm_info_dir())
    if '--no-similar' not in sys.argv:
        add_similar(table, args[0], timm_info_dir())
    with open(out, 'w') as f:
        json.dump(table, f, indent=1)
    print('%d aliases, %d terms, %d plural forms, %d similar, %d mentions, %d defined -> %s' % (
        len(table['aliases']), len(table['terms']), len(table['forms']), len(table.get('similar', {})),
        len(table.get('mentions', {})), len(table.get('defined', {})), out))
