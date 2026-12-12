"""context_novelty: pass on only what a stream of descriptions adds.

The inverse of context_tracker. Every description is split into facts - who is
doing what to whom, who is there, what is there - and each fact is compared with
a registry of what has been said before.

Each registry entry carries two levels, both 0..1 and both fading:
    seen   how strongly recent descriptions support it
    told   how recently it was passed on (held up while it is still mentioned)
and a fact's novelty is   weight * seen * (1 - told).
Interactions weigh most and fade quickest, so they are reported on first sight
and can be news again; scenery weighs little, needs several mentions, and is
then remembered for a long time.
"""
import re
import time

import numpy as np

from dpg_system.node import Node
from dpg_system.conversion_utils import *


def register_context_novelty_nodes():
    Node.app.register_node('context_novelty', ContextNoveltyNode.factory)


# Verbs that mean the same thing on a stage. Word vectors cannot do this: they
# rate push/pull (0.76) and cry/laugh (0.68) closer than embrace/hug (0.44).
ACTION_FAMILIES = [
    'embrace hug cuddle', 'kiss', 'hold grip clutch grasp carry clasp cradle',
    'touch caress stroke pat', 'grab seize snatch', 'hit strike slap punch beat kick smack',
    'push shove', 'pull drag tug haul', 'fight wrestle struggle grapple brawl duel',
    'argue quarrel confront shout yell scream', 'threaten menace', 'stab attack assault lunge',
    'choke strangle', 'comfort console soothe', 'help support assist', 'dance waltz twirl',
    'speak talk converse chat address say', 'whisper', 'sing', 'weep cry sob', 'laugh giggle',
    'smile grin', 'frown scowl', 'kneel', 'bow curtsy', 'fall collapse stumble tumble',
    'lie recline', 'sit seat crouch squat', 'stand', 'rise', 'jump leap',
    'run rush dash sprint hurry', 'walk stride stroll step pace', 'crawl', 'enter arrive',
    'exit leave depart', 'approach', 'follow chase pursue', 'flee escape retreat withdraw',
    'turn', 'reach extend stretch outstretch', 'raise lift', 'lower', 'lean bend', 'point',
    'gesture gesticulate wave', 'look gaze stare watch glance observe face', 'throw toss hurl',
    'give hand offer pass', 'take receive accept', 'pick', 'drop', 'drink', 'eat', 'dress undress',
    'die', 'sleep', 'pray', 'beg plead implore', 'shrug', 'tremble shake shiver', 'hide', 'protect shield',
]
VERB_FAMILY = {v: f.split()[0] for f in ACTION_FAMILIES for v in f.split()}

# verbs that describe the picture or the caption rather than anything done
NOT_ACTIONS = set('be have show capture depict appear seem see view feature illuminate light surround '
                  'set place position contain include visible wear dress look_like create suggest '
                  'indicate fill cover locate arrange display sleeve color become make engage '
                  'perform participate act hang rest'.split())
HEDGES = set('appear seem suggest might may possibly perhaps maybe likely apparently'.split())
POSTURES = {'stand', 'sit', 'lie', 'lean', 'look'}
MUTUAL = {'embrace', 'kiss', 'fight', 'argue', 'dance', 'speak', 'whisper', 'hit'}
# things that move the story whoever they involve
EVENTS = {'enter', 'exit', 'approach', 'flee', 'fall', 'die', 'kneel', 'hit', 'push', 'stab', 'choke', 'seize', 'run', 'hide'}
EMOTION_VERBS = {'weep', 'laugh', 'smile', 'frown', 'argue', 'threaten', 'comfort', 'beg', 'tremble', 'fight'}
EMOTION_STEMS = ('angr', 'furious', 'rage', 'sad', 'sorrow', 'grie', 'mourn', 'despair', 'desperat',
                 'joy', 'happ', 'cheer', 'delight', 'fear', 'afraid', 'terrif', 'frighten', 'scare',
                 'anxi', 'nervous', 'worr', 'distress', 'anguish', 'upset', 'tearful', 'tender',
                 'affection', 'loving', 'passion', 'disgust', 'contempt', 'shock', 'surpris', 'astonish',
                 'agitat', 'defian', 'pain', 'aggress', 'violent', 'intense', 'proud', 'asham', 'hostil',
                 'excit', 'triumph', 'solemn', 'menac', 'dejected', 'melanchol', 'emotion')

MALE = set('man boy he him his himself gentleman king prince father son husband brother actor waiter soldier'.split())
FEMALE = set('woman girl she her hers herself lady queen princess mother daughter wife sister actress waitress'.split())
PEOPLE = MALE | FEMALE | set('person people performer figure individual someone dancer singer child they them '
                             'their themselves couple pair group crowd ensemble men women actors one other '
                             'another character musician'.split())
GROUPS = set('people couple pair group crowd ensemble they them their'.split())
BODY = set('hand arm head face shoulder leg foot knee body chest back waist hair neck cheek eye finger lap '
           'wrist lip mouth palm torso'.split())
PRONOUNS = set('he she they him her them his hers their himself herself themselves'.split())
COLOURS = set('black white red blue green yellow brown grey gray pink purple orange beige dark light gold '
              'silver cream'.split())
GARMENTS = set('shirt dress coat jacket suit robe gown cloak skirt trousers pants hat cap uniform costume '
               'sweater vest shawl veil scarf top blouse tunic'.split())
# nouns that belong to the caption, not the scene
NOT_THINGS = set('frame image photo picture view background foreground front side scene something camera portion '
                 'part left right bottom top middle center centre motion way moment direction distance edge '
                 'area position stage room setting space process appearance posture expression gesture '
                 'movement performance play theater theatre glass beard each'.split())


class Person:
    """Who a fact is about: gender if known, one or many, and worn colours."""
    def __init__(self, gender=None, many=False, looks=(), text='someone', short=''):
        self.gender, self.many, self.looks, self.text = gender, many, frozenset(looks), text
        self.short = short or text

    def likeness(self, other):
        """1 when they could be the same person, falling as they disagree.
        A caption that leaves a detail out does not disagree with one that has it."""
        s = 1.0
        if self.many != other.many:
            s *= 0.5
        if self.gender and other.gender and self.gender != other.gender:
            s *= 0.1
        mine, theirs = dict(self.looks), dict(other.looks)
        shared = set(mine) & set(theirs)
        if shared and any(mine[g] != theirs[g] for g in shared):
            s *= 0.5
        return s


class Fact:
    def __init__(self, kind, text, verb='', who=None, whom=None, thing='', vector=None,
                 emotion='', sure=1.0):
        self.kind, self.text, self.verb, self.who, self.whom = kind, text, verb, who, whom
        self.thing, self.vector, self.emotion, self.sure = thing, vector, emotion, sure
        self.seen = self.told = 0.0
        self.heard_at = 0.0     # when a description last mentioned it, seconds
        self.name = ''          # who does it, as said: 'the man in the grey coat'
        self.after = None       # what to say when the last sentence was about them too
        self.rest = ''          # the sentence after the name: 'is reading a letter'

    @property
    def doing(self):
        return self.kind in ('interaction', 'event', 'emotion', 'action', 'posture')

    def likeness(self, other):
        if self.doing != other.doing:
            return 0.0
        if not self.doing and self.kind != other.kind:
            return 0.0
        if self.kind == 'performer':
            return self.who.likeness(other.who)
        if self.kind == 'thing':
            return self._thing_likeness(other)
        if self.verb != other.verb:
            return 0.0
        if self.verb in MUTUAL and (self.who.many or other.who.many):
            # 'a couple hugs', 'a man embraces a woman': the same thing
            return 0.8 if not self.emotion or self.emotion == other.emotion else 0.4
        s = self.who.likeness(other.who) if self.who and other.who else 1.0
        if self.whom and other.whom:
            s *= self.whom.likeness(other.whom)
        elif self.whom or other.whom:
            s *= 0.5            # watching, against watching HER
        if self.thing or other.thing:
            s *= 0.4 + 0.6 * self._thing_likeness(other)
        if self.emotion and self.emotion != other.emotion:
            s *= 0.4            # the same act with a feeling it did not have before
        return s

    def _thing_likeness(self, other):
        if self.thing == other.thing:
            return 1.0
        if self.vector is None or other.vector is None or not self.thing or not other.thing:
            return 0.0
        n = float(np.linalg.norm(self.vector) * np.linalg.norm(other.vector))
        return max(0.0, float(self.vector @ other.vector) / n) if n else 0.0


def _lemma(t):
    return t.lemma_.lower()


def _is_person(t):
    return t.lower_ in PEOPLE or _lemma(t) in PEOPLE or (t.ent_type_ == 'PERSON' and t.pos_ == 'PROPN')


def _same_name(a, b):
    """'A man in a grey coat' and 'the man in the grey coat' name the same person."""
    def bare(x):
        return ' '.join(w for w in x.lower().replace(',', ' ').split() if w not in ('a', 'an', 'the'))
    return bool(a) and bool(b) and bare(a) == bare(b)


def _pointing_back(text):
    """'A man in a grey coat', named again: 'the man in the grey coat'."""
    return re.sub(r'\b(a|an)\b', 'the', text, flags=re.IGNORECASE)


def _pronoun(who):
    """'they', 'he' or 'she' for a Person, or None when it is not known."""
    if who is None:
        return None
    return 'they' if who.many else {'m': 'he', 'f': 'she'}.get(who.gender)


def _nobody(t):
    """'no one', 'nobody', 'no people': saying nobody is there, or doing it."""
    return t.lower_ in ('nobody', 'noone', 'none') or \
        any(c.dep_ == 'det' and c.lower_ in ('no', 'neither') for c in t.children)


# helper verbs that make a phrase a sentence: 'is', 'are', 'has', 'can'.
# 'to' and 'be' in 'appears to be playing' are left out.
FINITE = ('VBZ', 'VBP', 'VBD', 'MD')


def _emotion_of(words):
    for w in words:
        for stem in EMOTION_STEMS:
            if w.lower().startswith(stem):
                return stem
    return ''


class DescriptionParser:
    """Description -> list of Facts, with a spaCy dependency parse."""
    def __init__(self, nlp):
        self.nlp = nlp
        self.forget()

    def forget(self):
        self.recent = []        # the people the last description to name anyone named
        self.cast = []          # everyone named lately, one entry each, latest first
        self.last_things = ''   # plural things named since anyone was: 'the two empty chairs'

    def parse(self, text):
        doc = self.nlp(' '.join(text.split()))
        self.people = {}        # token index -> Person, for pronouns
        self.before = self.last_things
        facts, used = [], set()
        for t in doc:
            if t.pos_ in ('NOUN', 'PROPN') and _is_person(t) and not _nobody(t):
                p = self.people[t.i] = self._person(t)
                if not p.many:
                    facts.append(Fact('performer', self._phrase(t), who=p))
                    facts[-1].name = facts[-1].text
        named = [self.people[i] for i in sorted(self.people)]
        for t in doc:
            if (t.pos_ == 'VERB' or (t.pos_ == 'AUX' and t.dep_ == 'ROOT')
                    or (t.pos_ == 'NOUN' and t.dep_ == 'advcl' and t.lower_.endswith('ing'))):
                f = self._action(t, used)
                if f is not None:
                    facts.append(f)
        for c in doc.noun_chunks:
            h = c.root
            l = _lemma(h)
            if (h.pos_ != 'NOUN' or _is_person(h) or l in NOT_THINGS or l in BODY or l in GARMENTS
                    or _emotion_of([l]) or h.i in used or len(l) < 3):
                continue
            facts.append(Fact('thing', self._phrase(h), thing=l,
                              vector=h.vector if h.has_vector else None))
        plural = [c for c in doc.noun_chunks if c.root.tag_ == 'NNS' and not _is_person(c.root)
                  and _lemma(c.root) not in NOT_THINGS and _lemma(c.root) not in BODY]
        if named:
            self.last_things = ''
        elif plural:
            words = ' '.join(w.text for w in plural[0] if w.dep_ != 'det' or w.lower_ not in ('a', 'an'))
            words = words[:1].lower() + words[1:]
            self.last_things = words if words.startswith('the ') else 'the ' + words
        if named:
            self.recent = named
            for p in reversed(named):
                if p.many:
                    continue
                same = [q for q in self.cast if q.short == p.short and p.likeness(q) >= 0.6]
                if same and len(same[0].text) > len(p.text):
                    p = Person(p.gender, False, same[0].looks | p.looks, same[0].text, p.short)
                self.cast = [p] + [q for q in self.cast if not same or q is not same[0]]
            del self.cast[6:]
        return facts

    def _person(self, t):
        l = _lemma(t)
        gender = 'm' if l in MALE or t.lower_ == 'men' else 'f' if l in FEMALE or t.lower_ == 'women' else None
        many = (t.tag_ in ('NNS', 'NNPS') or l in GROUPS
                or any(c.dep_ == 'nummod' and c.lower_ not in ('one', '1') for c in t.children))
        looks = []
        for d in t.subtree:
            if _lemma(d) in GARMENTS:
                for c in d.children:
                    if c.lower_ in COLOURS:
                        looks.append((_lemma(d), 'grey' if c.lower_ == 'gray' else c.lower_))
        short = ' '.join(['the'] + [c.text.lower() for c in t.children if c.dep_ == 'compound'] + [t.text.lower()])
        return Person(gender, many, looks, self._phrase(t), short)

    @staticmethod
    def _gender(t):
        return 'm' if t.lower_ in MALE else 'f' if t.lower_ in FEMALE else None

    def _resolve(self, t, avoid=None):
        """A person token, or a pronoun for one, as a Person."""
        if t.i in self.people:
            return self.people[t.i]
        l = t.lower_
        gender = 'm' if l in MALE else 'f' if l in FEMALE else None
        many = l in GROUPS
        for i in sorted((i for i in self.people if i < t.i), reverse=True):
            p = self.people[i]
            if p is not avoid and p.many == many and (gender is None or p.gender in (None, gender)):
                return p
        return self._recall(t, gender, many, avoid)

    def _recall(self, t, gender, many, avoid):
        """A pronoun with nobody in its own sentence to stand for: the people the
        last description named. 'They' needs a group, or two or three people."""
        here = [self.people[i] for i in sorted(self.people) if i < t.i]
        known = [p for p in (here or self.recent) if p is not avoid]
        if many:
            groups = [p for p in known if p.many]
            single = [p for p in known if not p.many]
            if len(groups) == 1 and not single:
                p = groups[0]
                return Person(p.gender, True, p.looks, _pointing_back(p.text), p.short)
            if not here and self.before:
                # no one named since: 'they' is the chairs the description named
                return Person(None, True, (), self.before)
            if not groups and len(single) < 2 and not here:
                # the last description named one person: 'they' is everyone lately
                single = [p for p in self.cast if p is not avoid]
            if not groups and 2 <= len(single) <= 3:
                shorts = [p.short for p in single]
                # 'the man and the man' says nothing: use the longer names
                names = shorts if len(set(shorts)) == len(shorts) else \
                    [_pointing_back(p.text) for p in single]
                text = ' and '.join([', '.join(names[:-1]), names[-1]])
                return Person(None, True, (), text)
        elif t.lower_ in PRONOUNS:
            fits = [p for p in known if not p.many and (gender is None or p.gender in (None, gender))]
            if not fits and not here:
                fits = [p for p in self.cast if p is not avoid and gender is not None and p.gender == gender][:1]
            sure = [p for p in fits if gender is not None and p.gender == gender]
            p = sure[-1] if len(sure) == 1 else fits[0] if len(fits) == 1 else None
            if p is not None:
                return Person(p.gender, False, p.looks, _pointing_back(p.text), p.short)
        return Person(gender, many, (), t.text)

    def _phrase(self, t):
        """A noun with its own modifiers, and 'in a red dress'."""
        keep = [t] + [c for c in t.children if c.dep_ in ('det', 'amod', 'compound', 'nummod')]
        for c in t.children:
            if c.dep_ == 'prep' and c.lower_ == 'in':
                for o in c.children:
                    if o.dep_ == 'pobj' and _lemma(o) in GARMENTS:
                        keep += [c, o] + [x for x in o.children if x.dep_ in ('det', 'amod', 'compound')]
        return ' '.join(x.text for x in sorted(keep, key=lambda x: x.i)
                        if x.text.lower() not in ('a', 'an') or x.head is not t)

    def _subject(self, v):
        """The token doing verb v, inherited through 'and', 'while ...ing', 'appears to'."""
        t = v
        for _ in range(6):
            for c in t.children:
                if c.dep_ in ('nsubj', 'nsubjpass'):
                    if c.lower_ in ('who', 'that', 'which') and t.dep_ == 'relcl':
                        return t.head
                    return c
            if t.dep_ in ('acl', 'relcl'):
                return t.head
            if t.dep_ in ('conj', 'advcl', 'xcomp', 'ccomp', 'pcomp', 'prep') and t.head is not t:
                t = t.head
                if _is_person(t):
                    return t
                continue
            return None
        return None

    def _action(self, v, used):
        lemma = _lemma(v)
        if v.pos_ == 'NOUN':        # ', weeping,' read as a noun
            lemma = next((x for x in (lemma[:-3], lemma[:-3] + 'e') if x in VERB_FAMILY), lemma)
        kids = list(v.children)
        if any(c.dep_ == 'neg' for c in kids):
            return None
        family = VERB_FAMILY.get(lemma, lemma)
        # 'looks distressed', 'is angry': a feeling rather than an act
        comp = [c for c in kids if c.dep_ in ('acomp', 'oprd', 'attr')]
        feeling = _emotion_of([c.text for c in comp])
        subject = self._subject(v)
        if subject is None or _nobody(subject) or not (_is_person(subject) or _lemma(subject) in BODY):
            return None
        if lemma in NOT_ACTIONS or v.pos_ == 'AUX':
            if not feeling:
                return None
            family = 'feel'
        if _lemma(subject) in BODY:     # 'her arms outstretched'
            owner = next((c for c in subject.children if c.dep_ == 'poss'), None)
            who = self._resolve(owner) if owner is not None else Person()
        else:
            who = self._resolve(subject)
            others = [c for c in subject.conjuncts if _is_person(c)]
            if others and subject.dep_ in ('nsubj', 'nsubjpass'):
                who = Person(None, True, (), ' and '.join([who.text] + [self._resolve(c).text for c in others]))

        whom, thing, vector, words = None, '', None, []
        def take(o):
            nonlocal whom, thing, vector
            if o.i == subject.i:
                return
            if o.lower_ == 'other' or (o.lower_ == 'another' and o.dep_ in ('pobj', 'dobj')):
                whom = whom or Person(text='each other')
            elif _is_person(o) or o.lower_ in PRONOUNS:
                if o.lower_.endswith(('self', 'selves')):
                    return
                # 'the chair behind him', with nobody else mentioned, is himself
                if o.lower_ in PRONOUNS and len(self.people) < 2 and \
                        (who.gender is None or self._gender(o) in (None, who.gender)):
                    return
                whom = whom or self._resolve(o, avoid=who)
            else:
                l = _lemma(o)
                owner = next((c for c in o.children if c.dep_ == 'poss'), None)
                if l in BODY and owner is not None:
                    owned = self._resolve(owner, avoid=who if _is_person(owner) and
                                          owner.lower_ not in PRONOUNS else None)
                    # 'his hand' is someone else's when the gender is not the subject's
                    other = (owner.lower_ not in PRONOUNS or
                             (self._gender(owner) and who.gender and self._gender(owner) != who.gender))
                    if other and owned is not who:
                        whom = whom or owned
                if l not in BODY and l not in NOT_THINGS and not thing and o.pos_ in ('NOUN', 'PROPN') \
                        and not _emotion_of([l]):
                    thing, vector = l, (o.vector if o.has_vector else None)
                    used.add(o.i)
        def walk(t):
            for c in t.children:
                if c.dep_ in ('dobj', 'dative', 'pobj', 'obj'):
                    take(c)
                    for o in c.children:
                        if o.dep_ == 'prep' and c.dep_ == 'dobj':
                            walk(o)
                elif c.dep_ in ('prep', 'agent') or (c.dep_ in ('advmod', 'prt') and t is v):
                    walk(c)
        walk(v)

        # the words of this clause alone, without clauses hanging off it
        def gather(t):
            for c in t.children:
                if c.dep_ in ('relcl', 'advcl', 'conj', 'cc', 'punct', 'mark', 'acl', 'ccomp', 'aux',
                              'auxpass', 'nsubj', 'nsubjpass', 'neg', 'xcomp', 'parataxis', 'dep'):
                    continue
                words.append(c)
                gather(c)
        gather(v)
        helpers = [c for c in kids if c.dep_ in ('aux', 'auxpass') and c.tag_ in FINITE]
        words += helpers
        emotion = feeling or _emotion_of([w.text for w in words])
        words.sort(key=lambda w: w.i)
        while words and words[-1].pos_ in ('ADP', 'SCONJ') and words[-1].dep_ == 'prep':
            words.pop()
        naming = whom is not None and whom.text.lower() not in PRONOUNS
        body = ' '.join(whom.text if naming and w.lower_ in ('him', 'her', 'them') and
                        w.dep_ in ('dobj', 'pobj', 'dative') else w.text
                        for w in sorted(words + [v], key=lambda w: w.i))
        # what to say without the subject, when the sentence before was about them:
        # 'waiting for an audience', 'shoves the woman to the floor'
        after = None
        if v.tag_ == 'VBG' and all(h.lower_ in ('is', 'are', "'s", "'re") for h in helpers):
            after = re.sub(r"^(is|are|'s|'re) ", '', body)
        elif v.tag_ in ('VBZ', 'VBP') and not helpers and v.pos_ == 'VERB':
            after = body
        # 'a man holding a letter', 'they waiting' (helper lost): spoken as a sentence
        if not helpers and v.tag_ in ('VBG', 'VBN') and _lemma(subject) not in BODY:
            body = ('are ' if who.many or who.text.lower() in ('they', 'you') else 'is ') + body
        name = who.text if _lemma(subject) not in BODY else f'{who.text}, {self._phrase(subject)}'
        body = re.sub(r'\b(The|A|An)\b', lambda m: m.group(0).lower(), body)
        text = f'{name} {body}'.replace(" 's", "'s").replace(' - ', '-')

        if family in ('stand', 'sit', 'lie') and not emotion:
            kind = 'posture'        # standing NEAR someone is not doing anything to them
        elif whom is not None or (who.many and family in MUTUAL):
            kind = 'interaction'
        elif emotion or family in EMOTION_VERBS:
            kind = 'emotion'
        elif family in EVENTS:
            kind = 'event'
        elif family in POSTURES and not thing:
            kind = 'posture'
        else:
            kind = 'action'
        # 'appears to be playing', 'as if conducting': half belief
        sure = 1.0
        t = v
        for _ in range(4):
            if any(c.lower_ in ('if', 'though') and c.dep_ == 'mark' for c in t.children) or \
                    any(_lemma(c) in HEDGES for c in t.children if c.dep_ in ('advmod', 'aux')) or \
                    (t is not v and _lemma(t) in HEDGES):
                sure = 0.5
            if t.dep_ in ('xcomp', 'advcl', 'conj', 'ccomp') and t.head is not t:
                t = t.head
            else:
                break
        fact = Fact(kind, text, family, who, whom, thing, vector, emotion, sure)
        fact.name = name.replace(" 's", "'s")
        fact.after = after if _lemma(subject) not in BODY else None
        fact.rest = body if _lemma(subject) not in BODY else ''
        return fact


class NoveltyRegistry:
    # how long each kind is remembered, relative to 'fade'
    MEMORY = {'interaction': 1.0, 'emotion': 1.0, 'event': 1.0, 'action': 1.0, 'posture': 2.0,
              'performer': 12.0, 'thing': 16.0}
    WEIGHTS = {'interaction': 1.0, 'event': 0.95, 'emotion': 0.95, 'action': 0.8,
               'performer': 0.7, 'posture': 0.5, 'thing': 0.5}
    MAX_FACTS = 400

    def __init__(self, parser):
        self.parser = parser
        self.weights = dict(self.WEIGHTS)
        self.clear()

    def clear(self):
        self.facts = []
        self.opened = False
        self.parser.forget()

    def take(self, text, threshold=0.45, confirm=2.0, fade=6.0, now=0.0, hold=False):
        """Returns (novelty 0..1, [(fact text, kind, novelty), ...] to report).

        With hold, nothing is reported or marked as told: a VoiceScheduler
        chooses what to say and when."""
        incoming = self.parser.parse(text)
        gain = 1.0 / max(1.0, confirm)
        old = list(self.facts)
        heard = {}
        for f in incoming:
            best, score = None, 0.0
            for e in self.facts:
                s = f.likeness(e)
                if s > score:
                    best, score = e, s
            if best is not None and score >= 0.6:
                entry = best
                entry.text = f.text     # report it as it is described now
                entry.name, entry.after, entry.rest = f.name, f.after, f.rest
                entry.who = f.who
                if f.emotion:
                    entry.emotion = f.emotion
                if f.whom is not None and entry.whom is None:
                    entry.whom, entry.kind = f.whom, f.kind
            else:
                entry = f
                # a part-match to something already told is part-known
                entry.told = score * best.told if best is not None else 0.0
                self.facts.append(entry)
            if id(entry) not in heard or f.sure > heard[id(entry)]:
                heard[id(entry)] = f.sure
        # fade what this description left out; an omission is not an absence, so
        # it only fades
        for e in old:
            if id(e) not in heard:
                life = max(0.1, fade) * self.MEMORY[e.kind]
                e.told *= 0.5 ** (1.0 / life)
                # waiting for the voice, a fact ages by the clock instead
                e.seen *= 0.5 ** ((0.75 if hold else 3.0) / life)
        report, unknown = [], 1.0
        for e in self.facts:
            if id(e) not in heard:
                continue
            e.seen += (1.0 - e.seen) * gain * heard[id(e)]
            novelty = self.weights[e.kind] * e.seen * (1.0 - e.told)
            unknown *= 1.0 - min(1.0, max(0.0, novelty))
            e.heard_at = now
            if hold:
                continue
            if self.opened and novelty >= threshold:
                report.append((e.text, e.kind, novelty))
                e.told = 1.0
            elif not self.opened:
                e.told = 1.0        # the opening description says it all
        novelty = 1.0 - unknown
        first = not self.opened
        if first and incoming:
            self.opened = True
            novelty = 1.0
            report = [] if hold else [(text.strip(), 'opening', 1.0)]
        self.facts = [e for e in self.facts if e.told > 0.02 or e.seen > 0.02]
        if len(self.facts) > self.MAX_FACTS:
            self.facts.sort(key=lambda e: max(e.told, e.seen))
            del self.facts[:len(self.facts) - self.MAX_FACTS]
        report.sort(key=lambda r: -r[2])
        return novelty, report


class VoiceScheduler:
    """Chooses which untold fact a voice should say next, and when to cut in.

    The registry is the queue. Priority is weight x weight x seen x (1 - told),
    halved for every LIFE seconds since the fact was last described; the weight
    counts twice so a well-established chair never outranks a new embrace. The
    bar a fact must reach starts at the threshold when the voice falls silent
    and halves every `patience` seconds, down to FLOOR.
    """
    LIFE = {'interaction': 8.0, 'event': 8.0, 'emotion': 8.0, 'action': 5.0, 'posture': 6.0,
            'performer': 20.0, 'thing': 30.0}
    FLOOR = 0.06
    START_LIMIT = 6.0       # seconds for the voice to start before it is given up on
    TAIL = 1.0              # do not cut a phrase with less than this left
    SAME_SUBJECT = 6.0      # seconds of quiet after which the subject is said again
    RENAME_SECONDS = 20.0   # the name is said again at least this often

    def __init__(self, registry):
        self.registry = registry
        self.clear()

    def clear(self):
        self.state = 'free'     # free, sent (not started yet), speaking
        self.voice_on = False
        self.current = None     # what is being said: facts, priority, length, times
        self.free_since = None
        self.last_name = ''     # who the last thing said was about
        self.run = 0            # sentences about them since the name was last said
        self.named_at = 0.0

    def priority(self, f, now):
        w = self.registry.weights[f.kind]
        return w * w * f.seen * (1.0 - f.told) * 0.5 ** (max(0.0, now - f.heard_at) / self.LIFE[f.kind])

    def pending(self, now):
        ranked = [(self.priority(f, now), f) for f in self.registry.facts]
        return sorted([x for x in ranked if x[0] > 0.01], key=lambda x: -x[0])

    def voice(self, on, now):
        """The voice says whether it is busy."""
        on = bool(on)
        was, self.voice_on = self.voice_on, on
        if on:
            if self.current is not None and self.state == 'sent':
                self.current['started'] = now
            self.state = 'speaking'
        elif was or self.state == 'speaking':
            self._free(now)

    def _free(self, now):
        self.state, self.current, self.free_since = 'free', None, now

    def remaining(self, now):
        c = self.current
        if c is None:
            return 0.0
        return c['length'] - (now - c['started'] if c['started'] is not None else 0.0)

    def poll(self, now, threshold=0.45, patience=4.0, margin=0.25, speed=15.0, rename=4):
        """The text to send to the voice now, with its facts, or None."""
        c = self.current
        if self.state == 'sent' and c is not None and now - c['sent'] > self.START_LIMIT:
            for f in c['facts']:        # it never started: say it later, if still true
                f.told = 0.5
            self._free(now)
        elif self.state == 'speaking' and c is not None and c['started'] is not None \
                and now - c['started'] > c['length'] * 3.0 + 15.0:
            self._free(now)             # 'finished' never came
        if self.free_since is None:
            self.free_since = now
        ranked = self.pending(now)
        if not ranked:
            return None
        best, fact = ranked[0]
        if self.state == 'free':
            quiet = max(0.0, now - self.free_since)
            bar = max(self.FLOOR, threshold * 0.5 ** (quiet / max(0.05, patience)))
            # the voice is free, but something else may be using it
            if best < bar or self.voice_on:
                return None
            return self._say(best, fact, ranked, now, speed, False, rename)
        # busy with something else's words, or too near the end, or not worth it
        if (self.current is None or self.remaining(now) < self.TAIL
                or best < threshold or best < self.current['priority'] + margin):
            return None
        started = self.current['started']
        said = 0.0 if started is None else min(1.0, (now - started) / self.current['length'])
        for f in self.current['facts']:
            f.told = min(f.told, said)
        return self._say(best, fact, ranked, now, speed, True, rename)

    def _say(self, best, fact, ranked, now, speed, cut, rename=4):
        facts = [fact]
        if fact.kind == 'thing':        # list scenery together
            facts += [f for p, f in ranked[1:] if f.kind == 'thing' and p > 0.7 * best][:2]
        text = ', '.join(f.text for f in facts)
        # the last sentence was about them, and only a moment ago: leave them out
        recent = self.state != 'free' or (self.free_since is not None and
                                         now - self.free_since <= self.SAME_SUBJECT)
        named = True
        if len(facts) == 1 and fact.kind != 'performer' and recent and _same_name(fact.name, self.last_name):
            self.run += 1
            pronoun = _pronoun(fact.who) if fact.rest else None
            if self.run < rename and now - self.named_at < self.RENAME_SECONDS:
                # 'Folds the letter.', with now and then 'He folds the letter.'
                if pronoun and (self.run % 3 == 2 or not fact.after):
                    text, named = f'{pronoun} {fact.rest}', False
                elif fact.after:
                    text, named = fact.after, False
        if named:
            self.run, self.named_at = 0, now
        self.last_name = fact.name if fact.kind != 'thing' else ''
        text = text[:1].upper() + text[1:]
        if text[-1:] not in '.?!':
            text += '.'
        for f in facts:
            f.told = 1.0
        # naming someone or something in passing says they are there
        for f in self.registry.facts:
            if f.told < 0.9 and any(
                    (f.kind == 'performer' and any(p is not None and f.who.likeness(p) >= 0.6
                                                   for p in (g.who, g.whom)))
                    or (f.kind == 'thing' and g.kind != 'thing' and f.thing == g.thing) for g in facts):
                f.told = 0.9
        self.current = {'facts': facts, 'priority': best, 'text': text, 'sent': now,
                        'length': 0.6 + len(text) / max(1.0, speed),
                        # cutting in: the voice is on already and will not say so again
                        'started': now if cut and self.state == 'speaking' else None}
        if not cut or self.state != 'speaking':
            self.state = 'sent'
        return text, [(f.text, f.kind, best) for f in facts], cut


class ContextNoveltyNode(Node):
    # presets: see Node.preset_widgets
    preset_widgets = True

    nlp = None

    @staticmethod
    def factory(name, data, args=None):
        return ContextNoveltyNode(name, data, args)

    @classmethod
    def load_nlp(cls):
        """Share whatever spaCy model is already in memory."""
        if cls.nlp is None:
            for module, name in (('spacy_nodes', 'SpacyNode'), ('context_tracker_nodes', 'ContextTrackerNode')):
                try:
                    m = __import__('dpg_system.' + module, fromlist=[name])
                    cls.nlp = getattr(m, name).nlp
                except Exception:
                    pass
                if cls.nlp is not None and 'parser' in cls.nlp.pipe_names:
                    break
                cls.nlp = None
        if cls.nlp is None:
            import spacy
            for model in ('en_core_web_lg', 'en_core_web_sm'):
                try:
                    cls.nlp = spacy.load(model)
                    break
                except OSError:
                    continue
        return cls.nlp

    def __init__(self, label, data, args):
        super().__init__(label, data, args)
        nlp = self.load_nlp()
        self.registry = NoveltyRegistry(DescriptionParser(nlp)) if nlp is not None else None
        if nlp is None:
            print('context_novelty: no spaCy model found. python -m spacy download en_core_web_lg')

        self.text_input = self.add_input('description', triggers_execution=True)
        # whether the voice is busy. Connected, it turns on scheduling.
        self.speaking_input = self.add_input('speaking', triggers_execution=True)
        self.reset_input = self.add_input('reset', widget_type='button', widget_width=0,
                                          callback=self.reset)
        self.threshold = self.add_property('threshold', widget_type='drag_float', default_value=0.45,
                                           min=0.0, max=1.0)
        self.confirm = self.add_property('confirm', widget_type='drag_float', default_value=2.0,
                                         min=1.0, max=10.0)
        self.fade = self.add_property('fade', widget_type='drag_float', default_value=6.0,
                                      min=0.1, max=1000.0)
        self.patience = self.add_property('patience', widget_type='drag_float', default_value=4.0,
                                          min=0.1, max=120.0)
        self.margin = self.add_property('interrupt margin', widget_type='drag_float', default_value=0.25,
                                        min=0.0, max=2.0)
        self.weight_options = {}
        for kind, default in NoveltyRegistry.WEIGHTS.items():
            self.weight_options[kind] = self.add_option(kind + ' weight', widget_type='drag_float',
                                                        default_value=default, min=0.0, max=1.0)
        self.voice_speed = self.add_option('letters per second', widget_type='drag_float',
                                           default_value=15.0, min=1.0, max=60.0)
        # sentences in a row about the same subject before its name is said again
        self.rename = self.add_option('name again every', widget_type='drag_int',
                                      default_value=4, min=1, max=20)
        self.scheduler = VoiceScheduler(self.registry)
        self.new_output = self.add_output('new')
        self.novelty_output = self.add_output('novelty')
        self.facts_output = self.add_output('new facts')
        self.registry_output = self.add_output('registry')
        self.waiting_output = self.add_output('waiting')
        self.add_frame_task()

    def reset(self, *args):
        """Forget everything: the next description goes through whole."""
        if self.registry is not None:
            self.registry.clear()
            # a phrase already with the voice is still being said
            if self.scheduler.current is not None:
                self.scheduler.current['facts'] = []

    def scheduling(self):
        return len(self.speaking_input.get_parents()) > 0

    def frame_task(self):
        if self.registry is None or not self.scheduling():
            return
        said = self.scheduler.poll(time.time(), self._number(self.threshold, 0.45),
                                   self._number(self.patience, 4.0),
                                   self._number(self.margin, 0.25),
                                   self._number(self.voice_speed, 15.0),
                                   int(self._number(self.rename, 4)))
        if said is not None:
            text, facts, _ = said
            self.facts_output.send([[t, k, round(n, 3)] for t, k, n in facts])
            self.new_output.send(text)

    def custom_cleanup(self):
        self.remove_frame_tasks()

    @staticmethod
    def _number(prop, default):
        try:
            return float(prop())
        except (TypeError, ValueError):
            return default

    def execute(self):
        if self.registry is None:
            return
        now = time.time()
        if self.active_input == self.speaking_input:
            self.scheduler.voice(any_to_bool(self.speaking_input()), now)
            return
        text = any_to_string(self.text_input())
        if not text.strip():
            return
        for kind, option in self.weight_options.items():
            self.registry.weights[kind] = self._number(option, self.registry.weights[kind])
        novelty, report = self.registry.take(text, self._number(self.threshold, 0.45),
                                             self._number(self.confirm, 2.0),
                                             self._number(self.fade, 6.0), now, self.scheduling())
        self.registry_output.send([[e.text, e.kind, round(e.seen, 3), round(e.told, 3)]
                                   for e in self.registry.facts])
        self.novelty_output.send(novelty)
        if self.scheduling():
            self.waiting_output.send([[f.text, f.kind, round(p, 3)]
                                      for p, f in self.scheduler.pending(now)[:8]])
        if report:
            self.facts_output.send([[t, k, round(n, 3)] for t, k, n in report])
            self.new_output.send('; '.join(t for t, _, _ in report))
