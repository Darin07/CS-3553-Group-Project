import pymupdf
import re
import requests
from collections import Counter, defaultdict
from transformers import pipeline
from urllib.parse import quote

from mutation_finder import mutation_finder_from_regex_filepath


MAX_CANDIDATE_PROTEINS = 8
MAX_MENTIONS_CLASSIFIED = 3


def load_text_from_pdf(filepath):
    doc = pymupdf.open(filepath)
    text = '\n'.join(page.get_text() for page in doc)
    doc.close()
    return text.replace('\n', ' ').replace('\r', '').replace('- ', '')


def _extract_sentences(string, idx, lead, trail):
    start = idx
    while start > 0 and lead >= 0:
        start -= 1
        if string[start] == '.':
            lead -= 1

    end = idx
    while end < len(string) and trail >= 0:
        end += 1
        if string[end] == '.':
            trail -= 1

    return string[start+1:end].strip()


def _parse_mutation(mutation):
    match = re.search(r'([A-Z])(\d+)([A-Z])', str(mutation))
    wt, pos, mut = match.groups()
    return wt, int(pos), mut


def extract_mutations(mf, text):
    mutations = []
    for mutation, spans in mf(text).items():
        mentions = []
        for start, end in spans:
            sentence = _extract_sentences(text, start, 0, 0)
            mentions.append({
                'start': start,
                'end': end,
                'sentence': sentence
            })
        wt, pos, mut = _parse_mutation(mutation)
        mutations.append({
            'mutation': str(mutation),
            'wt': wt,
            'pos': pos,
            'mut': mut,
            'mentions': mentions
        })
    return mutations


def get_associated_proteins(pubmed_id):
    doc = requests.get("https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson",
                   {"pmids": f'{pubmed_id}'}).json()
    anns = []
    for passage in doc['PubTator3'][0]['passages']:
        for annotation in passage['annotations']:
            anns.append((annotation['infons']['type'], annotation['text'], annotation['infons'].get('identifier')
                         or annotation['id']))
    return anns


def gene_id_to_uniprot(gene_id, size=5):
    r = requests.get(
        "https://rest.uniprot.org/uniprotkb/search",
        params={"query": f"(xref:geneid-{gene_id}) AND (reviewed:true)",
                "fields": "accession,gene_names,organism_name,sequence,ft_signal,ft_propep,ft_init_met,ft_transit",
                "format": "json", "size": size},
    )
    return r.json()["results"]


def uniprot_by_accessions(accessions):
    query = ' OR '.join(f'accession:{a}' for a in accessions)
    data = requests.get("https://rest.uniprot.org/uniprotkb/search",
                    {"query": query,
                     "fields": "accession,gene_names,organism_name,sequence,ft_signal,ft_propep,ft_init_met,ft_transit",
                     "format": "json", "size": len(accessions)}).json()
    return data["results"]


def parse_uniprot_entry(entry, extra_names=()):
    genes = entry.get('genes') or []
    gene_names = [g['geneName']['value'] for g in genes if g.get('geneName')]
    shifts = set()
    for f in entry.get('features', []):
        if f.get('type') in ('Signal', 'Propeptide', 'Transit peptide', 'Initiator methionine'):
            end = ((f.get('location') or {}).get('end') or {}).get('value')
            if isinstance(end, int):
                shifts.add(end)
    return {
        'accession': entry['primaryAccession'],
        'gene': gene_names[0] if gene_names else None,
        'organism': (entry.get('organism') or {}).get('scientificName'),
        'sequence': (entry.get('sequence') or {}).get('value', ''),
        'names': sorted({n for n in list(gene_names) + list(extra_names) if len(n) >= 3}),
        'likely_shifts': sorted(shifts),
    }


UNIPROT_ACC_RE = re.compile(r"\b[OPQ][0-9][A-Z0-9]{3}[0-9]\b|\b[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}\b")


def candidate_proteins(pmid, text):
    """
    Getting list of proteins mentioned in the paper
    Tries fetching proteins from pubtator first
    Extracts uniprot ids from paper if nothing returned from pubtator
    """
    counts, names = Counter(), defaultdict(set)
    for typ, mention, gid in get_associated_proteins(pmid):
        if typ != 'Gene' or not gid:
            continue
        for g in str(gid).split(';'):
            counts[g] += 1
            names[g].add(mention)

    proteins, seen = [], set()
    for gid, _ in counts.most_common(MAX_CANDIDATE_PROTEINS):
        results = gene_id_to_uniprot(gid, size=1)
        if results and results[0]['primaryAccession'] not in seen:
            p = parse_uniprot_entry(results[0], names[gid])
            if p['sequence']:
                seen.add(p['accession'])
                proteins.append(p)

    if not proteins:
        accs = [a for a, _ in Counter(UNIPROT_ACC_RE.findall(text)).most_common(5)]
        for entry in uniprot_by_accessions(accs):
            p = parse_uniprot_entry(entry)
            if p['sequence']:
                proteins.append(p)
    return proteins


def best_shift(seq, muts, likely_shifts):
    def score(s):
        return sum(1 for wt, pos in muts if 0 <= pos - 1 + s < len(seq) and seq[pos - 1 + s] == wt)

    best_s, best_sc = 0, score(0)
    for s in likely_shifts:
        sc = score(s)
        if sc > best_sc:
            best_s, best_sc = s, sc
    for s in range(-30, 31):
        if s == 0 or s in likely_shifts:
            continue
        need = max(2 if abs(s) <= 1 else 3, 0.6 * len(muts))
        sc = score(s)
        if sc > best_sc and sc >= need:
            best_s, best_sc = s, sc
    return best_s


def _name_positions(text, names):
    positions = []
    for n in names:
        positions += [m.start() for m in re.finditer(r'\b' + re.escape(n) + r'\b', text, flags=re.IGNORECASE)]
    return positions


def map_mutations_to_proteins(mutations, proteins, text):
    muts = [(m['wt'], m['pos']) for m in mutations]
    for p in proteins:
        p['shift'] = best_shift(p['sequence'], muts, p['likely_shifts'])
        p['name_positions'] = _name_positions(text, p['names'])

    for m in mutations:
        valid = []
        for p in proteins:
            for shift in dict.fromkeys([p['shift'], 0]):
                idx = m['pos'] - 1 + shift
                if 0 <= idx < len(p['sequence']) and p['sequence'][idx] == m['wt']:
                    valid.append((p, shift))
                    break
        if not valid:
            m['protein'] = None
            continue

        start = m['mentions'][0]['start']

        def distance(item):
            positions = item[0]['name_positions']
            return min((abs(start - q) for q in positions), default=10 ** 9)

        p, shift = min(valid, key=distance)
        m['protein'] = {'accession': p['accession'], 'gene': p['gene'], 'shift': shift,
                        'uniprot_pos': m['pos'] + shift, 'n_valid': len(valid)}
    return mutations


def _impact_classifier():
    return pipeline("zero-shot-classification", model="pritamdeka/PubMedBERT-MNLI-MedNLI")


def classify_impact(clf, text, threshold=0.5, margin=0.2):
    labels = {
        # positive
        "The mutation increases the protein's activity.": "positive",
        "The mutation increases the protein's stability or thermostability.": "positive",
        "The mutation raises the protein's optimal temperature.": "positive",
        "The mutation increases the protein's binding affinity.": "positive",
        "The mutation improves the protein's catalytic efficiency or kinetics.": "positive",
        "The mutation increases the protein's expression or solubility.": "positive",
        # negative
        "The mutation decreases the protein's activity.": "negative",
        "The mutation destabilizes the protein.": "negative",
        "The mutation lowers the protein's optimal temperature.": "negative",
        "The mutation decreases the protein's binding affinity.": "negative",
        "The mutation impairs or abolishes the protein's function.": "negative",
        "The mutation decreases the protein's expression or solubility.": "negative",
    }

    result = clf(text, candidate_labels=list(labels), hypothesis_template='{}', multi_label=True)
    scores = {"positive": 0.0, "negative": 0.0}
    for label, score in zip(result["labels"], result["scores"]):
        d = labels[label]
        scores[d] = max(scores[d], score)

    pos, neg = scores["positive"], scores["negative"]
    if max(pos, neg) < threshold:
        return "neutral", scores  # no direction above threshold
    if abs(pos - neg) < margin:
        return "neutral", scores  # high confidence of both positive and negative impact
    return ("positive" if pos > neg else "negative"), scores


def score_mutation_impact(clf, mutation):
    best, seen = None, set()
    for mention in mutation['mentions']:
        if mention['sentence'] in seen:
            continue
        seen.add(mention['sentence'])
        label, scores = classify_impact(clf, mention['sentence'])
        strength = max(scores.values())
        if best is None or strength > best[0]:
            best = (strength, label, scores, mention)
        if len(seen) >= MAX_MENTIONS_CLASSIFIED:
            break
    _, label, scores, mention = best
    mutation['impact'] = {'label': label, 'scores': scores, 'sentence': mention['sentence']}


def _aspect_code(a):
    a = (a or '').lower()
    if a.startswith(('f', 'm')):
        return 'F'
    if a.startswith(('p', 'b')):
        return 'P'
    return 'C'


def fetch_go_terms(accession):
    ann = requests.get(f'https://www.ebi.ac.uk/QuickGO/services/annotation/search',
                   {'geneProductId': accession, 'limit': 200, 'includeFields': 'goName'}).json()
    found = {}
    for r in (ann or {}).get('results', []):
        found.setdefault(r['goId'], {'id': r['goId'], 'name': r.get('goName'),
                                     'aspect': _aspect_code(r.get('goAspect')), 'definition': ''})
    ids = list(found)
    for i in range(0, len(ids), 50):
        data = requests.get(f"https://www.ebi.ac.uk/QuickGO/services/ontology/go/terms/{','.join(ids[i:i + 50])}").json()
        for t in (data or {}).get('results', []):
            if t.get('id') in found:
                found[t['id']]['name'] = t.get('name') or found[t['id']]['name']
                found[t['id']]['definition'] = (t.get('definition') or {}).get('text', '')
                if t.get('isObsolete'):
                    found.pop(t['id'])
    return [t for t in found.values() if t['name']]


class GoLinker:
    def __init__(self, model_name="pritamdeka/S-PubMedBert-MS-MARCO"):
        from sentence_transformers import SentenceTransformer, util
        self.model, self.util = SentenceTransformer(model_name), util
        self._terms = {}

    def _protein_terms(self, accession):
        if accession not in self._terms:
            terms = [t for t in fetch_go_terms(accession) if t['aspect'] in ('F', 'P')]
            texts = [t['name'] + (f". {t['definition']}" if t['definition'] else '') for t in terms]
            emb = self.model.encode(texts, convert_to_tensor=True, normalize_embeddings=True) if terms else None
            self._terms[accession] = (terms, emb)
        return self._terms[accession]

    def link(self, accession, sentence, top_k=3, min_sim=0.25):
        terms, emb = self._protein_terms(accession)
        if not terms:
            return []
        q = self.model.encode(sentence, convert_to_tensor=True, normalize_embeddings=True)
        sims = self.util.cos_sim(q, emb)[0].tolist()
        by_aspect = {'F': [], 'P': []}
        for t, s in zip(terms, sims):
            if s >= min_sim:
                by_aspect[t['aspect']].append({'id': t['id'], 'name': t['name'], 'aspect': t['aspect'],
                                               'similarity': round(s, 3)})
        out = []
        for hits in by_aspect.values():
            out += sorted(hits, key=lambda h: -h['similarity'])[:top_k]
        return out


def attach_go_terms(linker, mutations):
    for m in mutations:
        m['go_terms'] = []
        if m['protein'] and m['impact']['label'] != 'neutral':  # skip neutral, as planned
            m['go_terms'] = linker.link(m['protein']['accession'], m['impact']['sentence'])


def process_paper(pmid, mf, clf, linker):
    text = load_text_from_pdf(f'papers/{pmid}.pdf')

    mutations = extract_mutations(mf, text)
    print(f'[{pmid}] {len(mutations)} distinct mutations extracted')

    proteins = candidate_proteins(pmid, text)
    print(f'[{pmid}] candidate proteins: {[p["accession"] for p in proteins]}')
    map_mutations_to_proteins(mutations, proteins, text)
    print(f'[{pmid}] {sum(1 for m in mutations if m["protein"])}/{len(mutations)} mutations validated against a sequence')

    for m in mutations:
        score_mutation_impact(clf, m)
    if linker:
        attach_go_terms(linker, mutations)

    return mutations, proteins


def uniprot_to_pdbid(uniprot_id):
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    data = requests.get(url, timeout=15).json()

    pdb_ids = [
        xref["id"]
        for xref in data.get("uniProtKBCrossReferences", [])
        if xref.get("database") == "PDB"
    ]
    return pdb_ids[0]


def mutation_to_icn3d(mutation):
    pos = mutation['pos']
    mut = mutation['mutation']
    pbdid = uniprot_to_pdbid(mutation['protein']['accession'])
    # select = f'select .A:{pos} | name mut_{pos}{mut}; style sidec sticks'
    select = f'select .A:{pos} | name {mut}_site'
    url = f'https://www.ncbi.nlm.nih.gov/Structure/icn3d/full.html?pdbid={pbdid}&command={quote(select)}'
    return url


def main():
    pmid = '19451691'
    mf = mutation_finder_from_regex_filepath('regex.txt')
    clf = _impact_classifier()
    linker = GoLinker()

    mutations, proteins = process_paper(pmid, mf, clf, linker)

    for mut in mutations:
        print(mut)
        if mut['protein'] is not None:
            print(mutation_to_icn3d(mut))
        else:
            print('No associated protein found for mutation')
    print()
    for prot in proteins:
        print(prot)


if __name__ == '__main__':
    main()
