import pymupdf
import re
import requests
from transformers import pipeline
from mutation_finder import mutation_finder_from_regex_filepath, BaselineMutationExtractor


def extract_sentence(string, idx):
    start = idx
    while start > 0 and string[start] != '.':
        start -= 1

    end = idx
    while end < len(string) and string[end] != '.':
        end += 1

    return string[start+1:end].strip()


def extract_sentences(string, idx, lead, trail):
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


def load_text_from_pdf(filepath):
    doc = pymupdf.open(filepath)
    text = '\n'.join(page.get_text() for page in doc)
    return text.replace('\n', ' ').replace('\r', '').replace('- ', '')


def extract_mutations_from_pdf(mf, filepath):
    text = load_text_from_pdf(filepath)
    result = mf(text)

    mutations = []
    for mutation, spans in result.items():
        mutations.append({
            'mutation': mutation,
            'start': spans[0][0],
            'end': spans[0][1],
            'snippet': extract_sentences(text, spans[0][0], 0, 0)
        })
    return mutations


def get_associated_proteins(pubmed_id):
    pmid = f'{pubmed_id}'
    r = requests.get(
        "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson",
        params={"pmids": pmid},
    )
    doc = r.json()
    return doc


def get_associated_proteins2(pubmed_id):
    pmid = f'{pubmed_id}'
    r = requests.get(
        "https://www.ncbi.nlm.nih.gov/research/pubtator3-api/publications/export/biocjson",
        params={"pmids": pmid},
    )
    doc = r.json()

    anns = []
    passages = doc['PubTator3'][0]['passages']
    for passage in passages:
        for annotation in passage['annotations']:
            anns.append((annotation['infons']['type'], annotation['text'], annotation['id']))
    return anns


def gene_id_to_uniprot(gene_id, size=5):
    r = requests.get(
        "https://rest.uniprot.org/uniprotkb/search",
        params={"query": f"(xref:geneid-{gene_id}) AND (reviewed:true)",
                "fields": "accession,gene_names,organism_name,sequence",
                "format": "json", "size": size},
    )
    return r.json()["results"]


def associated_uniprot_gene_ids(pubmed_id):
    uniprots = []
    proteins = get_associated_proteins2(pubmed_id)
    for prot in sorted(set(proteins), key=lambda p: p[0]):
        if prot[0] == 'Gene':
            uni = gene_id_to_uniprot(prot[2])
            if len(uni) == 0:
                continue
            uni = gene_id_to_uniprot(prot[2])
            uniprots.append((prot[1], uni[0]['primaryAccession']))
    return uniprots


def classify_impact(clf, text):
    labels = ["The mutation increases the protein's activity or stability.",
              "The mutation decreases the protein's activity or stability.",
              "The mutation has no effect on the protein."]

    result = clf(text, candidate_labels=labels, hypothesis_template="{}")
    return result["labels"][0], result["scores"][0]


def main():
    pubmed_id = '10752608'  # 11514663

    text = load_text_from_pdf(f'papers/{pubmed_id}.pdf')
    """proteins = re.findall(r"\b[OPQ][0-9][A-Z0-9]{3}[0-9]\b|\b[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2}\b", text)
    proteins = sorted(set(proteins), key=lambda p: proteins.count(p), reverse=True)

    print(proteins)

    uniprot_ids = associated_uniprot_gene_ids(pubmed_id)
    for uni in uniprot_ids:
        print(uni)

    print()

    ps = get_associated_proteins2(pubmed_id)
    for prot in sorted(set(ps), key=lambda p: p[0]):
        print(prot)

    return"""

    mf = mutation_finder_from_regex_filepath('regex.txt')

    items = extract_mutations_from_pdf(mf, f'papers/{pubmed_id}.pdf')

    #clf = pipeline("zero-shot-classification", model="pritamdeka/PubMedBERT-MNLI-MedNLI")
    for i, mut in enumerate(items):
        for k in ['mutation', 'start', 'end', 'snippet']:
            print(f'{k:>8}: {mut[k]}')
        #if i <= 1:
        #    print(classify_impact(clf, mut['snippet']))
        print()


if __name__ == '__main__':
    main()
