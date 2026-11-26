import spacy
print(spacy.__version__)

pln=spacy.load("pt_core_news_sm")
print(pln)

documento = pln("Estou aprendendo processamento de linguagem natural. curso em Nilópolis")  

for token in documento:
    print(token.text, token.pos_, token.lemma_)

for token in documento:
    if token.pos_ == "PROPN":
        print(token.text)